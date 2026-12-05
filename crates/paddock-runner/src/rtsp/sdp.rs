//! The bits of a DESCRIBE answer's SDP (RFC 8866) a video client needs: the
//! first H.264 / H.265 video section's payload type, clock, control URL and
//! out-of-band parameter sets (RFC 6184 `sprop-parameter-sets`, RFC 7798
//! `sprop-vps` / `sprop-sps` / `sprop-pps`).

use base64::Engine;

use super::depay::Codec;

#[derive(Debug, PartialEq)]
pub struct Video {
    pub codec: Codec,
    pub payload_type: u8,
    pub clock_rate: u32,
    /// the media section's control attribute, unresolved
    pub control: Option<String>,
    /// raw NAL units (VPS, SPS, PPS order)
    pub params: Vec<Vec<u8>>,
}

#[derive(Debug, PartialEq)]
pub struct Description {
    /// the session-level control attribute (aggregate control), unresolved
    pub control: Option<String>,
    pub video: Video,
    /// other video codecs offered and skipped (for the error message)
    pub skipped: Vec<String>,
}

fn sets(v: &str) -> Vec<Vec<u8>> {
    let e = base64::engine::general_purpose::STANDARD;
    v.split(',')
        .filter_map(|s| {
            let s = s.trim();
            e.decode(s).ok().or_else(|| {
                base64::engine::general_purpose::STANDARD_NO_PAD
                    .decode(s.trim_end_matches('='))
                    .ok()
            })
        })
        .filter(|n| !n.is_empty())
        .collect()
}

/// The first video section we decode.
pub fn parse(text: &str) -> Result<Description, String> {
    let mut control = None;
    // per media section: (media line, rtpmaps, fmtps, control)
    struct Media {
        kind: String,
        pts: Vec<u8>,
        rtpmap: Vec<(u8, String, u32)>,
        fmtp: Vec<(u8, String)>,
        control: Option<String>,
    }
    let mut media: Vec<Media> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k {
            "m" => {
                let mut it = v.split_whitespace();
                let kind = it.next().unwrap_or("").to_owned();
                let pts = it.skip(2).filter_map(|p| p.parse().ok()).collect();
                media.push(Media {
                    kind,
                    pts,
                    rtpmap: Vec::new(),
                    fmtp: Vec::new(),
                    control: None,
                });
            }
            "a" => {
                let (name, val) = v.split_once(':').unwrap_or((v, ""));
                match (name, media.last_mut()) {
                    ("control", None) => control = Some(val.trim().to_owned()),
                    ("control", Some(m)) => m.control = Some(val.trim().to_owned()),
                    ("rtpmap", Some(m)) => {
                        let mut it = val.split_whitespace();
                        if let (Some(pt), Some(enc)) =
                            (it.next().and_then(|p| p.parse().ok()), it.next())
                        {
                            let mut e = enc.split('/');
                            let name = e.next().unwrap_or("").to_ascii_uppercase();
                            let rate = e.next().and_then(|r| r.parse().ok()).unwrap_or(90_000);
                            m.rtpmap.push((pt, name, rate));
                        }
                    }
                    ("fmtp", Some(m)) => {
                        if let Some((pt, params)) = val.split_once(' ')
                            && let Ok(pt) = pt.parse()
                        {
                            m.fmtp.push((pt, params.trim().to_owned()));
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    let mut skipped = Vec::new();
    for m in media.iter().filter(|m| m.kind == "video") {
        for &pt in &m.pts {
            let Some((_, name, rate)) = m.rtpmap.iter().find(|r| r.0 == pt) else {
                continue;
            };
            let codec = match name.as_str() {
                "H264" => Codec::H264,
                "H265" | "HEVC" => Codec::H265,
                other => {
                    skipped.push(other.to_owned());
                    continue;
                }
            };
            let mut params = Vec::new();
            let fmtp = m
                .fmtp
                .iter()
                .find(|f| f.0 == pt)
                .map(|f| f.1.as_str())
                .unwrap_or("");
            let mut kv: Vec<(String, &str)> = fmtp
                .split(';')
                .filter_map(|p| p.split_once('='))
                .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim()))
                .collect();
            match codec {
                Codec::H264 => {
                    if let Some((_, v)) = kv.iter().find(|(k, _)| k == "sprop-parameter-sets") {
                        params = sets(v);
                    }
                    if let Some((_, v)) = kv.iter().find(|(k, _)| k == "packetization-mode")
                        && v.parse::<u8>().is_ok_and(|m| m > 1)
                    {
                        return Err(
                            "the camera offers H.264 only in interleaved packetization (mode 2)"
                                .into(),
                        );
                    }
                }
                Codec::H265 => {
                    // VPS, SPS, PPS - the order the decoder wants them in
                    kv.sort_by_key(|(k, _)| match k.as_str() {
                        "sprop-vps" => 0,
                        "sprop-sps" => 1,
                        "sprop-pps" => 2,
                        _ => 3,
                    });
                    for (k, v) in &kv {
                        if matches!(k.as_str(), "sprop-vps" | "sprop-sps" | "sprop-pps") {
                            params.extend(sets(v));
                        }
                    }
                    if kv
                        .iter()
                        .any(|(k, v)| k == "sprop-max-don-diff" && *v != "0")
                    {
                        return Err(
                            "the camera's H.265 stream reorders packets (sprop-max-don-diff)"
                                .into(),
                        );
                    }
                }
            }
            return Ok(Description {
                control,
                video: Video {
                    codec,
                    payload_type: pt,
                    clock_rate: *rate,
                    control: m.control.clone(),
                    params,
                },
                skipped,
            });
        }
    }
    Err(if skipped.is_empty() {
        "the camera's stream has no video section".to_owned()
    } else {
        format!(
            "the camera sends {} video; H.264 and H.265 are decoded",
            skipped.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typical_h264_camera() {
        let s = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=cam\r\nt=0 0\r\na=control:*\r\n\
                 m=audio 0 RTP/AVP 0\r\na=control:trackID=2\r\n\
                 m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n\
                 a=fmtp:96 packetization-mode=1;profile-level-id=640028;sprop-parameter-sets=Z2QAKA==,aO48gA==\r\n\
                 a=control:trackID=1\r\n";
        let d = parse(s).expect("sdp");
        assert_eq!(d.control.as_deref(), Some("*"));
        assert_eq!(d.video.codec, Codec::H264);
        assert_eq!(d.video.payload_type, 96);
        assert_eq!(d.video.control.as_deref(), Some("trackID=1"));
        assert_eq!(
            d.video.params,
            vec![vec![0x67, 0x64, 0, 0x28], vec![0x68, 0xee, 0x3c, 0x80]]
        );
    }

    #[test]
    fn h265_sets_in_decoder_order() {
        let s = "v=0\nm=video 0 RTP/AVP 98\na=rtpmap:98 H265/90000\n\
                 a=fmtp:98 sprop-pps=RAHA;sprop-sps=QgEB;sprop-vps=QAEM\na=control:stream=0\n";
        let d = parse(s).expect("sdp");
        assert_eq!(d.video.codec, Codec::H265);
        assert_eq!(d.video.params[0][0], 0x40);
        assert_eq!(d.video.params[1][0], 0x42);
        assert_eq!(d.video.params[2][0], 0x44);
    }

    #[test]
    fn other_codecs_are_named() {
        let s = "v=0\nm=video 0 RTP/AVP 26\na=rtpmap:26 JPEG/90000\n";
        assert!(parse(s).unwrap_err().contains("JPEG"));
    }
}
