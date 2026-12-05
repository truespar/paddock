//! RTP payloads back into access units: H.264 (RFC 6184) and H.265
//! (RFC 7798), out as Annex-B (start codes before every NAL unit), the form
//! the video decoder's parser reads.
//!
//! An access unit ends at the RTP marker bit, or when the timestamp moves on
//! (a lost marker). Out-of-band parameter sets (the SDP's sprop sets) are
//! put in front of a keyframe that arrives without its own. Units before the
//! first keyframe are dropped (nothing decodes without one). A lost packet
//! (a sequence gap) costs only the NAL unit it broke - a fragmented one
//! missing a piece - and the rest of the unit goes on to the decoder, which
//! conceals what is missing until the next keyframe heals it, as players do:
//! waiting for a clean keyframe instead stalls for good on a link that loses
//! a packet in every one (a 1080p keyframe is a hundred packets).

/// One RTP packet's fields the depacketizer reads.
pub struct Rtp<'a> {
    pub seq: u16,
    pub timestamp: u32,
    pub marker: bool,
    pub payload: &'a [u8],
}

/// Parse an RTP packet (RFC 3550): version 2, CSRCs, header extension and
/// padding skipped.
pub fn parse_rtp(p: &[u8]) -> Option<(u8, Rtp<'_>)> {
    if p.len() < 12 || p[0] >> 6 != 2 {
        return None;
    }
    let cc = (p[0] & 0x0f) as usize;
    let mut at = 12 + 4 * cc;
    if p[0] & 0x10 != 0 {
        let ext = p.get(at + 2..at + 4)?;
        at += 4 + 4 * u16::from_be_bytes([ext[0], ext[1]]) as usize;
    }
    let mut end = p.len();
    if p[0] & 0x20 != 0 {
        end = end.checked_sub(*p.last()? as usize)?;
    }
    if at > end {
        return None;
    }
    Some((
        p[1] & 0x7f,
        Rtp {
            seq: u16::from_be_bytes([p[2], p[3]]),
            timestamp: u32::from_be_bytes([p[4], p[5], p[6], p[7]]),
            marker: p[1] & 0x80 != 0,
            payload: &p[at..end],
        },
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    H264,
    H265,
}

/// A whole access unit.
#[derive(Debug, PartialEq)]
pub struct AccessUnit {
    /// Annex-B: 00 00 00 01 before every NAL unit
    pub data: Vec<u8>,
    pub timestamp: u32,
    pub keyframe: bool,
    /// a loss took one of its NAL units
    pub damaged: bool,
}

/// Counters a monitor reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub packets: u64,
    pub lost: u64,
    pub units: u64,
    /// units dropped (before the first keyframe, or left with nothing)
    pub dropped: u64,
    /// units that went on missing a NAL unit to a loss
    pub damaged: u64,
}

pub struct Depacketizer {
    codec: Codec,
    /// the SDP's parameter sets (raw NAL units)
    params: Vec<Vec<u8>>,
    nals: Vec<Vec<u8>>,
    /// a fragmented NAL unit being rebuilt
    frag: Option<Vec<u8>>,
    ts: Option<u32>,
    last_seq: Option<u16>,
    damaged: bool,
    /// waiting for a keyframe (at start and after a loss)
    resync: bool,
    pub stats: Stats,
}

const START: [u8; 4] = [0, 0, 0, 1];

impl Depacketizer {
    pub fn new(codec: Codec, params: Vec<Vec<u8>>) -> Self {
        Self {
            codec,
            params,
            nals: Vec::new(),
            frag: None,
            ts: None,
            last_seq: None,
            damaged: false,
            resync: true,
            stats: Stats::default(),
        }
    }

    fn nal_type(&self, nal: &[u8]) -> u8 {
        match self.codec {
            Codec::H264 => nal.first().map_or(0, |b| b & 0x1f),
            Codec::H265 => nal.first().map_or(0, |b| (b >> 1) & 0x3f),
        }
    }

    fn is_key(&self, t: u8) -> bool {
        match self.codec {
            Codec::H264 => t == 5,
            Codec::H265 => (16..=21).contains(&t),
        }
    }

    fn is_param(&self, t: u8) -> bool {
        match self.codec {
            Codec::H264 => t == 7 || t == 8,
            Codec::H265 => (32..=34).contains(&t),
        }
    }

    /// Feed one packet; returns the access units it completed (two when it
    /// also ends a unit whose marker was lost).
    pub fn push(&mut self, p: &Rtp<'_>) -> Vec<AccessUnit> {
        self.stats.packets += 1;
        let mut out = Vec::new();
        if let Some(last) = self.last_seq {
            let gap = p.seq.wrapping_sub(last);
            if gap == 0 || gap > 0x8000 {
                // a duplicate or a late packet: ignore it
                return out;
            }
            if gap != 1 {
                self.stats.lost += (gap - 1) as u64;
                self.damaged = true;
                self.frag = None;
            }
        }
        self.last_seq = Some(p.seq);
        if self.ts.is_some_and(|t| t != p.timestamp) {
            // the marker of the last unit was lost
            out.extend(self.finish());
        }
        self.ts = Some(p.timestamp);
        if !self.payload(p.payload) {
            self.damaged = true;
        }
        if p.marker {
            out.extend(self.finish());
        }
        out
    }

    /// The payload's NAL units onto the unit; false on a malformed payload.
    fn payload(&mut self, b: &[u8]) -> bool {
        match self.codec {
            Codec::H264 => {
                let Some(&h) = b.first() else { return false };
                match h & 0x1f {
                    1..=23 => self.nals.push(b.to_vec()),
                    // STAP-A: [size16][nal]...
                    24 => return self.aggregate(&b[1..]),
                    // FU-A
                    28 => {
                        let Some(&fu) = b.get(1) else { return false };
                        let (start, end) = (fu & 0x80 != 0, fu & 0x40 != 0);
                        if start {
                            let mut n = vec![(h & 0xe0) | (fu & 0x1f)];
                            n.extend_from_slice(&b[2..]);
                            self.frag = Some(n);
                        } else if let Some(f) = &mut self.frag {
                            f.extend_from_slice(&b[2..]);
                        } else {
                            return false;
                        }
                        if end && let Some(f) = self.frag.take() {
                            self.nals.push(f);
                        }
                    }
                    // STAP-B, MTAP, FU-B: interleaved mode, not offered in SETUP
                    _ => return false,
                }
            }
            Codec::H265 => {
                if b.len() < 2 {
                    return false;
                }
                match (b[0] >> 1) & 0x3f {
                    0..=47 => self.nals.push(b.to_vec()),
                    // AP: [size16][nal]... (no DONL: sprop-max-don-diff is 0)
                    48 => return self.aggregate(&b[2..]),
                    // FU
                    49 => {
                        let Some(&fu) = b.get(2) else { return false };
                        let (start, end) = (fu & 0x80 != 0, fu & 0x40 != 0);
                        if start {
                            let mut n = vec![(b[0] & 0x81) | ((fu & 0x3f) << 1), b[1]];
                            n.extend_from_slice(&b[3..]);
                            self.frag = Some(n);
                        } else if let Some(f) = &mut self.frag {
                            f.extend_from_slice(&b[3..]);
                        } else {
                            return false;
                        }
                        if end && let Some(f) = self.frag.take() {
                            self.nals.push(f);
                        }
                    }
                    // PACI and reserved types carry nothing we decode
                    _ => {}
                }
            }
        }
        true
    }

    fn aggregate(&mut self, mut b: &[u8]) -> bool {
        while b.len() >= 2 {
            let n = u16::from_be_bytes([b[0], b[1]]) as usize;
            if n == 0 || b.len() < 2 + n {
                return false;
            }
            self.nals.push(b[2..2 + n].to_vec());
            b = &b[2 + n..];
        }
        b.is_empty()
    }

    fn finish(&mut self) -> Option<AccessUnit> {
        let ts = self.ts.take()?;
        let nals = std::mem::take(&mut self.nals);
        // a fragment left open has lost its end
        if self.frag.take().is_some() {
            self.damaged = true;
        }
        let damaged = std::mem::replace(&mut self.damaged, false);
        if nals.is_empty() {
            if damaged {
                self.stats.dropped += 1;
            }
            return None;
        }
        let types: Vec<u8> = nals.iter().map(|n| self.nal_type(n)).collect();
        let keyframe = types.iter().any(|&t| self.is_key(t));
        if damaged {
            self.stats.damaged += 1;
        }
        if self.resync && !keyframe {
            self.stats.dropped += 1;
            return None;
        }
        self.resync = false;
        let mut data = Vec::with_capacity(nals.iter().map(|n| n.len() + 4).sum::<usize>() + 256);
        // parameter sets in front of a keyframe that brings none
        if keyframe && !types.iter().any(|&t| self.is_param(t)) {
            for p in &self.params {
                data.extend_from_slice(&START);
                data.extend_from_slice(p);
            }
        }
        for n in &nals {
            data.extend_from_slice(&START);
            data.extend_from_slice(n);
        }
        self.stats.units += 1;
        Some(AccessUnit {
            data,
            timestamp: ts,
            keyframe,
            damaged,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rtp(seq: u16, ts: u32, marker: bool, payload: &[u8]) -> Vec<u8> {
        let mut p = vec![0x80, if marker { 0xe0 } else { 0x60 }];
        p.extend_from_slice(&seq.to_be_bytes());
        p.extend_from_slice(&ts.to_be_bytes());
        p.extend_from_slice(&[0, 0, 0, 1]);
        p.extend_from_slice(payload);
        p
    }

    fn feed(d: &mut Depacketizer, packets: &[Vec<u8>]) -> Vec<AccessUnit> {
        packets
            .iter()
            .flat_map(|p| {
                let (_, r) = parse_rtp(p).expect("rtp");
                d.push(&r)
            })
            .collect()
    }

    #[test]
    fn rtp_header_skips_csrc_extension_padding() {
        // CC = 1, X, P with 2 padding bytes
        let mut p = vec![0xb1, 0xe0, 0, 7, 0, 0, 0, 9, 1, 2, 3, 4, 9, 9, 9, 9];
        p.extend_from_slice(&[0xbe, 0xde, 0, 1, 1, 1, 1, 1]);
        p.extend_from_slice(&[0x65, 0xaa, 0, 2]);
        let (pt, r) = parse_rtp(&p).expect("rtp");
        assert_eq!((pt, r.seq, r.timestamp, r.marker), (96, 7, 9, true));
        assert_eq!(r.payload, &[0x65, 0xaa]);
    }

    #[test]
    fn h264_single_stap_and_fu_rebuild_annex_b() {
        let sps = vec![0x67, 1, 2];
        let pps = vec![0x68, 3];
        let mut d = Depacketizer::new(Codec::H264, vec![sps.clone(), pps.clone()]);
        // an IDR in three FU-A pieces, nri 3
        let idr = [0x65u8, 10, 11, 12, 13, 14];
        let fu = |s: bool, e: bool, body: &[u8]| {
            let mut v = vec![
                0x7c,
                (if s { 0x80 } else { 0 }) | (if e { 0x40 } else { 0 }) | 5,
            ];
            v.extend_from_slice(body);
            v
        };
        let units = feed(
            &mut d,
            &[
                rtp(1, 100, false, &fu(true, false, &idr[1..3])),
                rtp(2, 100, false, &fu(false, false, &idr[3..5])),
                rtp(3, 100, true, &fu(false, true, &idr[5..])),
            ],
        );
        assert_eq!(units.len(), 1);
        let mut want = vec![0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 3, 0, 0, 0, 1];
        want.extend_from_slice(&idr);
        assert_eq!(units[0].data, want);
        assert!(units[0].keyframe);
        // STAP-A with a SEI and a P slice
        let stap = [24u8, 0, 2, 6, 5, 0, 3, 0x41, 7, 8];
        let units = feed(&mut d, &[rtp(4, 200, true, &stap)]);
        assert_eq!(
            units[0].data,
            vec![0, 0, 0, 1, 6, 5, 0, 0, 0, 1, 0x41, 7, 8]
        );
        assert!(!units[0].keyframe);
    }

    #[test]
    fn a_loss_costs_only_the_nal_it_broke() {
        let mut d = Depacketizer::new(Codec::H264, vec![]);
        let fu = |s: bool, e: bool, b: u8| {
            vec![
                0x7c,
                (if s { 0x80 } else { 0 }) | (if e { 0x40 } else { 0 }) | 1,
                b,
            ]
        };
        let units = feed(
            &mut d,
            &[
                rtp(10, 1, true, &[0x65, 1]),
                // a unit of two slices; the second's middle piece (12) is lost
                rtp(11, 2, false, &[0x41, 9]),
                rtp(13, 2, false, &fu(false, false, 2)),
                rtp(14, 2, true, &fu(false, true, 3)),
                // a lost marker: the timestamp change ends the unit
                rtp(15, 3, false, &[0x41, 4]),
                rtp(16, 4, true, &[0x41, 5]),
            ],
        );
        let ts: Vec<u32> = units.iter().map(|u| u.timestamp).collect();
        assert_eq!(ts, vec![1, 2, 3, 4]);
        // the unit at 2 keeps its intact first slice only
        assert_eq!(units[1].data, vec![0, 0, 0, 1, 0x41, 9]);
        assert_eq!((d.stats.lost, d.stats.damaged, d.stats.dropped), (1, 1, 0));
    }

    #[test]
    fn units_before_the_first_keyframe_are_dropped() {
        let mut d = Depacketizer::new(Codec::H264, vec![]);
        let units = feed(
            &mut d,
            &[rtp(1, 1, true, &[0x41, 1]), rtp(2, 2, true, &[0x65, 1])],
        );
        assert_eq!(units.len(), 1);
        assert!(units[0].keyframe);
    }

    #[test]
    fn h265_ap_and_fu() {
        let vps = vec![0x40, 1, 9];
        let mut d = Depacketizer::new(Codec::H265, vec![vps.clone()]);
        // an IDR_W_RADL (19) in two FUs: header 0x26 0x01
        let fu = |s: bool, e: bool, body: &[u8]| {
            let mut v = vec![
                49 << 1,
                1,
                (if s { 0x80 } else { 0 }) | (if e { 0x40 } else { 0 }) | 19,
            ];
            v.extend_from_slice(body);
            v
        };
        let units = feed(
            &mut d,
            &[
                rtp(1, 9, false, &fu(true, false, &[1, 2])),
                rtp(2, 9, true, &fu(false, true, &[3])),
            ],
        );
        assert_eq!(
            units[0].data,
            vec![0, 0, 0, 1, 0x40, 1, 9, 0, 0, 0, 1, 0x26, 1, 1, 2, 3]
        );
        assert!(units[0].keyframe);
        // an AP holding two TRAIL_R (1) units
        let ap = [48 << 1, 1, 0, 3, 0x02, 1, 7, 0, 3, 0x02, 1, 8];
        let units = feed(&mut d, &[rtp(3, 10, true, &ap)]);
        assert_eq!(
            units[0].data,
            vec![0, 0, 0, 1, 2, 1, 7, 0, 0, 0, 1, 2, 1, 8]
        );
    }
}
