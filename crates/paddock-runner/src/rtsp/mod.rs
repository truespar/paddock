//! An RTSP 1.0 client for IP cameras (RFC 2326): OPTIONS, DESCRIBE (Basic or
//! Digest auth from the URL's user info), SETUP of the first H.264 / H.265
//! video track over TCP-interleaved RTP, PLAY, then access units out until
//! the stream ends or goes quiet. Keepalives (GET_PARAMETER when the server
//! lists it, else OPTIONS) at half the session timeout, an RTCP receiver
//! report every few seconds, redirects followed, `rtsps://` over TLS with the
//! platform's certificate verification.
//!
//! TCP-interleaved transport only: it crosses NAT and firewalls, never loses
//! packets to a full socket buffer, and every camera that speaks RTSP offers
//! it. (UDP transport is what an RTSP client falls back FROM.)

pub mod auth;
pub mod depay;
pub mod sdp;

use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

pub use depay::{AccessUnit, Codec, Stats};

/// Why a session ended or never started.
#[derive(Debug, Clone, PartialEq)]
pub struct RtspError {
    /// rtsp_unauthorized / rtsp_not_found / rtsp_unsupported /
    /// rtsp_timeout / rtsp_io / rtsp_protocol / rtsp_refused
    pub code: &'static str,
    pub message: String,
}

impl RtspError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for RtspError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

fn io(e: std::io::Error) -> RtspError {
    RtspError::new("rtsp_io", e.to_string())
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 3 <= b.len()
            && let Ok(v) =
                u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16)
        {
            out.push(v);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A camera URL, its credentials split off.
#[derive(Clone, Debug, PartialEq)]
pub struct Url {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub user: Option<String>,
    pub pass: Option<String>,
    /// the URL requests carry: no user info
    pub request: String,
}

pub fn parse_url(s: &str) -> Result<Url, RtspError> {
    let bad = |m: &str| RtspError::new("rtsp_protocol", m.to_owned());
    let (scheme, rest) = s
        .split_once("://")
        .ok_or_else(|| bad("not an rtsp:// URL"))?;
    let tls = match scheme.to_ascii_lowercase().as_str() {
        "rtsp" => false,
        "rtsps" => true,
        _ => return Err(bad("the URL must use rtsp:// or rtsps://")),
    };
    let (authority, path) = match rest.find(['/', '?']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let (userinfo, hostport) = match authority.rfind('@') {
        Some(i) => (Some(&authority[..i]), &authority[i + 1..]),
        None => (None, authority),
    };
    let (host, port) = if let Some(h) = hostport.strip_prefix('[') {
        let end = h.find(']').ok_or_else(|| bad("bad IPv6 host"))?;
        let port = h[end + 1..].strip_prefix(':');
        (format!("[{}]", &h[..end]), port)
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) => (h.to_owned(), Some(p)),
            None => (hostport.to_owned(), None),
        }
    };
    if host.is_empty() || host == "[]" {
        return Err(bad("the URL has no host"));
    }
    let port = match port {
        Some(p) => p.parse().map_err(|_| bad("bad port"))?,
        None if tls => 322,
        None => 554,
    };
    let (user, pass) = match userinfo {
        Some(u) => match u.split_once(':') {
            Some((a, b)) => (Some(pct_decode(a)), Some(pct_decode(b))),
            None => (Some(pct_decode(u)), Some(String::new())),
        },
        None => (None, None),
    };
    let path = if path.is_empty() { "/" } else { path };
    let request = format!("{}://{hostport}{path}", if tls { "rtsps" } else { "rtsp" });
    Ok(Url {
        tls,
        host,
        port,
        user,
        pass,
        request,
    })
}

trait Stream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Stream for T {}

/// A parsed RTSP response.
struct Response {
    status: u16,
    reason: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Response {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    fn all(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

/// What arrives on the connection.
enum Incoming {
    Interleaved(u8, Vec<u8>),
    Response(Response),
    /// a request from the server: (method, cseq)
    Request(String, String),
}

/// How long one network operation may take.
#[derive(Clone, Copy, Debug)]
pub struct Timeouts {
    pub open: Duration,
    pub read: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            open: Duration::from_secs(5),
            read: Duration::from_secs(5),
        }
    }
}

/// What the server describes.
#[derive(Clone, Debug)]
pub struct Described {
    pub codec: Codec,
    pub clock_rate: u32,
}

pub struct Session {
    io: Box<dyn Stream>,
    buf: Vec<u8>,
    at: usize,
    url: Url,
    cseq: u32,
    challenge: Option<auth::Challenge>,
    nc: u32,
    session: Option<String>,
    play_url: String,
    keepalive: &'static str,
    keepalive_every: Duration,
    last_keepalive: Instant,
    last_rtcp: Instant,
    rtp_channel: u8,
    rtcp_channel: u8,
    payload_type: u8,
    ssrc: u32,
    depay: depay::Depacketizer,
    /// units a packet completed, not yet handed out (last first)
    pending: Vec<AccessUnit>,
    pub described: Described,
    timeouts: Timeouts,
}

/// The default port's authority form (no `:554` when it is the default).
fn resolve(base: &str, control: Option<&str>) -> String {
    match control {
        None | Some("*") | Some("") => base.to_owned(),
        Some(c) if c.starts_with("rtsp://") || c.starts_with("rtsps://") => c.to_owned(),
        Some(c) => {
            if base.ends_with('/') {
                format!("{base}{c}")
            } else {
                format!("{base}/{c}")
            }
        }
    }
}

fn tls_config() -> Result<Arc<rustls::ClientConfig>, RtspError> {
    use rustls_platform_verifier::BuilderVerifierExt;
    static CFG: std::sync::OnceLock<Result<Arc<rustls::ClientConfig>, String>> =
        std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .and_then(|b| b.with_platform_verifier())
            .map(|b| Arc::new(b.with_no_client_auth()))
            .map_err(|e| e.to_string())
    })
    .clone()
    .map_err(|e| RtspError::new("rtsp_io", format!("TLS setup: {e}")))
}

async fn connect(url: &Url, t: Timeouts) -> Result<Box<dyn Stream>, RtspError> {
    let host = url
        .host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_owned();
    let tcp = tokio::time::timeout(t.open, TcpStream::connect((host.as_str(), url.port)))
        .await
        .map_err(|_| RtspError::new("rtsp_timeout", "the camera did not accept the connection"))?
        .map_err(|e| RtspError::new("rtsp_refused", format!("connect: {e}")))?;
    let _ = tcp.set_nodelay(true);
    if !url.tls {
        return Ok(Box::new(tcp));
    }
    let name = rustls::pki_types::ServerName::try_from(host)
        .map_err(|_| RtspError::new("rtsp_protocol", "bad TLS server name"))?;
    let tls = tokio::time::timeout(
        t.open,
        tokio_rustls::TlsConnector::from(tls_config()?).connect(name, tcp),
    )
    .await
    .map_err(|_| RtspError::new("rtsp_timeout", "the TLS handshake timed out"))?
    .map_err(|e| RtspError::new("rtsp_io", format!("TLS: {e}")))?;
    Ok(Box::new(tls))
}

impl Session {
    /// Connect and start playing the camera's first decodable video track.
    pub async fn open(url: &str, t: Timeouts) -> Result<Self, RtspError> {
        let mut url = parse_url(url)?;
        for _ in 0..4 {
            match Self::try_open(&url, t).await {
                Err(Redirect::To(next)) => {
                    let mut n = parse_url(&next)?;
                    // a redirect keeps the credentials it was given
                    if n.user.is_none() {
                        n.user = url.user.clone();
                        n.pass = url.pass.clone();
                    }
                    url = n;
                }
                Err(Redirect::Fail(e)) => return Err(e),
                Ok(s) => return Ok(s),
            }
        }
        Err(RtspError::new("rtsp_protocol", "too many redirects"))
    }

    async fn try_open(url: &Url, t: Timeouts) -> Result<Self, Redirect> {
        let io = connect(url, t).await?;
        let mut s = Session {
            io,
            buf: Vec::with_capacity(1 << 16),
            at: 0,
            url: url.clone(),
            cseq: 0,
            challenge: None,
            nc: 0,
            session: None,
            play_url: url.request.clone(),
            keepalive: "OPTIONS",
            keepalive_every: Duration::from_secs(30),
            last_keepalive: Instant::now(),
            last_rtcp: Instant::now(),
            rtp_channel: 0,
            rtcp_channel: 1,
            payload_type: 0,
            ssrc: rand::random(),
            depay: depay::Depacketizer::new(Codec::H264, Vec::new()),
            pending: Vec::new(),
            described: Described {
                codec: Codec::H264,
                clock_rate: 90_000,
            },
            timeouts: t,
        };
        let req = url.request.clone();
        let opts = s.call("OPTIONS", &req, &[]).await?;
        if opts.status == 200
            && opts
                .header("Public")
                .is_some_and(|p| p.split(',').any(|m| m.trim() == "GET_PARAMETER"))
        {
            s.keepalive = "GET_PARAMETER";
        }
        let d = s
            .call("DESCRIBE", &req, &[("Accept", "application/sdp")])
            .await?;
        if matches!(d.status, 301 | 302 | 303 | 305 | 307)
            && let Some(loc) = d.header("Location")
        {
            return Err(Redirect::To(loc.to_owned()));
        }
        expect_ok(&d, "DESCRIBE")?;
        let base = d
            .header("Content-Base")
            .or(d.header("Content-Location"))
            .map(str::to_owned)
            .unwrap_or_else(|| req.clone());
        let text = String::from_utf8_lossy(&d.body).into_owned();
        let desc = sdp::parse(&text).map_err(|m| RtspError::new("rtsp_unsupported", m))?;
        let track = resolve(&base, desc.video.control.as_deref());
        let r = s
            .call(
                "SETUP",
                &track,
                &[("Transport", "RTP/AVP/TCP;unicast;interleaved=0-1")],
            )
            .await?;
        expect_ok(&r, "SETUP")?;
        let sess = r
            .header("Session")
            .ok_or_else(|| RtspError::new("rtsp_protocol", "SETUP answered without a Session"))?;
        let mut parts = sess.split(';');
        s.session = parts.next().map(|v| v.trim().to_owned());
        for p in parts {
            if let Some(v) = p.trim().strip_prefix("timeout=")
                && let Ok(secs) = v.trim().parse::<u64>()
            {
                s.keepalive_every = Duration::from_secs((secs / 2).clamp(5, 60));
            }
        }
        if let Some(tr) = r.header("Transport")
            && let Some(iv) = tr
                .split(';')
                .find_map(|p| p.trim().strip_prefix("interleaved="))
        {
            let mut ch = iv.split('-').filter_map(|c| c.trim().parse::<u8>().ok());
            if let Some(a) = ch.next() {
                s.rtp_channel = a;
                s.rtcp_channel = ch.next().unwrap_or(a.wrapping_add(1));
            }
        } else if r.header("Transport").is_some_and(|tr| !tr.contains("TCP")) {
            return Err(RtspError::new(
                "rtsp_unsupported",
                "the camera refused RTP over the RTSP connection",
            )
            .into());
        }
        s.play_url = match desc.control.as_deref() {
            Some(c) if c != "*" => resolve(&base, Some(c)),
            _ => base.clone(),
        };
        let play = s.play_url.clone();
        let r = s.call("PLAY", &play, &[("Range", "npt=0.000-")]).await?;
        expect_ok(&r, "PLAY")?;
        s.payload_type = desc.video.payload_type;
        s.described = Described {
            codec: desc.video.codec,
            clock_rate: desc.video.clock_rate,
        };
        s.depay = depay::Depacketizer::new(desc.video.codec, desc.video.params);
        s.last_keepalive = Instant::now();
        Ok(s)
    }

    /// The depacketizer's counters (packets, losses, units, drops).
    pub fn stats(&self) -> Stats {
        self.depay.stats
    }

    /// The next whole access unit.
    pub async fn next(&mut self) -> Result<AccessUnit, RtspError> {
        loop {
            if let Some(au) = self.pending.pop() {
                return Ok(au);
            }
            self.housekeeping().await?;
            match self.read().await? {
                Incoming::Interleaved(ch, pkt) if ch == self.rtp_channel => {
                    if let Some((pt, rtp)) = depay::parse_rtp(&pkt)
                        && pt == self.payload_type
                    {
                        let mut units = self.depay.push(&rtp);
                        units.reverse();
                        self.pending = units;
                    }
                }
                Incoming::Interleaved(..) | Incoming::Response(_) => {}
                Incoming::Request(method, cseq) => {
                    let status = if matches!(method.as_str(), "OPTIONS" | "GET_PARAMETER") {
                        "200 OK"
                    } else {
                        "501 Not Implemented"
                    };
                    let msg = format!("RTSP/1.0 {status}\r\nCSeq: {cseq}\r\n\r\n");
                    self.io.write_all(msg.as_bytes()).await.map_err(io)?;
                }
            }
        }
    }

    /// Keepalives and receiver reports, when due.
    async fn housekeeping(&mut self) -> Result<(), RtspError> {
        if self.last_keepalive.elapsed() >= self.keepalive_every {
            self.last_keepalive = Instant::now();
            let url = self.play_url.clone();
            let msg = self.request(self.keepalive, &url, &[]);
            self.io.write_all(msg.as_bytes()).await.map_err(io)?;
        }
        if self.last_rtcp.elapsed() >= Duration::from_secs(5) {
            self.last_rtcp = Instant::now();
            // an empty receiver report and an SDES CNAME (a compound packet)
            let mut p = vec![0x80, 201, 0, 1];
            p.extend_from_slice(&self.ssrc.to_be_bytes());
            let cname = b"paddock";
            let sdes_len = (4 + 2 + cname.len() + 1).div_ceil(4) * 4;
            p.extend_from_slice(&[0x81, 202]);
            p.extend_from_slice(&((sdes_len / 4) as u16).to_be_bytes());
            p.extend_from_slice(&self.ssrc.to_be_bytes());
            p.extend_from_slice(&[1, cname.len() as u8]);
            p.extend_from_slice(cname);
            while p.len() < 8 + 4 + sdes_len {
                p.push(0);
            }
            let mut frame = vec![b'$', self.rtcp_channel];
            frame.extend_from_slice(&(p.len() as u16).to_be_bytes());
            frame.extend_from_slice(&p);
            self.io.write_all(&frame).await.map_err(io)?;
        }
        Ok(())
    }

    /// End the session (best effort; the connection closes either way).
    pub async fn teardown(mut self) {
        let url = self.play_url.clone();
        let msg = self.request("TEARDOWN", &url, &[]);
        let _ =
            tokio::time::timeout(Duration::from_secs(1), self.io.write_all(msg.as_bytes())).await;
        let _ = tokio::time::timeout(Duration::from_secs(1), self.io.shutdown()).await;
    }

    fn request(&mut self, method: &str, url: &str, extra: &[(&str, &str)]) -> String {
        self.cseq += 1;
        let mut m = format!(
            "{method} {url} RTSP/1.0\r\nCSeq: {}\r\nUser-Agent: Paddock\r\n",
            self.cseq
        );
        if let (Some(c), Some(user)) = (&self.challenge, &self.url.user) {
            self.nc += 1;
            let cnonce = format!("{:016x}", rand::random::<u64>());
            let pass = self.url.pass.clone().unwrap_or_default();
            m.push_str(&format!(
                "Authorization: {}\r\n",
                auth::answer(c, user, &pass, method, url, self.nc, &cnonce)
            ));
        }
        if let Some(s) = &self.session {
            m.push_str(&format!("Session: {s}\r\n"));
        }
        for (k, v) in extra {
            m.push_str(&format!("{k}: {v}\r\n"));
        }
        m.push_str("\r\n");
        m
    }

    /// Send a request and wait for its response (answering one 401 with the
    /// URL's credentials).
    async fn call(
        &mut self,
        method: &str,
        url: &str,
        extra: &[(&str, &str)],
    ) -> Result<Response, RtspError> {
        for attempt in 0..2 {
            let msg = self.request(method, url, extra);
            self.io.write_all(msg.as_bytes()).await.map_err(io)?;
            let cseq = self.cseq.to_string();
            let r = loop {
                match self.read().await? {
                    Incoming::Response(r) if r.header("CSeq").is_none_or(|c| c.trim() == cseq) => {
                        break r;
                    }
                    _ => continue,
                }
            };
            if r.status == 401 && attempt == 0 && self.url.user.is_some() {
                let c = auth::pick(&r.all("WWW-Authenticate")).ok_or_else(|| {
                    RtspError::new(
                        "rtsp_unauthorized",
                        "the camera asks for an authentication scheme this client does not speak",
                    )
                })?;
                // a stale nonce gets one fresh try; the same challenge twice is a wrong password
                self.challenge = Some(c);
                self.nc = 0;
                continue;
            }
            if r.status == 401 {
                return Err(RtspError::new(
                    "rtsp_unauthorized",
                    if self.url.user.is_some() {
                        "the camera refused the URL's credentials"
                    } else {
                        "the camera wants credentials (put them in the URL)"
                    },
                ));
            }
            return Ok(r);
        }
        unreachable!("the loop returns")
    }

    async fn fill(&mut self, deadline: Instant) -> Result<(), RtspError> {
        if self.at > 0 && self.at == self.buf.len() {
            self.buf.clear();
            self.at = 0;
        } else if self.at > (1 << 20) {
            self.buf.drain(..self.at);
            self.at = 0;
        }
        let mut chunk = [0u8; 16384];
        let left = deadline.saturating_duration_since(Instant::now());
        let n = tokio::time::timeout(left, self.io.read(&mut chunk))
            .await
            .map_err(|_| RtspError::new("rtsp_timeout", "the camera stopped sending"))?
            .map_err(io)?;
        if n == 0 {
            return Err(RtspError::new(
                "rtsp_io",
                "the camera closed the connection",
            ));
        }
        self.buf.extend_from_slice(&chunk[..n]);
        Ok(())
    }

    async fn read(&mut self) -> Result<Incoming, RtspError> {
        let deadline = Instant::now() + self.timeouts.read;
        loop {
            let b = &self.buf[self.at..];
            if b.first() == Some(&b'$') {
                if b.len() >= 4 {
                    let n = u16::from_be_bytes([b[2], b[3]]) as usize;
                    if b.len() >= 4 + n {
                        let (ch, pkt) = (b[1], b[4..4 + n].to_vec());
                        self.at += 4 + n;
                        return Ok(Incoming::Interleaved(ch, pkt));
                    }
                }
            } else if let Some(end) = find(b, b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&b[..end]).into_owned();
                let mut lines = head.split("\r\n");
                let first = lines.next().unwrap_or("").to_owned();
                let headers: Vec<(String, String)> = lines
                    .filter_map(|l| l.split_once(':'))
                    .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
                    .collect();
                let len = headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("Content-Length"))
                    .and_then(|(_, v)| v.parse::<usize>().ok())
                    .unwrap_or(0);
                if len > 1 << 20 {
                    return Err(RtspError::new("rtsp_protocol", "an oversized RTSP message"));
                }
                if b.len() >= end + 4 + len {
                    let body = b[end + 4..end + 4 + len].to_vec();
                    self.at += end + 4 + len;
                    if let Some(rest) = first.strip_prefix("RTSP/1.0 ") {
                        let (code, reason) = rest.split_once(' ').unwrap_or((rest, ""));
                        let status = code.parse().map_err(|_| {
                            RtspError::new("rtsp_protocol", format!("bad status line {first:?}"))
                        })?;
                        return Ok(Incoming::Response(Response {
                            status,
                            reason: reason.to_owned(),
                            headers,
                            body,
                        }));
                    }
                    let method = first.split(' ').next().unwrap_or("").to_owned();
                    let cseq = headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("CSeq"))
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default();
                    return Ok(Incoming::Request(method, cseq));
                }
            } else if !b.is_empty() && !b.starts_with(b"RTSP") && !b[0].is_ascii_uppercase() {
                // out of step (a server bug or garbage): skip to the next frame
                let skip = b.iter().position(|&c| c == b'$').unwrap_or(b.len());
                self.at += skip.max(1);
                continue;
            }
            if self.buf.len() - self.at > (2 << 20) {
                return Err(RtspError::new(
                    "rtsp_protocol",
                    "an unparseable message from the camera",
                ));
            }
            self.fill(deadline).await?;
        }
    }
}

fn find(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

fn expect_ok(r: &Response, what: &str) -> Result<(), RtspError> {
    match r.status {
        200..=299 => Ok(()),
        404 => Err(RtspError::new(
            "rtsp_not_found",
            format!("{what}: the camera has no such stream"),
        )),
        461 => Err(RtspError::new(
            "rtsp_unsupported",
            format!("{what}: the camera refused TCP transport"),
        )),
        s => Err(RtspError::new(
            "rtsp_protocol",
            format!("{what}: {s} {}", r.reason),
        )),
    }
}

/// A failed open that may be a redirect to follow.
enum Redirect {
    To(String),
    Fail(RtspError),
}

impl From<RtspError> for Redirect {
    fn from(e: RtspError) -> Self {
        Redirect::Fail(e)
    }
}

/// A stream position on 64 bits from wrapping 32-bit RTP timestamps.
#[derive(Default)]
pub struct Unwrap {
    last: Option<u32>,
    base: i64,
}

impl Unwrap {
    pub fn next(&mut self, ts: u32) -> i64 {
        if let Some(l) = self.last {
            let d = ts.wrapping_sub(l) as i32 as i64;
            self.base += d;
        } else {
            self.base = ts as i64;
        }
        self.last = Some(ts);
        self.base
    }
}

/// The URL shown to people: no credentials, no query (InsightFace Server's
/// redaction).
pub fn redacted(url: &str) -> String {
    let Some((scheme, rest)) = url.trim().split_once("://") else {
        return "rtsp://unknown/".into();
    };
    let (authority, path) = match rest.find(['/', '?', '#']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let hostport = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let path = path.split(['?', '#']).next().unwrap_or("");
    let path = if path.is_empty() { "/" } else { path };
    format!(
        "{}://{}{path}",
        scheme.to_ascii_lowercase(),
        hostport.to_ascii_lowercase()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_split_credentials_and_default_ports() {
        let u =
            parse_url("rtsp://viewer:se%40cret@192.168.1.20:8554/live?token=private").expect("url");
        assert_eq!((u.host.as_str(), u.port), ("192.168.1.20", 8554));
        assert_eq!(
            (u.user.as_deref(), u.pass.as_deref()),
            (Some("viewer"), Some("se@cret"))
        );
        assert_eq!(u.request, "rtsp://192.168.1.20:8554/live?token=private");
        let u = parse_url("rtsps://[fe80::1]/a").expect("url");
        assert_eq!((u.host.as_str(), u.port, u.tls), ("[fe80::1]", 322, true));
        assert!(parse_url("http://x/").is_err());
        assert_eq!(
            redacted("rtsp://viewer:secret@192.168.1.20:8554/live?token=private"),
            "rtsp://192.168.1.20:8554/live"
        );
        assert_eq!(redacted("rtsp://cam.local/"), "rtsp://cam.local/");
    }

    #[test]
    fn control_urls_resolve() {
        assert_eq!(
            resolve("rtsp://h/s", Some("trackID=1")),
            "rtsp://h/s/trackID=1"
        );
        assert_eq!(
            resolve("rtsp://h/s/", Some("trackID=1")),
            "rtsp://h/s/trackID=1"
        );
        assert_eq!(resolve("rtsp://h/s/", Some("*")), "rtsp://h/s/");
        assert_eq!(resolve("rtsp://h/s", Some("rtsp://o/t")), "rtsp://o/t");
    }

    #[test]
    fn timestamps_unwrap() {
        let mut u = Unwrap::default();
        assert_eq!(u.next(u32::MAX - 10), (u32::MAX - 10) as i64);
        assert_eq!(u.next(5), u32::MAX as i64 + 6);
    }
}
