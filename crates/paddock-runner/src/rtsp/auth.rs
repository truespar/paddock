//! RTSP authentication: Basic (RFC 7617) and Digest (RFC 2617 / RFC 7616,
//! MD5 and SHA-256, with or without `qop=auth`) answered to a 401's
//! `WWW-Authenticate`. Digest is preferred when a camera offers both.

use base64::Engine;
use md5::Digest as _;

#[derive(Clone, Debug, PartialEq)]
pub enum Challenge {
    Basic,
    Digest {
        realm: String,
        nonce: String,
        opaque: Option<String>,
        algorithm: String,
        /// qop=auth offered
        qop_auth: bool,
    },
}

/// Split `k=v, k="v, w"` parameters.
fn params(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = s.trim();
    while !rest.is_empty() {
        let Some((k, r)) = rest.split_once('=') else {
            break;
        };
        let k = k.trim().trim_start_matches(',').trim().to_ascii_lowercase();
        let r = r.trim_start();
        let (v, r) = if let Some(q) = r.strip_prefix('"') {
            let end = q.find('"').unwrap_or(q.len());
            (q[..end].to_owned(), q.get(end + 1..).unwrap_or(""))
        } else {
            let end = r.find(',').unwrap_or(r.len());
            (r[..end].trim().to_owned(), &r[end..])
        };
        out.push((k, v));
        rest = r.trim_start_matches([',', ' ']);
    }
    out
}

/// The strongest challenge among a 401's `WWW-Authenticate` values.
pub fn pick(headers: &[&str]) -> Option<Challenge> {
    let mut basic = false;
    let mut best: Option<Challenge> = None;
    for h in headers {
        let h = h.trim();
        let (scheme, rest) = h.split_once(' ').unwrap_or((h, ""));
        if scheme.eq_ignore_ascii_case("basic") {
            basic = true;
        } else if scheme.eq_ignore_ascii_case("digest") {
            let p = params(rest);
            let get = |k: &str| p.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
            let algorithm = get("algorithm")
                .unwrap_or_else(|| "MD5".into())
                .to_ascii_uppercase();
            if algorithm != "MD5" && algorithm != "SHA-256" {
                continue;
            }
            let c = Challenge::Digest {
                realm: get("realm").unwrap_or_default(),
                nonce: get("nonce").unwrap_or_default(),
                opaque: get("opaque"),
                qop_auth: get("qop").is_some_and(|q| q.split(',').any(|x| x.trim() == "auth")),
                algorithm,
            };
            // SHA-256 over MD5 when both are offered
            let better = match (&best, &c) {
                (None, _) => true,
                (
                    Some(Challenge::Digest { algorithm: a, .. }),
                    Challenge::Digest { algorithm: b, .. },
                ) => a == "MD5" && b == "SHA-256",
                _ => false,
            };
            if better {
                best = Some(c);
            }
        }
    }
    best.or(basic.then_some(Challenge::Basic))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn h(alg: &str, s: &str) -> String {
    if alg == "SHA-256" {
        hex(&sha2::Sha256::digest(s.as_bytes()))
    } else {
        hex(&md5::Md5::digest(s.as_bytes()))
    }
}

/// The Authorization header value for one request.
pub fn answer(
    c: &Challenge,
    user: &str,
    pass: &str,
    method: &str,
    uri: &str,
    nc: u32,
    cnonce: &str,
) -> String {
    match c {
        Challenge::Basic => format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"))
        ),
        Challenge::Digest {
            realm,
            nonce,
            opaque,
            algorithm,
            qop_auth,
        } => {
            let ha1 = h(algorithm, &format!("{user}:{realm}:{pass}"));
            let ha2 = h(algorithm, &format!("{method}:{uri}"));
            let nc = format!("{nc:08x}");
            let response = if *qop_auth {
                h(
                    algorithm,
                    &format!("{ha1}:{nonce}:{nc}:{cnonce}:auth:{ha2}"),
                )
            } else {
                h(algorithm, &format!("{ha1}:{nonce}:{ha2}"))
            };
            let mut v = format!(
                "Digest username=\"{user}\", realm=\"{realm}\", nonce=\"{nonce}\", uri=\"{uri}\", response=\"{response}\""
            );
            if algorithm != "MD5" {
                v.push_str(&format!(", algorithm={algorithm}"));
            }
            if *qop_auth {
                v.push_str(&format!(", qop=auth, nc={nc}, cnonce=\"{cnonce}\""));
            }
            if let Some(o) = opaque {
                v.push_str(&format!(", opaque=\"{o}\""));
            }
            v
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc2617_example() {
        let c = pick(&[
            "Digest realm=\"testrealm@host.com\", qop=\"auth,auth-int\", \
             nonce=\"dcd98b7102dd2f0e8b11d0f600bfb0c093\", opaque=\"5ccc069c403ebaf9f0171e9517f40e41\"",
        ])
        .expect("challenge");
        let a = answer(
            &c,
            "Mufasa",
            "Circle Of Life",
            "GET",
            "/dir/index.html",
            1,
            "0a4f113b",
        );
        assert!(
            a.contains("response=\"6629fae49393a05397450978507c4ef1\""),
            "{a}"
        );
        assert!(
            a.contains("nc=00000001") && a.contains("opaque=\"5ccc069c403ebaf9f0171e9517f40e41\"")
        );
    }

    #[test]
    fn rfc7616_sha256_example() {
        let c = pick(&[
            "Digest realm=\"http-auth@example.org\", qop=\"auth, auth-int\", algorithm=SHA-256, \
             nonce=\"7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v\", opaque=\"FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS\"",
            "Digest realm=\"http-auth@example.org\", qop=\"auth, auth-int\", algorithm=MD5, \
             nonce=\"7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v\", opaque=\"FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS\"",
        ])
        .expect("challenge");
        let a = answer(
            &c,
            "Mufasa",
            "Circle of Life",
            "GET",
            "/dir/index.html",
            1,
            "f2/wE4q74E6zIJEtWaHKaf5wv/H5QzzpXusqGemxURZJ",
        );
        assert!(
            a.contains(
                "response=\"753927fa0e85d155564e2e272a28d1802ca10daf4496794697cf8db5856cb6c1\""
            ),
            "{a}"
        );
    }

    #[test]
    fn basic_when_alone() {
        assert_eq!(pick(&["Basic realm=\"cam\""]), Some(Challenge::Basic));
        let a = answer(
            &Challenge::Basic,
            "admin",
            "secret",
            "DESCRIBE",
            "rtsp://x/",
            1,
            "",
        );
        assert_eq!(a, "Basic YWRtaW46c2VjcmV0");
    }
}
