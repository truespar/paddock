//! Camera URLs at rest: AES-256-GCM under a key kept beside the gallery
//! (`monitor-credentials.key`, 32 random bytes, owner-only), each value bound
//! to its monitor by the associated data (`monitor:<id>`), stored as
//! `v1.<base64url(nonce | ciphertext | tag)>` - InsightFace Server's
//! `SecretCodec` format. A database copied without the key file reveals no
//! credentials, and a sealed URL moved to another monitor's row does not open.

use std::io::{Read, Write};
use std::path::Path;

use aws_lc_rs::aead::{AES_256_GCM, Aad, LessSafeKey, NONCE_LEN, Nonce, UnboundKey};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use base64::Engine;

pub struct Seal {
    key: LessSafeKey,
}

impl Seal {
    /// The key at `path`, created on first use.
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        let mut key = [0u8; 32];
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        match o.open(path) {
            Ok(mut f) => {
                SystemRandom::new()
                    .fill(&mut key)
                    .map_err(|_| "no system randomness".to_string())?;
                f.write_all(&key)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                f.sync_all()
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                // a symlink planted at the key's path is refused
                if std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
                    return Err(format!("{} is a symlink", path.display()));
                }
                let mut f =
                    std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let mut v = Vec::new();
                f.read_to_end(&mut v)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                key = v.try_into().map_err(|_| {
                    "the monitor credential key must hold exactly 32 bytes".to_string()
                })?;
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        let key = UnboundKey::new(&AES_256_GCM, &key).map_err(|_| "bad key".to_string())?;
        Ok(Self {
            key: LessSafeKey::new(key),
        })
    }

    pub fn seal(&self, value: &str, scope: &str) -> Result<String, String> {
        let mut nonce = [0u8; NONCE_LEN];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| "no system randomness".to_string())?;
        let mut buf = value.as_bytes().to_vec();
        self.key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(scope.as_bytes()),
                &mut buf,
            )
            .map_err(|_| "seal failed".to_string())?;
        let mut out = nonce.to_vec();
        out.extend_from_slice(&buf);
        Ok(format!(
            "v1.{}",
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(out)
        ))
    }

    pub fn open_value(&self, sealed: &str, scope: &str) -> Result<String, String> {
        let bad = || "the stored camera credentials could not be decrypted".to_string();
        let b = sealed.strip_prefix("v1.").ok_or_else(bad)?;
        let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(b)
            .map_err(|_| bad())?;
        if raw.len() < NONCE_LEN + 16 {
            return Err(bad());
        }
        let (n, ct) = raw.split_at(NONCE_LEN);
        let nonce = Nonce::try_assume_unique_for_key(n).map_err(|_| bad())?;
        let mut buf = ct.to_vec();
        let plain = self
            .key
            .open_in_place(nonce, Aad::from(scope.as_bytes()), &mut buf)
            .map_err(|_| bad())?;
        String::from_utf8(plain.to_vec()).map_err(|_| bad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_binds_the_scope() {
        let dir = tempfile::tempdir().expect("tmp");
        let p = dir.path().join("k.key");
        let s = Seal::open(&p).expect("key");
        let v = s
            .seal("rtsp://viewer:secret@cam/live", "monitor:a")
            .expect("seal");
        assert!(v.starts_with("v1.") && !v.contains("secret"));
        assert_eq!(
            s.open_value(&v, "monitor:a").as_deref(),
            Ok("rtsp://viewer:secret@cam/live")
        );
        assert!(s.open_value(&v, "monitor:b").is_err());
        // the same key file opens it again
        let s2 = Seal::open(&p).expect("key");
        assert!(s2.open_value(&v, "monitor:a").is_ok());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&p).expect("key").permissions().mode() & 0o777,
                0o600
            );
        }
    }
}
