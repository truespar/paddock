//! The embedders' calibration: the verdict cache that lets a warm start skip
//! the calibration encodes, and the synthetic corpora those encodes rank.

use std::path::{Path, PathBuf};

/// Calibration-verdict disk cache: the verdict is deterministic per
/// (model bytes, kernel pack bytes, corpus schema), so cache it and skip
/// the ~2-5 s of calibration encodes on every start. Model and pack are
/// fingerprinted by (size, FNV-64 of the first + last MiB) - cheap, and any
/// real content change (different quant, different model, rebuilt pack with
/// changed kernel numerics) moves it. Bump SCHEMA when the corpus, the
/// ladder names, or the acceptance rule change.
const CALIB_SCHEMA: u32 = 6; // v6: F8Smooth rungs + dual-alpha s-vector blobs

fn fnv1a64(chunks: &[&[u8]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for c in chunks {
        for &b in *c {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// (size, FNV-64 over size + first MiB + last MiB) of a file.
fn file_fingerprint(path: &Path) -> std::io::Result<(u64, u64)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len();
    let n = (1 << 20).min(size as usize);
    let mut head = vec![0u8; n];
    f.read_exact(&mut head)?;
    let mut tail = vec![0u8; n];
    f.seek(SeekFrom::End(-(n as i64)))?;
    f.read_exact(&mut tail)?;
    Ok((size, fnv1a64(&[&size.to_le_bytes(), &head, &tail])))
}

#[derive(serde::Serialize, serde::Deserialize)]
struct CalibCacheEntry {
    schema: u32,
    model_size: u64,
    model_hash: String,
    pack_size: u64,
    pack_hash: String,
    profile: String,
    /// Base64 of the engine's SmoothQuant s-vector export - lets a warm
    /// start apply a smooth profile without re-running the stats encode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    smooth: Option<String>,
}

/// Where a model's calibration verdict lives:
/// `<data root>/cache/calib/bs-<model_hash>.json` (three-mode root).
fn calib_cache_path(model_hash: u64) -> Option<PathBuf> {
    Some(
        paddock_admin::data_root()
            .join("cache")
            .join("calib")
            .join(format!("bs-{model_hash:016x}.json")),
    )
}

/// Look up a cached verdict for (model, pack). Returns (cache_path, entry
/// fingerprints, cached profile if valid). IO errors degrade to a miss.
pub struct CalibCache {
    path: Option<PathBuf>,
    entry: CalibCacheEntry,
}

impl CalibCache {
    pub fn probe(model: &Path, pack: Option<&Path>) -> (Self, Option<(String, Option<Vec<u8>>)>) {
        let (msize, mhash) = file_fingerprint(model).unwrap_or((0, 0));
        let (psize, phash) = pack
            .and_then(|p| file_fingerprint(p).ok())
            .unwrap_or((0, 0));
        let entry = CalibCacheEntry {
            schema: CALIB_SCHEMA,
            model_size: msize,
            model_hash: format!("{mhash:016x}"),
            pack_size: psize,
            pack_hash: format!("{phash:016x}"),
            profile: String::new(),
            smooth: None,
        };
        let path = if mhash != 0 {
            calib_cache_path(mhash)
        } else {
            None
        };
        let cached = path
            .as_deref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<CalibCacheEntry>(&b).ok())
            .filter(|c| {
                c.schema == entry.schema
                    && c.model_size == entry.model_size
                    && c.model_hash == entry.model_hash
                    && c.pack_size == entry.pack_size
                    && c.pack_hash == entry.pack_hash
            })
            .map(|c| {
                let smooth = c.smooth.as_deref().and_then(|b| {
                    use base64::Engine as _;
                    base64::engine::general_purpose::STANDARD.decode(b).ok()
                });
                (c.profile, smooth)
            });
        (Self { path, entry }, cached)
    }

    /// Persist a verdict (best-effort: cache failures must never fail a
    /// load). `smooth` carries the engine's s-vector export for smooth
    /// profiles.
    pub fn store(mut self, profile: &str, smooth: Option<Vec<u8>>) {
        let Some(path) = self.path.take() else { return };
        self.entry.profile = profile.to_owned();
        self.entry.smooth = smooth.map(|b| {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD.encode(b)
        });
        let write = || -> std::io::Result<()> {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let body = serde_json::to_vec_pretty(&self.entry)?;
            std::fs::write(&path, body)
        };
        if let Err(e) = write() {
            tracing::warn!(path = %path.display(), error = %e, "calibration cache write failed");
        }
    }
}

/// Reranker calibration task: 16 queries x 12 candidate docs each (the
/// known-relevant passage among 11 distractors from the same generator as
/// [`calib_corpus`]); the metric is the yes/no judge's ranking of the
/// relevant doc. Returns (query, docs, relevant-index-in-docs) triples.
pub fn calib_rerank_corpus() -> Vec<(String, Vec<String>, usize)> {
    let (texts, n_docs, rel) = calib_corpus();
    let mut out = Vec::with_capacity(16);
    for qi in 0..16 {
        let query = texts[n_docs + qi * 4].clone();
        let target = rel[qi * 4];
        let rel_idx = (qi * 5) % 12; // deterministic, varies the answer slot
        let mut docs = Vec::with_capacity(12);
        for j in 0..12 {
            if j == rel_idx {
                docs.push(texts[target].clone());
            } else {
                // HARD negatives: consecutive corpus docs share the query's
                // subject (the corpus is subject-major), differing only in
                // verb/object - unrelated distractors saturate the judge
                // (measured 16/16 everywhere) and discriminate nothing
                let d = (target + j + 1) % n_docs;
                docs.push(texts[d].clone());
            }
        }
        out.push((query, docs, rel_idx));
    }
    out
}

/// The load-time calibration corpus: 384 distinct synthetic passages and 64
/// paraphrase queries with known source docs - the same retrieval task as
/// the offline `qwen3_embed_quality` gate (keep the two generators in sync),
/// so the load-time verdict and the offline gate agree by construction.
/// Returns (texts docs-then-queries, n_docs, per-query source index).
pub fn calib_corpus() -> (Vec<String>, usize, Vec<usize>) {
    const SUBJECTS: [&str; 8] = [
        "the migration scheduler",
        "a coral reef ecosystem",
        "the bond portfolio",
        "a convolutional network",
        "the volcanic monitoring array",
        "an ancient trade route",
        "the fermentation process",
        "a distributed cache layer",
    ];
    const VERBS: [&str; 8] = [
        "coordinates",
        "degrades under",
        "hedges against",
        "classifies",
        "detects precursors of",
        "connected",
        "converts sugars during",
        "invalidates entries after",
    ];
    const OBJECTS: [&str; 6] = [
        "seasonal workload spikes across regions",
        "sustained thermal stress and acidification",
        "interest rate shocks in emerging markets",
        "handwritten postal codes at scale",
        "major eruptions weeks in advance",
        "inland cities with coastal ports",
    ];
    let mut texts = Vec::new();
    for (i, s) in SUBJECTS.iter().enumerate() {
        for (j, v) in VERBS.iter().enumerate() {
            for (k, o) in OBJECTS.iter().enumerate() {
                let idx = (i * VERBS.len() + j) * OBJECTS.len() + k;
                texts.push(format!(
                    "Report {idx}: field observations confirm that {s} {v} {o}, \
                     which analysts consider significant for planning cycle {}.",
                    idx % 17
                ));
            }
        }
    }
    let n_docs = texts.len();
    let mut rel = Vec::with_capacity(64);
    for qi in 0..64 {
        let doc = qi * 6;
        let i = doc / (VERBS.len() * OBJECTS.len());
        let j = (doc / OBJECTS.len()) % VERBS.len();
        let k = doc % OBJECTS.len();
        texts.push(format!(
            "Which report documents that {} {} {}?",
            SUBJECTS[i], VERBS[j], OBJECTS[k]
        ));
        rel.push(doc);
    }
    (texts, n_docs, rel)
}
