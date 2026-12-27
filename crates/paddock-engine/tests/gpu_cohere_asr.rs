//! Cohere Transcribe 2 on CUDA against transformers in float32.
//!
//! Fixtures (one directory each under `COHERE_ASR_ORACLE`, default
//! `<models>/cohere-asr-oracle/2b`) come from the transformers oracle
//! (`cohere_asr_torch_oracle.py`): transformers 5.27.1 in f32 on the GPU
//! with TF32 off - the precision that reproduces the repo's
//! `tests/samples.json` 56 of 56 - chunk by chunk as the processor cuts the
//! clip, with the dither noise it added, the normalized mel, the encoder's
//! planes, both alignment heads' logits and the greedy decode.
//!
//! The lane runs the f16 class (module note in `gpu_model/cohere_asr`), so
//! the gates are bands, measured against the oracle rather than bit-exact:
//! the mel is F32-class, the encoder planes hold the class's error relative
//! to each plane's RMS, the alignment heads (F32 class) agree to their
//! arithmetic, and the greedy tokens are the oracle's but for a near tie
//! (the oracle's own top-2 gap at the first difference under `TIE`).
//!
//! `PADDOCK_HEAVY_TESTS=1` runs it.

mod common;

use std::path::{Path, PathBuf};

use paddock_engine::gpu_model::cohere_asr::{EncoderClass, GpuCohereAsr, PassPlan};
use paddock_models::cohere_asr::dither;
use paddock_models::safetensors::{SafetensorsFile, StDtype};

/// A first difference whose oracle top-2 gap is under this (nats) is a near
/// tie the class may flip.
const TIE: f32 = 0.5;

/// RMS of the difference over the plane's RMS, per plane. The f16 class's
/// error starts at the subsampler (~2e-4) and grows through 48 blocks on the
/// model's outlier channels; transformers' own bf16 inference drifts 10-30x
/// more on the same chunks (final rows 5e-2 .. 2e-1 against f32), so the
/// encoder bands sit well inside the reference's own inference class. The
/// heads run the F32 class and inherit the encoder's drift at their input.
const BANDS: [(&str, f64); 10] = [
    ("feats", 1e-5),
    ("sub", 1e-3),
    ("h1", 1e-3),
    ("h_ts", 1e-2),
    ("h_bd", 2e-2),
    ("x", 1e-1),
    ("enc", 5e-2),
    ("proj", 5e-2),
    ("ctc", 1e-2),
    ("bnd", 2e-2),
];

fn band(what: &str) -> f64 {
    BANDS.iter().find(|(n, _)| *n == what).map_or(0.0, |b| b.1)
}

fn plane(f: &SafetensorsFile, name: &str) -> Vec<f32> {
    let (t, b) = f
        .bytes(name)
        .unwrap_or_else(|| panic!("fixture plane {name} missing"));
    match t.dtype {
        StDtype::F32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        StDtype::I64 => b
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as f32)
            .collect(),
        other => panic!("{name}: dtype {other:?}"),
    }
}

/// (largest |difference| / the reference's RMS, RMS of the difference / the
/// reference's RMS, where the largest difference sits)
fn rel(got: &[f32], want: &[f32]) -> (f64, f64, usize) {
    assert_eq!(got.len(), want.len(), "plane lengths");
    let mut rms = 0f64;
    let mut drms = 0f64;
    let mut max = 0f64;
    let mut at = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (g as f64 - w as f64).abs();
        rms += (w as f64) * (w as f64);
        drms += d * d;
        if d > max {
            max = d;
            at = i;
        }
    }
    let n = want.len().max(1) as f64;
    let r = (rms / n).sqrt().max(1e-30);
    (max / r, (drms / n).sqrt() / r, at)
}

fn root() -> PathBuf {
    std::env::var_os("COHERE_ASR_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("paddock/models/cohere-asr-oracle/2b")
        })
}

#[test]
fn cohere_asr_matches_the_f32_reference() {
    if !common::heavy() {
        return;
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root())
        .map(|r| r.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    dirs.retain(|d| d.join("meta.json").exists());
    dirs.retain(|d| std::env::var("COHERE_ONLY").map_or(true, |o| d.ends_with(o)));
    dirs.sort();
    if dirs.is_empty() {
        common::missing(&format!(
            "no Cohere ASR fixtures under {}",
            root().display()
        ));
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if !exec.has_cohere_asr() {
        common::missing("this pack predates the Cohere Transcribe 2 lane (slots 1156-1168)");
        return;
    }
    let mut model: Option<(String, GpuCohereAsr)> = None;
    let mut failures = Vec::new();
    for dir in &dirs {
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("meta.json")).unwrap()).unwrap();
        let weights = meta["model"].as_str().expect("meta.model").to_owned();
        if model.as_ref().is_none_or(|(w, _)| *w != weights) {
            let m =
                GpuCohereAsr::load(exec.clone(), Path::new(&weights)).expect("load the checkpoint");
            model = Some((weights.clone(), m));
        }
        let m = &mut model.as_mut().unwrap().1;
        let mut fail = |what: String| {
            eprintln!("FAIL {name}: {what}");
            failures.push(format!("{name}: {what}"));
        };
        let n = meta["chunks"].as_array().unwrap().len();
        let files: Vec<SafetensorsFile> = (0..n)
            .map(|i| SafetensorsFile::open(&dir.join(format!("chunk{i}.safetensors"))).unwrap())
            .collect();
        let mut pcms = Vec::new();
        for f in &files {
            let mut p = plane(f, "pcm");
            assert!(dither::apply(&mut p, m.cfg.front.dither));
            pcms.push(p);
        }
        let plan = PassPlan {
            chunks: pcms.iter().map(Vec::as_slice).collect(),
            heads: true,
        };
        m.trace_after = vec![usize::MAX, 0];
        m.traced.clear();
        let t0 = std::time::Instant::now();
        let enc = m.encode_pass(&plan).expect("encode");
        let traced = std::mem::take(&mut m.traced);
        m.trace_after.clear();
        exec.synchronize().unwrap();
        let t_enc = t0.elapsed();
        let ts = m.cfg.heads.timestamp_layer + 1;
        let bd = m.cfg.heads.boundary_layer + 1;
        let last = m.cfg.encoder.layers;
        for (i, f) in files.iter().enumerate() {
            let c = &meta["chunks"][i];
            let oracle_rows = c["encoder_frames"].as_u64().unwrap() as usize;
            assert!(
                enc[i].rows == oracle_rows || enc[i].rows + 1 == oracle_rows,
                "rows"
            );
            let frames = enc[i].frames;
            let d = m.cfg.encoder.d;
            let (r0, nr) = (enc[i].row0, enc[i].rows);
            // the reference keeps the padded STFT frame's row when it adds one
            let rows_of = |v: Vec<f32>| v[..nr * d].to_vec();
            let mut checks: Vec<(&str, Vec<f32>, Vec<f32>)> = Vec::new();
            for (b, x) in &traced {
                let got = x[r0 * d..(r0 + nr) * d].to_vec();
                if *b == usize::MAX {
                    checks.push(("sub", got, rows_of(plane(f, "sub"))));
                } else if *b == 0 {
                    checks.push(("h1", got, rows_of(plane(f, "h1"))));
                }
            }
            let fe = plane(f, "feats");
            checks.push((
                "feats",
                m.pass_plane("feats", i).unwrap(),
                fe[..frames * 128].to_vec(),
            ));
            checks.push((
                "h_ts",
                m.pass_plane("h_ts", i).unwrap(),
                rows_of(plane(f, &format!("h{ts}"))),
            ));
            checks.push((
                "h_bd",
                m.pass_plane("h_bd", i).unwrap(),
                rows_of(plane(f, &format!("h{bd}"))),
            ));
            checks.push((
                "x",
                m.pass_plane("x", i).unwrap(),
                rows_of(plane(f, &format!("h{last}"))),
            ));
            checks.push((
                "enc",
                m.pass_plane("enc", i).unwrap(),
                rows_of(plane(f, "enc")),
            ));
            let dd = m.cfg.decoder.d;
            checks.push((
                "proj",
                m.pass_plane("proj", i).unwrap(),
                plane(f, "proj")[..nr * dd].to_vec(),
            ));
            for (what, got, want) in &checks {
                let (mx, rm, at) = rel(got, want);
                let w = if *what == "feats" {
                    128
                } else if *what == "proj" {
                    dd
                } else {
                    d
                };
                eprintln!(
                    "{name}/{i} {what:6} max/rms {mx:.3e} rms/rms {rm:.3e}  worst row {} col {} got {:.4} want {:.4}",
                    at / w,
                    at % w,
                    got[at],
                    want[at]
                );
                if rm > band(what) {
                    fail(format!(
                        "chunk {i} {what}: rms/rms {rm:.3e} over {:.0e}",
                        band(what)
                    ));
                }
            }
            // alignment heads (F32 class)
            let ctc = m.ctc_logits(i).unwrap();
            let v = m.cfg.heads.ctc_vocab;
            let (mx, rm, _) = rel(&ctc, &plane(f, "ctc_logits")[..nr * v]);
            eprintln!("{name}/{i} ctc    max/rms {mx:.3e} rms/rms {rm:.3e}");
            if rm > band("ctc") {
                fail(format!("chunk {i} ctc: rms/rms {rm:.3e}"));
            }
            let bnd = m.boundary_logits(i).unwrap();
            let bref = plane(f, "boundary_logits");
            let (mx, rm, _) = rel(&bnd, &bref[..frames * 2]);
            eprintln!("{name}/{i} bnd    max/rms {mx:.3e} rms/rms {rm:.3e}");
            if rm > band("bnd") {
                fail(format!("chunk {i} bnd: rms/rms {rm:.3e}"));
            }
        }
        // greedy, all chunks at once
        let prompts: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                meta["chunks"][i]["prompt"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect()
            })
            .collect();
        let t1 = std::time::Instant::now();
        let seqs = m.greedy(&prompts).expect("greedy");
        let t_dec = t1.elapsed();
        for (i, s) in seqs.iter().enumerate() {
            let want: Vec<u32> = meta["chunks"][i]["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            if *s == want {
                eprintln!("{name}/{i} tokens equal ({} tokens)", want.len());
                continue;
            }
            let k = s.iter().zip(&want).take_while(|(a, b)| a == b).count();
            // the oracle's own margin at the first difference
            let tf = plane(&files[i], "tf_logits");
            let v = m.cfg.decoder.vocab;
            let gap = if k >= 1 && k < want.len() {
                let row = &tf[(k - 1) * v..k * v];
                let mut top = [f32::NEG_INFINITY; 2];
                for &x in row {
                    if x > top[0] {
                        top[1] = top[0];
                        top[0] = x;
                    } else if x > top[1] {
                        top[1] = x;
                    }
                }
                top[0] - top[1]
            } else {
                f32::INFINITY
            };
            let msg = format!(
                "chunk {i}: tokens differ at {k} of {} (got {:?}, oracle {:?}; oracle top-2 gap {gap:.3})",
                want.len(),
                s.get(k),
                want.get(k)
            );
            if gap < TIE {
                eprintln!("{name}/{i} near tie: {msg}");
            } else {
                fail(msg);
            }
        }
        eprintln!("{name}: encode {t_enc:?}, greedy {t_dec:?}");
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The repo's own `tests/samples.json`: 28 FLEURS clips in both transcript
/// modes with transformers' transcripts (f32 reproduces all 56) and word
/// times from the boundary head and from the CTC head alone. The lane's
/// transcripts must be those (a near-tie flip is reported, not failed), and
/// on an equal transcript its word times are compared word by word.
#[test]
fn cohere_asr_matches_samples_json() {
    if let Some(r) = samples_json(EncoderClass::F16) {
        assert!(r.fails.is_empty(), "{}", r.fails.join("\n"));
        assert!(
            r.differ <= 2,
            "{} transcripts differ from transformers f32",
            r.differ
        );
    }
}

/// The FP8 encoder class (Cohere's fp8_scales recipe) on the same 56
/// transcripts: not exact by construction, so it is held to the reference
/// by word error rate over all of them (words that differ / reference words).
#[test]
fn cohere_asr_fp8_class_tracks_samples_json() {
    if let Some(r) = samples_json(EncoderClass::Fp8) {
        let wer = r.word_edits as f64 / r.ref_words as f64;
        eprintln!(
            "fp8 class: {} of {} transcripts equal, {} word edits over {} words ({:.2}%)",
            r.same,
            r.same + r.differ,
            r.word_edits,
            r.ref_words,
            100.0 * wer
        );
        assert!(
            wer <= 0.01,
            "the FP8 class moves {:.2}% of the words",
            100.0 * wer
        );
    }
}

struct SamplesRun {
    same: usize,
    differ: usize,
    fails: Vec<String>,
    word_edits: usize,
    ref_words: usize,
}

/// Word-level edit distance (Levenshtein over whitespace words).
fn word_edits(a: &str, b: &str) -> usize {
    let (a, b): (Vec<&str>, Vec<&str>) = (
        a.split_whitespace().collect(),
        b.split_whitespace().collect(),
    );
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

// a test body shared by two #[test]s (the lint allows unwrap only in those)
#[allow(clippy::unwrap_used)]
fn samples_json(class: EncoderClass) -> Option<SamplesRun> {
    if !common::heavy() {
        return None;
    }
    let dir = PathBuf::from(std::env::var("COHERE_ASR_DIR").unwrap_or_else(|_| {
        format!(
            "{}/paddock/models/cohere-transcribe-2.0",
            std::env::var("HOME").unwrap_or_default()
        )
    }));
    let Ok(raw) = std::fs::read(dir.join("tests/samples.json")) else {
        common::missing(&format!("no tests/samples.json in {}", dir.display()));
        return None;
    };
    let exec = common::gpu_arc()?;
    if !exec.has_cohere_asr() || (class == EncoderClass::Fp8 && !exec.has_cohere_fp8()) {
        common::missing("this pack predates the Cohere Transcribe 2 lane or its FP8 class");
        return None;
    }
    let samples: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let mut m = GpuCohereAsr::load_class(exec.clone(), &dir, class).expect("load");
    let (mut word_edits_n, mut ref_words) = (0usize, 0usize);
    let tok = paddock_tokenizer::cohere_asr::CohereAsrText::from_dir(&dir).expect("tokenizers");
    let (mut same, mut differ) = (0usize, 0usize);
    let mut words_cmp = [[0usize; 3]; 2]; // [boundary, ctc] x [equal, within 10 ms, other]
    let mut fails = Vec::new();
    for s in samples["samples"].as_array().unwrap() {
        let id = s["sample_id"].as_str().unwrap();
        let lang = s["language"].as_str().unwrap();
        let bytes = std::fs::read(dir.join("tests").join(s["audio"].as_str().unwrap())).unwrap();
        let wav = paddock_engine::audio::decode::decode_audio(&bytes).expect("decode");
        assert_eq!(wav.sample_rate, 16000);
        for mode in ["verbatim", "clean"] {
            let want = &s["outputs"][mode];
            let mut pcm = wav.samples.clone();
            let ranges = m.cfg.chunks(&pcm);
            assert_eq!(ranges.len(), 1, "{id}: one chunk");
            dither::apply(&mut pcm, m.cfg.front.dither);
            let prompt: Vec<u32> = m
                .cfg
                .prompt_tokens(Some(lang), mode)
                .unwrap()
                .iter()
                .map(|t| tok.id(t).unwrap())
                .collect();
            let want_ids: Vec<u32> = want["decoder_prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(prompt, want_ids, "{id}: prompt");
            let enc = m
                .encode_pass(&PassPlan {
                    chunks: vec![&pcm],
                    heads: true,
                })
                .expect("encode");
            let seq = m
                .greedy(std::slice::from_ref(&prompt))
                .expect("greedy")
                .remove(0);
            let text = tok.decode(&seq).unwrap();
            let want_text = want["transcript"].as_str().unwrap();
            word_edits_n += word_edits(&text, want_text);
            ref_words += want_text.split_whitespace().count();
            if text != want_text {
                differ += 1;
                eprintln!("DIFF {id} {mode}\n  got  {text}\n  want {want_text}");
                continue;
            }
            same += 1;
            for (k, boundary, key) in [(0, true, "words"), (1, false, "ctc_words")] {
                let bnd = if boundary {
                    Some(m.boundary_logits(0).unwrap())
                } else {
                    None
                };
                let cfg = m.cfg.clone();
                let mut ctc = |cls: &[u32]| m.ctc_logprobs(0, cls).map_err(|e| e.to_string());
                let got = paddock_engine::cohere_asr::time_chunk(
                    &cfg,
                    &tok,
                    &mut ctc,
                    bnd.as_deref(),
                    enc[0].frames,
                    enc[0].rows,
                    &text,
                    Some(lang),
                )
                .expect("time words");
                let ww = want[key].as_array().unwrap();
                if got.words.len() != ww.len() {
                    fails.push(format!(
                        "{id} {mode} {key}: {} words, want {}",
                        got.words.len(),
                        ww.len()
                    ));
                    continue;
                }
                for (g, w) in got.words.iter().zip(ww) {
                    let ws = (w[1].as_f64().unwrap() * 100.0).round() as i64;
                    let we = (w[2].as_f64().unwrap() * 100.0).round() as i64;
                    assert_eq!(
                        g.text,
                        w[0].as_str().unwrap(),
                        "{id} {mode} {key}: word text"
                    );
                    let d = (g.start as i64 - ws).abs().max((g.end as i64 - we).abs());
                    words_cmp[k][if d == 0 {
                        0
                    } else if d <= 1 {
                        1
                    } else {
                        2
                    }] += 1;
                    if d > 1 && boundary {
                        eprintln!(
                            "  {id} {mode} {key} `{}`: got {}..{} want {ws}..{we}",
                            g.text, g.start, g.end
                        );
                    }
                }
            }
        }
    }
    eprintln!("transcripts: {same} equal, {differ} differ");
    eprintln!(
        "boundary words: {} equal, {} within 10 ms, {} further; ctc words: {} equal, {} within 10 ms, {} further",
        words_cmp[0][0],
        words_cmp[0][1],
        words_cmp[0][2],
        words_cmp[1][0],
        words_cmp[1][1],
        words_cmp[1][2]
    );
    Some(SamplesRun {
        same,
        differ,
        fails,
        word_edits: word_edits_n,
        ref_words,
    })
}

/// The serving worker under load: every samples.json request in both modes
/// at once through 16 slots (prompts riding the same steps as other slots'
/// tokens, chunks admitted as slots free), plus the 46 s two-chunk fixture -
/// each answer equal to the reference, words included.
#[test]
fn cohere_recognizer_batches_like_singles() {
    if !common::heavy() {
        return;
    }
    let dir = PathBuf::from(std::env::var("COHERE_ASR_DIR").unwrap_or_else(|_| {
        format!(
            "{}/paddock/models/cohere-transcribe-2.0",
            std::env::var("HOME").unwrap_or_default()
        )
    }));
    let Ok(raw) = std::fs::read(dir.join("tests/samples.json")) else {
        common::missing(&format!("no tests/samples.json in {}", dir.display()));
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if !exec.has_cohere_asr() {
        common::missing("this pack predates the Cohere Transcribe 2 lane (slots 1156-1168)");
        return;
    }
    drop(exec);
    use paddock_engine::cohere_asr::{Recognizer, Request, WordTimes};
    let pack = std::env::var_os("PADDOCK_PACK").map(PathBuf::from);
    let d2 = dir.clone();
    let rec = Recognizer::spawn(
        move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(0, pack.as_deref())
                .map_err(|e| e.to_string())?;
            GpuCohereAsr::load(std::sync::Arc::new(exec), &d2).map_err(|e| e.to_string())
        },
        dir.clone(),
        16,
    )
    .expect("spawn the recognizer");
    let samples: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut asks = Vec::new();
    for s in samples["samples"].as_array().unwrap() {
        let bytes = std::fs::read(dir.join("tests").join(s["audio"].as_str().unwrap())).unwrap();
        let wav = paddock_engine::audio::decode::decode_audio(&bytes).unwrap();
        for mode in ["verbatim", "clean"] {
            asks.push((s.clone(), mode, wav.samples.clone()));
        }
    }
    let t0 = std::time::Instant::now();
    let rec = std::sync::Arc::new(rec);
    let outs = rt.block_on(async {
        let handles: Vec<_> = asks
            .iter()
            .map(|(s, mode, pcm)| {
                let rec = rec.clone();
                let req = Request {
                    pcm: pcm.clone(),
                    language: Some(s["language"].as_str().unwrap().to_owned()),
                    mode: (*mode).to_owned(),
                    words: WordTimes::Boundary,
                    align: None,
                    progress: None,
                };
                tokio::spawn(async move { rec.transcribe(req).await })
            })
            .collect();
        let mut outs = Vec::with_capacity(handles.len());
        for h in handles {
            outs.push(h.await.unwrap());
        }
        outs
    });
    eprintln!("56 requests through 16 slots: {:?}", t0.elapsed());
    let mut fails = Vec::new();
    for ((s, mode, _), out) in asks.iter().zip(outs) {
        let id = s["sample_id"].as_str().unwrap();
        let want = &s["outputs"][*mode];
        let t = match out {
            Ok(t) => t,
            Err(e) => {
                fails.push(format!("{id} {mode}: {e}"));
                continue;
            }
        };
        if t.text != want["transcript"].as_str().unwrap() {
            fails.push(format!(
                "{id} {mode}: text\n  got  {}\n  want {}",
                t.text, want["transcript"]
            ));
            continue;
        }
        let ww = want["words"].as_array().unwrap();
        let same = t.words.len() == ww.len()
            && t.words.iter().zip(ww).all(|(g, w)| {
                g.text == w[0].as_str().unwrap()
                    && (g.start - w[1].as_f64().unwrap()).abs() < 1e-9
                    && (g.end - w[2].as_f64().unwrap()).abs() < 1e-9
            });
        if !same {
            fails.push(format!("{id} {mode}: word times differ"));
        }
    }
    // long form: the 46 s fixture, two chunks
    let ls = root().join("ls46");
    if ls.join("meta.json").exists() {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(ls.join("meta.json")).unwrap()).unwrap();
        let mut pcm = Vec::new();
        for i in 0..meta["chunks"].as_array().unwrap().len() {
            let f = SafetensorsFile::open(&ls.join(format!("chunk{i}.safetensors"))).unwrap();
            pcm.extend(plane(&f, "pcm"));
        }
        let t = rt
            .block_on(rec.transcribe(Request {
                pcm,
                language: Some("en".into()),
                mode: "verbatim".into(),
                words: WordTimes::Boundary,
                align: None,
                progress: None,
            }))
            .expect("long form");
        assert_eq!(t.chunks.len(), 2);
        if t.text != meta["text"].as_str().unwrap() {
            fails.push(format!(
                "ls46: text\n  got  {}\n  want {}",
                t.text, meta["text"]
            ));
        }
        let ww = meta["words"].as_array().unwrap();
        let close = t.words.len() == ww.len()
            && t.words.iter().zip(ww).all(|(g, w)| {
                g.text == w[0].as_str().unwrap()
                    && (g.start - w[1].as_f64().unwrap()).abs() < 0.0101
                    && (g.end - w[2].as_f64().unwrap()).abs() < 0.0101
            });
        eprintln!("ls46: {} words, times within 10 ms: {close}", t.words.len());
        if !close {
            fails.push("ls46: word times".into());
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Forced alignment through the serving worker against the processor's own
/// text-per-audio path (`align.json` per fixture, from the oracle's head
/// logits): one text over every chunk of the audio, boundary-head and
/// CTC-only times. The lane's logits are its own, so a word may sit a frame
/// off on a near tie; the count of words further off than 10 ms must be zero.
#[test]
fn cohere_forced_alignment_matches_the_processor() {
    if !common::heavy() {
        return;
    }
    let dir = PathBuf::from(std::env::var("COHERE_ASR_DIR").unwrap_or_else(|_| {
        format!(
            "{}/paddock/models/cohere-transcribe-2.0",
            std::env::var("HOME").unwrap_or_default()
        )
    }));
    let fixtures: Vec<PathBuf> = ["ls46", "de_mix0", "en1"]
        .iter()
        .map(|n| root().join(n))
        .filter(|d| d.join("align.json").exists())
        .collect();
    if fixtures.is_empty() {
        common::missing("no align.json fixtures");
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if !exec.has_cohere_asr() {
        common::missing("this pack predates the Cohere Transcribe 2 lane (slots 1156-1168)");
        return;
    }
    drop(exec);
    use paddock_engine::cohere_asr::{Recognizer, Request, WordTimes};
    let pack = std::env::var_os("PADDOCK_PACK").map(PathBuf::from);
    let d2 = dir.clone();
    let rec = Recognizer::spawn(
        move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(0, pack.as_deref())
                .map_err(|e| e.to_string())?;
            GpuCohereAsr::load(std::sync::Arc::new(exec), &d2).map_err(|e| e.to_string())
        },
        dir.clone(),
        4,
    )
    .expect("spawn the recognizer");
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut far = 0usize;
    for d in &fixtures {
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(d.join("meta.json")).unwrap()).unwrap();
        let want: serde_json::Value =
            serde_json::from_slice(&std::fs::read(d.join("align.json")).unwrap()).unwrap();
        let mut pcm = Vec::new();
        for i in 0..meta["chunks"].as_array().unwrap().len() {
            let f = SafetensorsFile::open(&d.join(format!("chunk{i}.safetensors"))).unwrap();
            pcm.extend(plane(&f, "pcm"));
        }
        for (key, words) in [
            ("words", WordTimes::Boundary),
            ("ctc_words", WordTimes::Ctc),
        ] {
            let t = rt
                .block_on(rec.transcribe(Request {
                    pcm: pcm.clone(),
                    language: meta["language"].as_str().map(str::to_owned),
                    mode: "verbatim".into(),
                    words,
                    align: Some(want["text"].as_str().unwrap().to_owned()),
                    progress: None,
                }))
                .expect("align");
            let ww = want[key].as_array().unwrap();
            assert_eq!(t.words.len(), ww.len(), "{} {key}: word count", d.display());
            let (mut eq, mut near) = (0, 0);
            for (g, w) in t.words.iter().zip(ww) {
                assert_eq!(g.text, w[0].as_str().unwrap());
                let dd = (g.start - w[1].as_f64().unwrap())
                    .abs()
                    .max((g.end - w[2].as_f64().unwrap()).abs());
                if dd < 1e-9 {
                    eq += 1;
                } else if dd < 0.0101 {
                    near += 1;
                } else {
                    far += 1;
                    eprintln!(
                        "  {} {key} `{}`: {}..{} want {}..{}",
                        d.display(),
                        g.text,
                        g.start,
                        g.end,
                        w[1],
                        w[2]
                    );
                }
            }
            eprintln!(
                "{} {key}: {eq} equal, {near} within 10 ms of {}",
                d.file_name().unwrap().to_string_lossy(),
                ww.len()
            );
        }
    }
    assert_eq!(
        far, 0,
        "words further than 10 ms from the processor's alignment"
    );
}

/// The FP8 class is batch-invariant: its activation scales are static (no
/// per-batch amax), so every samples.json request answers the same - text
/// and word times - alone and with all 56 in flight through 16 slots.
#[test]
fn cohere_fp8_class_batches_like_singles() {
    if !common::heavy() {
        return;
    }
    let dir = PathBuf::from(std::env::var("COHERE_ASR_DIR").unwrap_or_else(|_| {
        format!(
            "{}/paddock/models/cohere-transcribe-2.0",
            std::env::var("HOME").unwrap_or_default()
        )
    }));
    let Ok(raw) = std::fs::read(dir.join("tests/samples.json")) else {
        common::missing(&format!("no tests/samples.json in {}", dir.display()));
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if !exec.has_cohere_fp8() {
        common::missing("this pack predates the FP8 encoder class (slots 1169-1170)");
        return;
    }
    drop(exec);
    use paddock_engine::cohere_asr::{Recognizer, Request, WordTimes};
    let pack = std::env::var_os("PADDOCK_PACK").map(PathBuf::from);
    let d2 = dir.clone();
    let rec = Recognizer::spawn(
        move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(0, pack.as_deref())
                .map_err(|e| e.to_string())?;
            GpuCohereAsr::load_class(std::sync::Arc::new(exec), &d2, EncoderClass::Fp8)
                .map_err(|e| e.to_string())
        },
        dir.clone(),
        32,
    )
    .expect("spawn the recognizer");
    let rec = std::sync::Arc::new(rec);
    let samples: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let mut reqs = Vec::new();
    for s in samples["samples"].as_array().unwrap() {
        let bytes = std::fs::read(dir.join("tests").join(s["audio"].as_str().unwrap())).unwrap();
        let wav = paddock_engine::audio::decode::decode_audio(&bytes).unwrap();
        for mode in ["verbatim", "clean"] {
            reqs.push((
                wav.samples.clone(),
                s["language"].as_str().unwrap().to_owned(),
                mode,
            ));
        }
        // and its first 3.5 s: a chunk of 43 rows, where a pass that held it
        // alone used to leave the GPU empty enough for the f32 landing to
        // K-split it (every full clip here is 10 s or longer)
        reqs.push((
            wav.samples[..wav.samples.len().min(56_000)].to_vec(),
            s["language"].as_str().unwrap().to_owned(),
            "verbatim",
        ));
    }
    let ask = |(pcm, lang, mode): &(Vec<f32>, String, &str)| Request {
        pcm: pcm.clone(),
        language: Some(lang.clone()),
        mode: (*mode).to_owned(),
        words: WordTimes::Boundary,
        align: None,
        progress: None,
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    // every token's log-probability to the bit, not only the argmax: a
    // decoder sum that moved with the step width shows here first
    let key = |t: paddock_engine::cohere_asr::Transcript| {
        let w: Vec<(String, u64, u64)> = t
            .words
            .iter()
            .map(|w| (w.text.clone(), w.start.to_bits(), w.end.to_bits()))
            .collect();
        let lp: Vec<u32> = t
            .chunks
            .iter()
            .flat_map(|c| c.logprobs.iter().map(|v| v.to_bits()))
            .collect();
        (t.text, w, lp)
    };
    let alone: Vec<_> = reqs
        .iter()
        .map(|r| key(rt.block_on(rec.transcribe(ask(r))).expect("alone")))
        .collect();
    let together = rt.block_on(async {
        let hs: Vec<_> = reqs
            .iter()
            .map(|r| {
                let (rec, r) = (rec.clone(), ask(r));
                tokio::spawn(async move { rec.transcribe(r).await })
            })
            .collect();
        let mut out = Vec::with_capacity(hs.len());
        for h in hs {
            out.push(key(h.await.unwrap().expect("together")));
        }
        out
    });
    let differ = alone.iter().zip(&together).filter(|(a, b)| a != b).count();
    eprintln!(
        "fp8 class: {differ} of {} answers differ batched",
        alone.len()
    );
    assert_eq!(differ, 0);
}
