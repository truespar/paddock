//! Cohere Transcribe 2 (the 2B and Nano) behind `POST
//! /v1/audio/transcriptions`.
//!
//! An offline recognizer: the processor cuts a clip longer than 30 s into
//! chunks of at most 35 s at quiet points, and each chunk is one encoder pass
//! and one greedy decode; the chunks of a long file decode side by side.
//!
//! Wire choices, each one stated where a caller would trip over it:
//!   - `language` is one of the checkpoint's 14 codes; absent = the model's
//!     own detection, which writes the transcript in the language it heard
//!     but does not name it (the response's `language` is then "unknown").
//!   - `transcript_mode` (`verbatim`, the default, keeps fillers and
//!     repetitions; `clean` drops them) - the name vLLM's integration uses.
//!   - `prompt` and `languages` are refused: the model takes no text context
//!     and has no posterior to bias; `temperature` above 0 is refused - the
//!     decoder is greedy, as the model card evaluates it.
//!   - word times come from the model's own heads: the word boundary head's
//!     10 ms placement by default, `paddock_word_timing=ctc` for the CTC
//!     head's 80 ms spans alone (what vLLM's integration serves). Words with
//!     no letters or digits (punctuation alone) carry no time and are left
//!     out, as the processor leaves them out.
//!   - segments are the chunks (one segment for a clip of 35 s or less);
//!     subtitles (`srt` / `vtt`) are cues of timed words, cut at sentence ends
//!     or after 7 s.
//!   - `include[]=logprobs` returns each generated token's log-probability.

use std::path::Path;
use std::sync::Arc;

use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use paddock_api::ErrorBody;
use paddock_engine::audio::{decode::decode_audio, resample::resample};
use paddock_engine::cohere_asr::{Error, Progress, Recognizer, Request, Transcript, WordTimes};
use paddock_engine::gpu_model::cohere_asr::{EncoderClass, GpuCohereAsr};
use serde_json::{Value, json};

use crate::routes::AppState;

/// Chunks one worker decodes at once. A slot holds a chunk's cross K / V,
/// its self-attention cache and its kept CTC input: ~25 MB on the 2B.
const DEFAULT_SLOTS: usize = 64;
/// The longest file accepted: four hours.
const MAX_SECONDS: usize = 4 * 3600;
/// A subtitle cue's longest span, seconds, and its longest text: two lines
/// of 42 characters, the common broadcast limit.
const CUE_SECONDS: f64 = 7.0;
const CUE_CHARS: usize = 84;

pub struct CohereAsrModel {
    pub id: String,
    pub recognizer: Recognizer,
}

/// A checkpoint directory whose `config.json` names the `cohere_asr_v2`
/// model type.
pub fn is_model(path: &Path) -> bool {
    path.is_dir()
        && std::fs::read(path.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|v| v["model_type"] == "cohere_asr_v2")
}

pub fn load(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    budget: Option<u64>,
    slots: Option<usize>,
) -> Result<CohereAsrModel, String> {
    if device != "cuda" {
        return Err(format!(
            "Cohere Transcribe 2 needs the native cuda backend (got {device:?})"
        ));
    }
    let (dir, pack) = (path.to_owned(), pack.map(Path::to_path_buf));
    let d2 = dir.clone();
    let recognizer = Recognizer::spawn(
        move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
                .map_err(|e| e.to_string())?;
            crate::serving::note_device_cc(&exec);
            if let Some(b) = budget {
                exec.set_vram_budget(b);
            }
            // the elected encoder class; `PADDOCK_CA_ENCODER=f16|fp8` pins
            // one in development builds
            let class = match std::env::var("PADDOCK_CA_ENCODER").as_deref() {
                Ok("fp8") => EncoderClass::Fp8,
                Ok("f16") => EncoderClass::F16,
                _ => EncoderClass::elect(&exec, &d2),
            };
            let m =
                GpuCohereAsr::load_class(Arc::new(exec), &d2, class).map_err(|e| e.to_string())?;
            tracing::info!(
                weight_bytes = m.weights_bytes(),
                encoder = ?class,
                "Cohere Transcribe 2 loaded on cuda"
            );
            Ok(m)
        },
        dir,
        slots.unwrap_or(DEFAULT_SLOTS),
    )?;
    Ok(CohereAsrModel { id, recognizer })
}

impl CohereAsrModel {
    pub fn capabilities(&self) -> Value {
        let f = self.recognizer.facts();
        json!({
            "transcription": true,
            "translation": false,
            "stream": true,
            "streaming": "offline",
            "timestamp_granularities": ["segment", "word"],
            "word_timing": {"default": "boundary", "values": ["boundary", "ctc"], "frame_seconds": 0.01},
            "language_detection": {"auto": true, "names_language": false, "hints": false, "languages": f.languages},
            "transcript_modes": f.modes,
            "default_transcript_mode": f.default_mode,
            "sample_rate": f.sample_rate,
            "max_duration_seconds": MAX_SECONDS,
            "chunk_seconds": 35,
        })
    }
}

pub(crate) fn err(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    let mut r = (status, Json(ErrorBody::new(kind, msg))).into_response();
    if status == StatusCode::TOO_MANY_REQUESTS || status == StatusCode::SERVICE_UNAVAILABLE {
        r.headers_mut()
            .insert("retry-after", axum::http::HeaderValue::from_static("1"));
    }
    r
}

fn bad(msg: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

pub(crate) fn service_error(e: Error) -> Response {
    match e {
        Error::Invalid(m) => bad(m),
        Error::Busy => err(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            Error::Busy.to_string(),
        ),
        Error::Unavailable => err(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Error::Unavailable.to_string(),
        ),
        Error::Backend(m) => err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", m),
    }
}

/// Timed words as subtitle cues: a cue closes at a word ending a sentence
/// (`.`, `?`, `!` and their CJK forms), once it spans `CUE_SECONDS`, or
/// before a word would take it past `CUE_CHARS`.
fn word_cues(t: &Transcript) -> Vec<(f64, f64, String)> {
    let mut cues = Vec::new();
    let mut cur: Option<(f64, f64, String)> = None;
    let sep = if paddock_models::cohere_asr::mostly_cjk(&t.text) {
        ""
    } else {
        " "
    };
    for w in &t.words {
        if let Some(c) =
            cur.take_if(|c| c.2.chars().count() + sep.len() + w.text.chars().count() > CUE_CHARS)
        {
            cues.push(c);
        }
        let c = cur.get_or_insert((w.start, w.end, String::new()));
        if !c.2.is_empty() {
            c.2.push_str(sep);
        }
        c.2.push_str(&w.text);
        c.1 = w.end;
        let ends = w.text.ends_with(['.', '?', '!', '。', '？', '！']);
        if let Some(c) = cur.take_if(|c| ends || c.1 - c.0 >= CUE_SECONDS) {
            cues.push(c);
        }
    }
    cues.extend(cur);
    if cues.is_empty() && !t.text.is_empty() {
        cues.push((0.0, t.duration, t.text.clone()));
    }
    cues
}

fn segments(t: &Transcript, sample_rate: usize) -> Vec<Value> {
    t.chunks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let n = c.logprobs.len().max(1) as f32;
            json!({
                "id": i,
                "seek": c.start / 160,
                "start": c.start as f64 / sample_rate as f64,
                "end": (c.start + c.samples) as f64 / sample_rate as f64,
                "text": c.text,
                "tokens": c.tokens,
                "temperature": 0.0,
                "avg_logprob": c.logprobs.iter().sum::<f32>() / n,
                "compression_ratio": 0.0,
                "no_speech_prob": 0.0,
            })
        })
        .collect()
}

fn words_json(t: &Transcript) -> Vec<Value> {
    t.words
        .iter()
        .map(|w| json!({"word": w.text, "start": w.start, "end": w.end.min(t.duration)}))
        .collect()
}

fn usage(t: &Transcript) -> Value {
    let (i, o) = (t.encoder_rows(), t.generated());
    json!({
        "type": "tokens",
        "input_tokens": i,
        "output_tokens": o,
        "total_tokens": i + o,
        "input_token_details": {"audio_tokens": i, "text_tokens": 0},
    })
}

fn logprobs(model: &CohereAsrModel, t: &Transcript) -> Vec<Value> {
    let tok = model.recognizer.text();
    t.chunks
        .iter()
        .flat_map(|c| c.tokens.iter().zip(&c.logprobs))
        .filter(|(id, _)| !tok.is_special(**id))
        .map(|(id, lp)| {
            let b = tok.piece_bytes(*id);
            json!({"token": String::from_utf8_lossy(&b), "logprob": lp, "bytes": b})
        })
        .collect()
}

fn verbose(
    model: &CohereAsrModel,
    t: &Transcript,
    language: Option<&str>,
    segs: bool,
    words: bool,
) -> Value {
    let mut body = json!({
        "task": "transcribe",
        "language": language.unwrap_or("unknown"),
        "duration": t.duration,
        "text": t.text,
    });
    if segs {
        body["segments"] = Value::Array(segments(t, model.recognizer.facts().sample_rate));
    }
    if words {
        body["words"] = Value::Array(words_json(t));
        if !t.unaligned.is_empty() {
            body["paddock_unaligned_words"] = json!(t.unaligned);
        }
        if let Some(e) = &t.alignment_error {
            body["paddock_alignment_error"] = json!(e);
        }
    }
    body
}

/// `/v1/audio/transcriptions` on this lane.
pub async fn handle(State(state): State<Arc<AppState>>, mut mp: Multipart) -> Response {
    let Some(model) = state.cohere_asr.as_ref() else {
        return bad("this runner does not serve the Cohere Transcribe 2 lane");
    };
    let mut file: Option<Vec<u8>> = None;
    let mut response_format = "json".to_owned();
    let mut language: Option<String> = None;
    let mut mode: Option<String> = None;
    let mut grans = (false, false); // (segment, word)
    let mut stream = false;
    let mut timing: Option<String> = None;
    let mut want_logprobs = false;
    let mut refusals: Vec<String> = Vec::new();
    let mut unknown: Vec<String> = Vec::new();
    loop {
        let field = match mp.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return bad(e.to_string()),
        };
        let name = field.name().unwrap_or_default().to_owned();
        match name.trim_end_matches("[]") {
            "file" => match field.bytes().await {
                Ok(b) => file = Some(b.to_vec()),
                Err(e) => return bad(e.to_string()),
            },
            "model" => {
                let _ = field.bytes().await;
            }
            "response_format" => response_format = field.text().await.unwrap_or_default(),
            "language" => {
                language = field
                    .text()
                    .await
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            }
            "transcript_mode" => {
                mode = field
                    .text()
                    .await
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            }
            "stream" => {
                let v = field.text().await.unwrap_or_default();
                stream = matches!(v.trim(), "true" | "True" | "1");
            }
            "timestamp_granularities" => match field.text().await.unwrap_or_default().trim() {
                "segment" => grans.0 = true,
                "word" => grans.1 = true,
                "" => {}
                other => refusals.push(format!(
                    "unknown timestamp_granularities value '{other}' (segment | word)"
                )),
            },
            "paddock_word_timing" => timing = field.text().await.ok().map(|s| s.trim().to_owned()),
            "include" => {
                let v = field.text().await.unwrap_or_default();
                match v.trim().trim_matches(['[', ']', '"']) {
                    "" | "null" => {}
                    "logprobs" => want_logprobs = true,
                    other => refusals.push(format!(
                        "`include` value {other:?} is not served on this model (logprobs)"
                    )),
                }
            }
            "temperature" => {
                let t: f32 = field
                    .text()
                    .await
                    .ok()
                    .and_then(|t| t.trim().parse().ok())
                    .unwrap_or(0.0);
                if t != 0.0 {
                    refusals.push(
                        "`temperature` above 0: this model decodes greedily, as its card evaluates it"
                            .into(),
                    );
                }
            }
            "prompt" => {
                if !field.text().await.unwrap_or_default().trim().is_empty() {
                    refusals.push(
                        "`prompt`: this model takes no text context or custom vocabulary - its only \
                         conditioning is `language` and `transcript_mode`"
                            .into(),
                    );
                }
            }
            "languages" => {
                if !field.text().await.unwrap_or_default().trim().is_empty() {
                    refusals.push(
                        "`languages` biases a detector's posterior, and this model has none to bias - \
                         send `language`, or leave it out for the model's own detection"
                            .into(),
                    );
                }
            }
            "chunking_strategy" => {
                let v = field.text().await.unwrap_or_default();
                if !matches!(v.trim().trim_matches('"'), "" | "auto" | "null") {
                    refusals.push(
                        "`chunking_strategy`: the model cuts long audio at quiet points itself (\"auto\" \
                         is accepted)"
                            .into(),
                    );
                }
            }
            other => {
                unknown.push(other.to_owned());
                let _ = field.bytes().await;
            }
        }
    }
    if !unknown.is_empty() {
        return bad(format!(
            "Unrecognized request argument supplied: {}",
            unknown.join(", ")
        ));
    }
    if !refusals.is_empty() {
        return bad(refusals.join("; "));
    }
    let Some(file) = file else {
        return bad("missing `file` field");
    };
    if !matches!(
        response_format.as_str(),
        "json" | "text" | "verbose_json" | "srt" | "vtt"
    ) {
        return bad(format!(
            "unsupported response_format '{response_format}' (json | text | verbose_json | srt | vtt)"
        ));
    }
    let subtitles = matches!(response_format.as_str(), "srt" | "vtt");
    if stream && subtitles {
        return bad(format!(
            "`stream` cannot produce {response_format}; stream with verbose_json and render cues from `words`"
        ));
    }
    if (grans.0 || grans.1) && response_format != "verbose_json" {
        return bad("timestamp_granularities requires response_format=verbose_json");
    }
    let facts = model.recognizer.facts();
    if let Some(l) = language.as_deref()
        && !facts.languages.iter().any(|x| x == l)
    {
        return bad(format!(
            "language '{l}' is not one this model transcribes ({}); leave it out for the model's own \
             detection",
            facts.languages.join(", ")
        ));
    }
    let mode = mode.unwrap_or_else(|| facts.default_mode.clone());
    if !facts.modes.contains(&mode) {
        return bad(format!(
            "transcript_mode '{mode}' is not one of {}",
            facts.modes.join(", ")
        ));
    }
    let words_on = grans.1 || subtitles;
    let words = match (words_on, timing.as_deref()) {
        (false, None) => WordTimes::Off,
        (false, Some(_)) => {
            return bad(
                "`paddock_word_timing` applies to word timestamps (timestamp_granularities[]=word)",
            );
        }
        (true, None | Some("boundary")) => WordTimes::Boundary,
        (true, Some("ctc")) => WordTimes::Ctc,
        (true, Some(v)) => return bad(format!("paddock_word_timing '{v}' (boundary | ctc)")),
    };
    let sr = facts.sample_rate;
    let decoded = tokio::task::spawn_blocking(move || -> Result<Vec<f32>, String> {
        let wav = decode_audio(&file)?;
        if wav.samples.is_empty() {
            return Err("audio file holds no samples".into());
        }
        let pcm = resample(&wav.samples, wav.sample_rate, sr as u32)?;
        if pcm.len() > MAX_SECONDS * sr {
            return Err(format!("audio longer than {} hours", MAX_SECONDS / 3600));
        }
        Ok(pcm)
    })
    .await;
    let pcm = match decoded {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return bad(e),
        Err(e) => {
            return err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                e.to_string(),
            );
        }
    };
    let verbose_on = response_format == "verbose_json";
    if stream {
        return stream_file(
            state.clone(),
            pcm,
            language,
            mode,
            words,
            verbose_on,
            grans,
            want_logprobs,
        )
        .into_response();
    }
    let req = Request {
        pcm,
        language: language.clone(),
        mode,
        words,
        align: None,
        progress: None,
    };
    let t = match model.recognizer.transcribe(req).await {
        Ok(t) => t,
        Err(e) => return service_error(e),
    };
    match response_format.as_str() {
        "text" => t.text.into_response(),
        "srt" | "vtt" => {
            let cues = word_cues(&t);
            let cues: Vec<crate::subtitles::Cue<'_>> = cues
                .iter()
                .map(|(s, e, x)| crate::subtitles::Cue {
                    start: *s,
                    end: e.min(t.duration),
                    text: x,
                })
                .collect();
            if response_format == "srt" {
                crate::subtitles::srt(&cues).into_response()
            } else {
                crate::subtitles::vtt(&cues).into_response()
            }
        }
        "verbose_json" => {
            let mut b = verbose(model, &t, language.as_deref(), grans.0 || !grans.1, grans.1);
            b["usage"] = json!({"type": "duration", "seconds": t.duration.ceil()});
            if want_logprobs {
                b["logprobs"] = Value::Array(logprobs(model, &t));
            }
            Json(b).into_response()
        }
        _ => {
            let mut b = json!({"text": t.text, "usage": usage(&t)});
            if want_logprobs {
                b["logprobs"] = Value::Array(logprobs(model, &t));
            }
            Json(b).into_response()
        }
    }
}

/// `stream=true`: the transcript's text as it decodes, in clip order - a
/// chunk's tokens are shown as they arrive once every chunk before it is
/// done (chunks decode side by side; later ones are held until then).
#[allow(clippy::too_many_arguments)]
fn stream_file(
    state: Arc<AppState>,
    pcm: Vec<f32>,
    language: Option<String>,
    mode: String,
    words: WordTimes,
    verbose_on: bool,
    grans: (bool, bool),
    want_logprobs: bool,
) -> axum::response::sse::Sse<
    impl futures::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>>,
> {
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    tokio::spawn(async move {
        let Some(model) = state.cohere_asr.as_ref() else {
            return;
        };
        let (ptx, mut prx) = tokio::sync::mpsc::unbounded_channel::<Progress>();
        let req = Request {
            pcm,
            language: language.clone(),
            mode,
            words,
            align: None,
            progress: Some(ptx),
        };
        let work = model.recognizer.transcribe(req);
        tokio::pin!(work);
        let tok = model.recognizer.text().clone();
        let mut chunks: Vec<Vec<u32>> = Vec::new();
        let mut done: Vec<bool> = Vec::new();
        let mut shown = String::new();
        let lang = language.clone();
        let render = |chunks: &[Vec<u32>], done: &[bool]| -> String {
            // the finished prefix of chunks plus the first unfinished one
            let mut texts = Vec::new();
            for (i, c) in chunks.iter().enumerate() {
                let t = tok.decode(c).unwrap_or_default();
                // a byte-fallback character not yet complete renders as U+FFFD
                texts.push(t.trim_end_matches('\u{FFFD}').to_owned());
                if !done.get(i).copied().unwrap_or(false) {
                    break;
                }
            }
            paddock_models::cohere_asr::join_chunks(&texts, lang.as_deref())
        };
        let result = loop {
            tokio::select! {
                out = &mut work => break out,
                p = prx.recv() => {
                    let Some(p) = p else { continue };
                    let c = match p {
                        Progress::Token { chunk, id } => {
                            if chunks.len() <= chunk { chunks.resize(chunk + 1, Vec::new()); done.resize(chunk + 1, false); }
                            if !tok.is_special(id) { chunks[chunk].push(id); }
                            chunk
                        }
                        Progress::ChunkDone { chunk } => {
                            if done.len() <= chunk { chunks.resize(chunk + 1, Vec::new()); done.resize(chunk + 1, false); }
                            done[chunk] = true;
                            chunk
                        }
                    };
                    let _ = c;
                    let text = render(&chunks, &done);
                    if text.len() > shown.len() && text.starts_with(&shown) {
                        let delta = text[shown.len()..].to_owned();
                        shown = text;
                        let ev = json!({"type": "transcript.text.delta", "delta": delta});
                        if tx.send(ev.to_string()).await.is_err() {
                            return;
                        }
                    }
                }
            }
        };
        let t = match result {
            Ok(t) => t,
            Err(e) => {
                let _ = tx
                    .send(json!({"type": "error", "error": {"message": e.to_string()}}).to_string())
                    .await;
                return;
            }
        };
        // whatever the progress events did not show (a held chunk's tail)
        if t.text.len() > shown.len() && t.text.starts_with(&shown) {
            let ev = json!({"type": "transcript.text.delta", "delta": &t.text[shown.len()..]});
            let _ = tx.send(ev.to_string()).await;
        }
        let mut done = json!({
            "type": "transcript.text.done",
            "text": t.text,
            "usage": usage(&t),
        });
        if want_logprobs {
            done["logprobs"] = Value::Array(logprobs(model, &t));
        }
        if verbose_on {
            done["paddock_verbose"] =
                verbose(model, &t, language.as_deref(), grans.0 || !grans.1, grans.1);
        }
        let _ = tx.send(done.to_string()).await;
    });
    let s = futures::stream::unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|d| (Ok(axum::response::sse::Event::default().data(d)), rx))
    });
    axum::response::sse::Sse::new(s)
}

/// `/v1/audio/alignments` on this lane: forced alignment of `text` over the
/// whole recording (one text across every chunk of a long one), times from
/// the boundary head (10 ms) or, with `paddock_word_timing=ctc`, the CTC
/// head (80 ms). Words the audio cannot hold are listed unaligned.
pub async fn align(State(state): State<Arc<AppState>>, mut mp: Multipart) -> Response {
    let Some(model) = state.cohere_asr.as_ref() else {
        return bad("this runner does not serve the Cohere Transcribe 2 lane");
    };
    let mut file: Option<Vec<u8>> = None;
    let mut text: Option<String> = None;
    let mut language: Option<String> = None;
    let mut timing: Option<String> = None;
    loop {
        let field = match mp.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return bad(e.to_string()),
        };
        match field.name().unwrap_or_default().trim_end_matches("[]") {
            "file" => match field.bytes().await {
                Ok(b) => file = Some(b.to_vec()),
                Err(e) => return bad(e.to_string()),
            },
            "text" | "transcript" => {
                text = field.text().await.ok().filter(|s| !s.trim().is_empty())
            }
            "language" => {
                language = field
                    .text()
                    .await
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            }
            "paddock_word_timing" => timing = field.text().await.ok().map(|s| s.trim().to_owned()),
            _ => {
                let _ = field.bytes().await;
            }
        }
    }
    let Some(file) = file else {
        return bad("missing `file` part");
    };
    let Some(text) = text else {
        return bad(
            "missing `text` part - forced alignment aligns an EXISTING transcript; use \
             /v1/audio/transcriptions to produce one",
        );
    };
    let facts = model.recognizer.facts();
    let supported = language
        .as_deref()
        .is_none_or(|l| facts.languages.iter().any(|x| x == l));
    let words = match timing.as_deref() {
        None | Some("boundary") => WordTimes::Boundary,
        Some("ctc") => WordTimes::Ctc,
        Some(v) => return bad(format!("paddock_word_timing '{v}' (boundary | ctc)")),
    };
    let sr = facts.sample_rate;
    let decoded = tokio::task::spawn_blocking(move || -> Result<Vec<f32>, String> {
        let wav = decode_audio(&file)?;
        if wav.samples.is_empty() {
            return Err("audio file holds no samples".into());
        }
        let pcm = resample(&wav.samples, wav.sample_rate, sr as u32)?;
        if pcm.len() > MAX_SECONDS * sr {
            return Err(format!("audio longer than {} hours", MAX_SECONDS / 3600));
        }
        Ok(pcm)
    })
    .await;
    let pcm = match decoded {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return bad(e),
        Err(e) => {
            return err(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                e.to_string(),
            );
        }
    };
    let req = Request {
        pcm,
        // a language outside the 14 still aligns (the labels are its text's);
        // only the no-space rule reads it
        language: language.clone().filter(|_| supported),
        mode: facts.default_mode.clone(),
        words,
        align: Some(text),
        progress: None,
    };
    let t = match model.recognizer.transcribe(req).await {
        Ok(t) => t,
        Err(e) => return service_error(e),
    };
    let mut body = json!({
        "task": "alignment",
        "duration": t.duration,
        "language": language,
        "language_supported": supported,
        "words": words_json(&t),
    });
    if !t.unaligned.is_empty() {
        body["unaligned_words"] = json!(t.unaligned);
    }
    if let Some(e) = &t.alignment_error {
        body["alignment_error"] = json!(e);
    }
    Json(body).into_response()
}
