//! Cohere Transcribe 2 serving seam: one thread owns the model; requests
//! arrive as chunks (the processor's cuts of the clip, dithered by the
//! caller) and leave as transcripts, with word times when asked.
//!
//! The unit of work is a chunk (at most 35 s), never a request. Each turn of
//! the worker:
//!   1. drain new requests into the chunk queue,
//!   2. if slots are free, encode as many queued chunks as fit one pass and
//!      admit each into a slot (its cross K / V; for word times its CTC
//!      input kept and its boundary logits taken now - neither depends on the
//!      text),
//!   3. one batched decoder step over every live slot (a new slot's six
//!      prompt tokens ride the same step as everyone's next token),
//!   4. retire slots that emitted `<|endoftext|>` or reached `max_length`:
//!      time the chunk's words, and answer a request whose chunks are all in.
//!
//! A long file is many chunks that decode side by side; a short request
//! waits behind at most one encoder pass.

pub mod words;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, channel, sync_channel};

use paddock_models::cohere_asr::{CohereAsrConfig, dither, join_chunks};
use paddock_tokenizer::cohere_asr::CohereAsrText;
use tokio::sync::{Semaphore, oneshot};

use crate::gpu_model::cohere_asr::{DecodeRow, GpuCohereAsr, MAX_CHUNK_ROWS, PassPlan};
pub use words::{
    AlignChunk, ChunkWords, FrameWord, align_text, frames_to_seconds, labelled_words, time_chunk,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("the speech recognizer is at its request limit; retry shortly")]
    Busy,
    #[error("the speech recognizer is unavailable")]
    Unavailable,
    #[error("{0}")]
    Backend(String),
}

/// Which word times a request wants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordTimes {
    Off,
    /// the word timestamp (CTC) head alone: 80 ms spans
    Ctc,
    /// refined by the word boundary head to the 10 ms frames
    Boundary,
}

/// One transcription.
pub struct Request {
    /// 16 kHz mono samples
    pub pcm: Vec<f32>,
    /// a code from the checkpoint's list, or None for its own detection
    pub language: Option<String>,
    pub mode: String,
    pub words: WordTimes,
    /// forced alignment: time this text on the audio instead of transcribing
    /// it (`words` picks the timing; Off is taken as Boundary)
    pub align: Option<String>,
    /// where to mirror decode progress, for streaming; a closed receiver is
    /// not an error
    pub progress: Option<tokio::sync::mpsc::UnboundedSender<Progress>>,
}

/// Decode progress. Chunks decode side by side, so their tokens interleave;
/// putting them back in clip order is the consumer's job.
#[derive(Clone, Debug)]
pub enum Progress {
    Token { chunk: usize, id: u32 },
    ChunkDone { chunk: usize },
}

/// A timed word, seconds from the start of the clip.
#[derive(Clone, Debug, PartialEq)]
pub struct TimedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// One chunk's decode.
#[derive(Clone, Debug, Default)]
pub struct ChunkResult {
    /// first sample and length in the clip
    pub start: usize,
    pub samples: usize,
    /// generated tokens (the end token included when emitted) and their
    /// log-probabilities
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f32>,
    pub text: String,
    pub words: ChunkWords,
    pub encoder_rows: usize,
}

/// A finished transcription.
#[derive(Clone, Debug, Default)]
pub struct Transcript {
    pub text: String,
    pub chunks: Vec<ChunkResult>,
    pub words: Vec<TimedWord>,
    /// labelled words that could not be timed
    pub unaligned: Vec<String>,
    pub alignment_error: Option<String>,
    pub duration: f64,
}

impl Transcript {
    pub fn encoder_rows(&self) -> usize {
        self.chunks.iter().map(|c| c.encoder_rows).sum()
    }

    pub fn generated(&self) -> usize {
        self.chunks.iter().map(|c| c.tokens.len()).sum()
    }
}

/// What the loaded checkpoint can tell a caller before any request runs.
#[derive(Clone, Debug)]
pub struct Facts {
    pub languages: Vec<String>,
    pub modes: Vec<String>,
    pub default_mode: String,
    pub weight_bytes: u64,
    pub workspace_bytes: u64,
    pub slots: usize,
    pub sample_rate: usize,
}

struct Job {
    reply: oneshot::Sender<Result<Transcript, String>>,
    progress: Option<tokio::sync::mpsc::UnboundedSender<Progress>>,
    language: Option<String>,
    words: WordTimes,
    duration: f64,
    chunks: Vec<Option<ChunkResult>>,
    align: Option<Align>,
}

/// A forced-alignment request's text, ready for the heads: its words with
/// their CTC labels and the distinct classes (blank included, sorted).
struct Align {
    text: String,
    words: Vec<(String, Vec<u32>)>,
    classes: Vec<u32>,
    /// each chunk's (valid mel frames, head frames, log-probs at `classes`,
    /// boundary logits) once its pass is done
    parts: Vec<Option<(usize, usize, Vec<f32>, Option<Vec<f32>>)>>,
}

struct Queued {
    job: u64,
    chunk: usize,
    start: usize,
    pcm: Vec<f32>,
    prompt: Vec<u32>,
    queued: std::time::Instant,
}

struct Live {
    job: u64,
    chunk: usize,
    start: usize,
    samples: usize,
    frames: usize,
    rows: usize,
    prompt: Vec<u32>,
    /// generated so far; empty until the prompt's step
    seq: Vec<u32>,
    logprobs: Vec<f32>,
    words: WordTimes,
    boundary: Option<Vec<f32>>,
}

enum Msg {
    Job {
        id: u64,
        job: Job,
        chunks: Vec<Queued>,
    },
}

/// Encoder rows one pass packs at most (whole chunks).
const PASS_ROWS: usize = 16 * MAX_CHUNK_ROWS;

/// While slots are decoding, an encoder pass waits for this many queued rows
/// (or for its oldest chunk to have waited `ADMIT_WAIT`) before it runs: a
/// pass reads all the encoder's weights however few rows it carries, so a
/// pass per arriving chunk spends the GPU re-reading 4 GB for ~120 rows -
/// measured, c32 short clips: 130 passes of ~2 chunks took 79% of the
/// wall. An idle worker admits at once (a lone request pays no wait).
const ADMIT_ROWS: usize = 2048;
const ADMIT_WAIT: std::time::Duration = std::time::Duration::from_millis(40);

/// Handle to a Cohere Transcribe 2 model running on its own CUDA thread.
pub struct Recognizer {
    tx: SyncSender<Msg>,
    facts: Facts,
    cfg: Arc<CohereAsrConfig>,
    tok: Arc<CohereAsrText>,
    metrics: Arc<crate::metrics::EngineMetrics>,
    permits: Arc<Semaphore>,
    next: AtomicU64,
}

impl Recognizer {
    /// Start the worker: `build` runs on it (the model is created where it
    /// lives), the tokenizers are read from `dir`, then one silent second
    /// warms every kernel's first launch. `slots` chunks decode at once.
    pub fn spawn<F>(build: F, dir: PathBuf, slots: usize) -> Result<Self, String>
    where
        F: FnOnce() -> Result<GpuCohereAsr, String> + Send + 'static,
    {
        let slots = slots.max(1);
        let tok = Arc::new(CohereAsrText::from_dir(&dir).map_err(|e| e.to_string())?);
        let cfg = Arc::new(CohereAsrConfig::from_dir(&dir)?);
        let (tx, rx) = sync_channel::<Msg>(4 * slots);
        let (ready, wait) = channel::<Result<Facts, String>>();
        let metrics = Arc::new(crate::metrics::EngineMetrics::default());
        let m = Arc::clone(&metrics);
        let wtok = Arc::clone(&tok);
        std::thread::Builder::new()
            .name("paddock-cohere-asr".into())
            .spawn(move || {
                let model = match build().and_then(|mut model| {
                    model.prepare_pass(PASS_ROWS).map_err(|e| e.to_string())?;
                    model
                        .prepare_decode(slots, slots * 6 + slots)
                        .map_err(|e| e.to_string())?;
                    model.prepare_keep(slots).map_err(|e| e.to_string())?;
                    warm(&mut model, &wtok)?;
                    Ok(model)
                }) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let facts = Facts {
                    languages: model.cfg.languages.clone(),
                    modes: model.cfg.modes.clone(),
                    default_mode: model.cfg.default_mode.clone(),
                    weight_bytes: model.weights_bytes(),
                    workspace_bytes: model
                        .exec()
                        .process_mem_used()
                        .unwrap_or(0)
                        .saturating_sub(model.weights_bytes()),
                    slots,
                    sample_rate: model.cfg.front.sample_rate,
                };
                m.weights_mem_bytes.store(facts.weight_bytes, Relaxed);
                m.model_mem_bytes
                    .store(facts.weight_bytes + facts.workspace_bytes, Relaxed);
                if ready.send(Ok(facts)).is_err() {
                    return;
                }
                worker(model, &wtok, rx, slots, &m);
            })
            .map_err(|e| e.to_string())?;
        let facts = wait
            .recv()
            .map_err(|_| "Cohere Transcribe 2 worker failed at startup")??;
        Ok(Self {
            tx,
            facts,
            cfg,
            tok,
            metrics,
            permits: Arc::new(Semaphore::new(8 * slots)),
            next: AtomicU64::new(1),
        })
    }

    pub fn facts(&self) -> &Facts {
        &self.facts
    }

    pub fn config(&self) -> &CohereAsrConfig {
        &self.cfg
    }

    pub fn text(&self) -> &Arc<CohereAsrText> {
        &self.tok
    }

    pub fn metrics(&self) -> Arc<crate::metrics::EngineMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Transcribe one clip. The host-side front end (the processor's chunk
    /// cuts and each chunk's dither) runs on the blocking pool, not the
    /// worker.
    pub async fn transcribe(&self, req: Request) -> Result<Transcript, Error> {
        let permit = self
            .permits
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::Busy)?;
        let mode = req.mode.clone();
        let prompt: Vec<u32> = self
            .cfg
            .prompt_tokens(req.language.as_deref(), &mode)
            .map_err(Error::Invalid)?
            .iter()
            .map(|t| {
                self.tok
                    .id(t)
                    .ok_or_else(|| Error::Backend(format!("prompt token {t} missing")))
            })
            .collect::<Result<_, _>>()?;
        if req.pcm.is_empty() {
            return Err(Error::Invalid("audio clip holds no samples".into()));
        }
        let align = match &req.align {
            None => None,
            Some(text) => {
                let words = labelled_words(&self.tok, text, req.language.as_deref())
                    .map_err(Error::Invalid)?;
                let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
                if labels.is_empty() {
                    return Err(Error::Invalid(
                        "`text` holds no alignable words (nothing with letters or digits)".into(),
                    ));
                }
                let classes =
                    paddock_models::cohere_asr::align::Targets::new(&labels, self.tok.blank())
                        .classes;
                Some(Align {
                    text: text.clone(),
                    words,
                    classes,
                    parts: Vec::new(),
                })
            }
        };
        let words_mode = match (&align, req.words) {
            (Some(_), WordTimes::Off) => WordTimes::Boundary,
            (_, w) => w,
        };
        let cfg = Arc::clone(&self.cfg);
        let duration = req.pcm.len() as f64 / cfg.front.sample_rate as f64;
        let mut pcm = req.pcm;
        let chunks = tokio::task::spawn_blocking(move || {
            // a clip under one hop has no frame: pad it with silence to one
            if pcm.len() < cfg.front.hop {
                pcm.resize(cfg.front.hop, 0.0);
            }
            cfg.chunks(&pcm)
                .into_iter()
                .map(|r| {
                    let mut c = pcm[r.clone()].to_vec();
                    if c.len() < cfg.front.hop {
                        c.resize(cfg.front.hop, 0.0);
                    }
                    dither::apply(&mut c, cfg.front.dither);
                    (r.start, c)
                })
                .collect::<Vec<_>>()
        })
        .await
        .map_err(|e| Error::Backend(e.to_string()))?;
        let id = self.next.fetch_add(1, Relaxed);
        let (reply, rx) = oneshot::channel();
        let n = chunks.len();
        let queued = chunks
            .into_iter()
            .enumerate()
            .map(|(i, (start, pcm))| Queued {
                job: id,
                chunk: i,
                start,
                pcm,
                prompt: prompt.clone(),
                queued: std::time::Instant::now(),
            })
            .collect();
        let job = Job {
            reply,
            progress: req.progress,
            language: req.language,
            words: words_mode,
            duration,
            chunks: vec![None; n],
            align: align.map(|mut a| {
                a.parts = vec![None; n];
                a
            }),
        };
        match self.tx.try_send(Msg::Job {
            id,
            job,
            chunks: queued,
        }) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(Error::Busy),
            Err(TrySendError::Disconnected(_)) => return Err(Error::Unavailable),
        }
        let out = rx.await.map_err(|_| Error::Unavailable)?;
        drop(permit);
        out.map_err(Error::Backend)
    }
}

/// One silent second through a pass and a decode, so the first request pays
/// no kernel's first launch.
fn warm(model: &mut GpuCohereAsr, tok: &CohereAsrText) -> Result<(), String> {
    let mut pcm = vec![0f32; model.cfg.front.sample_rate];
    dither::apply(&mut pcm, model.cfg.front.dither);
    model
        .encode_pass(&PassPlan {
            chunks: vec![&pcm],
            heads: true,
        })
        .map_err(|e| format!("Cohere Transcribe 2 warm-up: {e}"))?;
    let mode = model.cfg.default_mode.clone();
    let prompt: Vec<u32> = model
        .cfg
        .prompt_tokens(None, &mode)?
        .iter()
        .filter_map(|t| tok.id(t))
        .collect();
    model.admit_cross(0, 0).map_err(|e| e.to_string())?;
    let rows: Vec<DecodeRow> = prompt
        .iter()
        .enumerate()
        .map(|(i, &t)| DecodeRow {
            slot: 0,
            token: t,
            pos: i as u32,
            cross_rows: model.cfg.encoder_rows(pcm.len()) as u32,
        })
        .collect();
    model.step(&rows).map_err(|e| e.to_string())?;
    model.boundary_logits(0).map_err(|e| e.to_string())?;
    model.keep_ts(0, 0).map_err(|e| e.to_string())?;
    model
        .ctc_logprobs_kept(0, model.cfg.encoder_rows(pcm.len()), &[tok.blank()])
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn worker(
    mut model: GpuCohereAsr,
    tok: &CohereAsrText,
    rx: Receiver<Msg>,
    slots: usize,
    m: &crate::metrics::EngineMetrics,
) {
    let mut jobs: HashMap<u64, Job> = HashMap::new();
    let mut queue: VecDeque<Queued> = VecDeque::new();
    let mut live: Vec<Option<Live>> = (0..slots).map(|_| None).collect();
    let eos = model.cfg.eos;
    let max_len = model
        .cfg
        .max_length
        .min(crate::gpu_model::cohere_asr::MAX_DEC_POS);
    loop {
        let busy = !queue.is_empty() || live.iter().any(Option::is_some);
        let mut msgs = Vec::new();
        if !busy {
            match rx.recv() {
                Ok(msg) => msgs.push(msg),
                Err(_) => break,
            }
        }
        while let Ok(msg) = rx.try_recv() {
            msgs.push(msg);
        }
        for Msg::Job { id, job, chunks } in msgs {
            jobs.insert(id, job);
            queue.extend(chunks);
        }

        // ---- admission: one pass over as many queued chunks as fit - a
        // transcription chunk needs a free slot, an alignment chunk none
        let free: Vec<usize> = (0..slots).filter(|&s| live[s].is_none()).collect();
        let idle = free.len() == slots;
        let waiting: usize = queue
            .iter()
            .map(|q| model.cfg.encoder_rows(q.pcm.len()))
            .sum();
        let (admit_rows, admit_wait) = admit_policy();
        let due = idle
            || waiting >= admit_rows
            || queue
                .front()
                .is_some_and(|q| q.queued.elapsed() >= admit_wait);
        if !queue.is_empty() && due {
            let mut take: Vec<Queued> = Vec::new();
            let mut rest: VecDeque<Queued> = VecDeque::new();
            let (mut rows, mut decodes) = (0usize, 0usize);
            while let Some(q) = queue.pop_front() {
                let aligning = jobs.get(&q.job).is_some_and(|j| j.align.is_some());
                let r = model.cfg.encoder_rows(q.pcm.len());
                let fits = take.is_empty() || rows + r <= PASS_ROWS;
                if fits && (aligning || decodes < free.len()) {
                    rows += r;
                    decodes += usize::from(!aligning);
                    take.push(q);
                } else {
                    rest.push_back(q);
                    if !fits {
                        break;
                    }
                }
            }
            rest.extend(queue.drain(..));
            queue = rest;
            if !take.is_empty() {
                m.phase.store(crate::metrics::PHASE_PREFILL, Relaxed);
                let heads = take
                    .iter()
                    .any(|q| jobs.get(&q.job).is_some_and(|j| j.words != WordTimes::Off));
                let plan = PassPlan {
                    chunks: take.iter().map(|q| q.pcm.as_slice()).collect(),
                    heads,
                };
                match model.encode_pass(&plan) {
                    Ok(enc) => {
                        let mut next_free = free.iter().copied();
                        for (i, (q, ch)) in take.into_iter().zip(enc).enumerate() {
                            if jobs.get(&q.job).is_some_and(|j| j.align.is_some()) {
                                if let Err(e) =
                                    align_part(&mut model, &mut jobs, &q, i, ch.frames, ch.rows)
                                {
                                    fail(&mut jobs, q.job, e);
                                }
                                continue;
                            }
                            let Some(slot) = next_free.next() else {
                                fail(&mut jobs, q.job, "no free slot".into());
                                continue;
                            };
                            let words = jobs.get(&q.job).map_or(WordTimes::Off, |j| j.words);
                            let r = (|| -> Result<Option<Vec<f32>>, String> {
                                model.admit_cross(i, slot).map_err(|e| e.to_string())?;
                                if words == WordTimes::Off {
                                    return Ok(None);
                                }
                                model.keep_ts(i, slot).map_err(|e| e.to_string())?;
                                if words == WordTimes::Boundary {
                                    return model
                                        .boundary_logits(i)
                                        .map(Some)
                                        .map_err(|e| e.to_string());
                                }
                                Ok(None)
                            })();
                            match r {
                                Ok(boundary) => {
                                    live[slot] = Some(Live {
                                        job: q.job,
                                        chunk: q.chunk,
                                        start: q.start,
                                        samples: q.pcm.len(),
                                        frames: ch.frames,
                                        rows: ch.rows,
                                        prompt: q.prompt,
                                        seq: Vec::new(),
                                        logprobs: Vec::new(),
                                        words,
                                        boundary,
                                    })
                                }
                                Err(e) => fail(&mut jobs, q.job, e),
                            }
                        }
                    }
                    Err(e) => {
                        for q in take {
                            fail(&mut jobs, q.job, e.to_string());
                        }
                    }
                }
            }
        }

        // ---- one step over every live slot
        let mut rows = Vec::new();
        let mut owner = Vec::new();
        for (s, l) in live.iter().enumerate() {
            let Some(l) = l else { continue };
            match l.seq.last() {
                None => {
                    for (i, &t) in l.prompt.iter().enumerate() {
                        rows.push(DecodeRow {
                            slot: s as u32,
                            token: t,
                            pos: i as u32,
                            cross_rows: l.rows as u32,
                        });
                    }
                }
                Some(&t) => rows.push(DecodeRow {
                    slot: s as u32,
                    token: t,
                    pos: (l.prompt.len() + l.seq.len() - 1) as u32,
                    cross_rows: l.rows as u32,
                }),
            }
            owner.push((s, rows.len() - 1));
        }
        m.active_slots.store(owner.len() as u32, Relaxed);
        if rows.is_empty() {
            m.phase.store(crate::metrics::PHASE_IDLE, Relaxed);
            continue;
        }
        m.phase.store(crate::metrics::PHASE_DECODE, Relaxed);
        let out = match model.step(&rows) {
            Ok(o) => o,
            Err(e) => {
                let e = e.to_string();
                for l in live.iter_mut() {
                    if let Some(l) = l.take() {
                        fail(&mut jobs, l.job, e.clone());
                    }
                }
                continue;
            }
        };
        let mut done = Vec::new();
        for (s, row) in owner {
            let Some(l) = live[s].as_mut() else { continue };
            let id = out.ids[row];
            l.seq.push(id);
            l.logprobs.push(out.logprobs[row]);
            if let Some(p) = jobs.get(&l.job).and_then(|j| j.progress.as_ref()) {
                let _ = p.send(Progress::Token { chunk: l.chunk, id });
            }
            if id == eos || l.prompt.len() + l.seq.len() >= max_len {
                done.push(s);
            }
        }
        // ---- retire
        for s in done {
            let Some(l) = live[s].take() else { continue };
            let r = finish(
                &mut model,
                tok,
                s,
                &l,
                jobs.get(&l.job).and_then(|j| j.language.clone()),
            );
            let Some(job) = jobs.get_mut(&l.job) else {
                continue;
            };
            if let Some(p) = job.progress.as_ref() {
                let _ = p.send(Progress::ChunkDone { chunk: l.chunk });
            }
            match r {
                Ok(c) => job.chunks[l.chunk] = Some(c),
                Err(e) => {
                    fail(&mut jobs, l.job, e);
                    continue;
                }
            }
            if job.chunks.iter().all(Option::is_some)
                && let Some(job) = jobs.remove(&l.job)
            {
                let t = assemble(
                    &model.cfg,
                    job.chunks.into_iter().flatten().collect(),
                    job.language.as_deref(),
                    job.duration,
                );
                let _ = job.reply.send(Ok(t));
            }
        }
    }
}

/// An alignment chunk's head outputs, right after its pass; the request is
/// answered once every chunk's are in.
fn align_part(
    model: &mut GpuCohereAsr,
    jobs: &mut HashMap<u64, Job>,
    q: &Queued,
    chunk: usize,
    frames: usize,
    rows: usize,
) -> Result<(), String> {
    let Some(job) = jobs.get_mut(&q.job) else {
        return Ok(());
    };
    let a = job.align.as_mut().ok_or("not an alignment")?;
    let lp = model
        .ctc_logprobs(chunk, &a.classes)
        .map_err(|e| e.to_string())?;
    let bnd = if job.words == WordTimes::Boundary {
        Some(model.boundary_logits(chunk).map_err(|e| e.to_string())?)
    } else {
        None
    };
    a.parts[q.chunk] = Some((frames, rows, lp, bnd));
    if a.parts.iter().any(Option::is_none) {
        return Ok(());
    }
    let job = jobs.remove(&q.job).ok_or("job gone")?;
    let a = job.align.ok_or("not an alignment")?;
    let parts: Vec<_> = a.parts.into_iter().flatten().collect();
    let chunks: Vec<AlignChunk<'_>> = parts
        .iter()
        .map(|(f, r, lp, b)| AlignChunk {
            frames: *f,
            head_frames: *r,
            lp,
            boundary: b.as_deref(),
        })
        .collect();
    let blank = *a.classes.last().ok_or("no classes")?;
    let out = align_text(&model.cfg, &a.words, blank, &a.classes, &chunks);
    let t = out.map(|w| {
        let (hop, sr) = (model.cfg.front.hop, model.cfg.front.sample_rate);
        Transcript {
            text: a.text.clone(),
            chunks: Vec::new(),
            words: w
                .words
                .iter()
                .map(|x| TimedWord {
                    text: x.text.clone(),
                    start: frames_to_seconds(x.start, hop, sr),
                    end: frames_to_seconds(x.end, hop, sr),
                })
                .collect(),
            unaligned: w.unaligned,
            alignment_error: w.error,
            duration: job.duration,
        }
    });
    let _ = job.reply.send(t);
    Ok(())
}

/// The admission thresholds, `PADDOCK_CA_ADMIT_ROWS` / `PADDOCK_CA_ADMIT_MS`
/// overriding them in development builds.
fn admit_policy() -> (usize, std::time::Duration) {
    static P: std::sync::OnceLock<(usize, std::time::Duration)> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let rows = std::env::var("PADDOCK_CA_ADMIT_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(ADMIT_ROWS);
        let ms = std::env::var("PADDOCK_CA_ADMIT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .map_or(ADMIT_WAIT, std::time::Duration::from_millis);
        (rows, ms)
    })
}

fn fail(jobs: &mut HashMap<u64, Job>, id: u64, e: String) {
    if let Some(j) = jobs.remove(&id) {
        let _ = j.reply.send(Err(e));
    }
}

/// A retired slot's chunk: its text and, when asked, its word times.
fn finish(
    model: &mut GpuCohereAsr,
    tok: &CohereAsrText,
    slot: usize,
    l: &Live,
    language: Option<String>,
) -> Result<ChunkResult, String> {
    let mut all = l.prompt.clone();
    all.extend(&l.seq);
    let text = tok.decode(&all).map_err(|e| e.to_string())?;
    let words = if l.words == WordTimes::Off || text.is_empty() {
        ChunkWords::default()
    } else {
        let cfg = model.cfg.clone();
        let rows = l.rows;
        let mut ctc = |cls: &[u32]| {
            model
                .ctc_logprobs_kept(slot, rows, cls)
                .map_err(|e| e.to_string())
        };
        time_chunk(
            &cfg,
            tok,
            &mut ctc,
            l.boundary.as_deref(),
            l.frames,
            rows,
            &text,
            language.as_deref(),
        )?
    };
    Ok(ChunkResult {
        start: l.start,
        samples: l.samples,
        tokens: l.seq.clone(),
        logprobs: l.logprobs.clone(),
        text,
        words,
        encoder_rows: l.rows,
    })
}

/// A request's chunks as one transcript: the texts joined as the processor's
/// `decode` joins them, the words offset by each chunk's start (its valid
/// frames, the processor's own offset).
fn assemble(
    cfg: &CohereAsrConfig,
    chunks: Vec<ChunkResult>,
    language: Option<&str>,
    duration: f64,
) -> Transcript {
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    let text = join_chunks(&texts, language);
    let mut words = Vec::new();
    let mut unaligned = Vec::new();
    let mut errors = Vec::new();
    let mut offset = 0usize;
    for c in &chunks {
        for w in &c.words.words {
            words.push(TimedWord {
                text: w.text.clone(),
                start: frames_to_seconds(offset + w.start, cfg.front.hop, cfg.front.sample_rate),
                end: frames_to_seconds(offset + w.end, cfg.front.hop, cfg.front.sample_rate),
            });
        }
        unaligned.extend(c.words.unaligned.iter().cloned());
        if let Some(e) = &c.words.error {
            errors.push(e.clone());
        }
        offset += c.samples / cfg.front.hop;
    }
    Transcript {
        text,
        chunks,
        words,
        unaligned,
        alignment_error: (!errors.is_empty()).then(|| errors.join(" ")),
        duration,
    }
}
