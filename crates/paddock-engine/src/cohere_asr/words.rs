//! The word timing the processor does after the encoder pass
//! (`align_word_timestamps`), on the native model's head outputs.
//!
//! A text is split into the processor's words and each word into the word
//! timestamp head's labels (`paddock_tokenizer::cohere_asr`); the head's
//! log-probabilities at those labels' classes come off the device; the labels
//! are force-aligned at 80 ms and merged into spans
//! (`paddock_models::cohere_asr::align`), and, with the word boundary head,
//! each word's start and end move onto its 10 ms scores. Times are whole
//! spectrogram frames, kept as frames until the caller adds the chunk's
//! offset, so the seconds are the processor's `round(.., 2)` exactly.

use paddock_models::cohere_asr::align::{
    Targets, align_across_chunks, label_spans, log_sigmoid, place_word_boundaries,
    spectrogram_spans,
};
use paddock_models::cohere_asr::{CohereAsrConfig, no_space};
use paddock_tokenizer::cohere_asr::CohereAsrText;

/// One timed word, in spectrogram frames (10 ms) from its chunk's start.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameWord {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// A chunk's word times: the timed words (words without a CTC label, such
/// as punctuation alone, are left out), and what went wrong, if anything -
/// too few frames for the labels (every word unaligned), or no placement of
/// the boundaries (the words keep the CTC head's times).
#[derive(Clone, Debug, Default)]
pub struct ChunkWords {
    pub words: Vec<FrameWord>,
    /// labelled words that could not be timed, as their text
    pub unaligned: Vec<String>,
    pub error: Option<String>,
}

/// A text's words with their CTC labels (none for punctuation alone).
pub fn labelled_words(
    tok: &CohereAsrText,
    text: &str,
    language: Option<&str>,
) -> Result<Vec<(String, Vec<u32>)>, String> {
    let ns = no_space(language, text);
    let words = tok.words(text, ns).map_err(|e| e.to_string())?;
    words
        .into_iter()
        .map(|w| {
            let l = tok.labels(&w).map_err(|e| e.to_string())?;
            Ok((w, l))
        })
        .collect()
}

/// The labelled words' spans from their labels' spans, in order: each word's
/// first label's start and its last label's end.
fn word_spans(
    words: &[(String, Vec<u32>)],
    spans: &[(usize, usize)],
) -> Result<Vec<(String, usize, usize)>, String> {
    let mut it = spans.iter();
    let mut out = Vec::new();
    for (w, l) in words {
        if l.is_empty() {
            continue;
        }
        let first = *it.next().ok_or("fewer spans than labels")?;
        let mut last = first;
        for _ in 1..l.len() {
            last = *it.next().ok_or("fewer spans than labels")?;
        }
        out.push((w.clone(), first.0, last.1));
    }
    Ok(out)
}

/// The processor's `_time_words` from the words' CTC spans over `frames`
/// spectrogram frames: the CTC times (ends capped at the frames), or with
/// the word boundary head's `[frames][2]` logits the boundaries placed near
/// them.
fn place(
    cfg: &CohereAsrConfig,
    spans: &[(String, usize, usize)],
    frames: usize,
    boundary: Option<&[f32]>,
) -> ChunkWords {
    let ctc_words: Vec<FrameWord> = spans
        .iter()
        .map(|(w, s, e)| FrameWord {
            text: w.clone(),
            start: *s,
            end: (*e).min(frames),
        })
        .collect();
    let Some(logits) = boundary else {
        return ChunkWords {
            words: ctc_words,
            ..Default::default()
        };
    };
    // log-sigmoid scores per frame, plus a repeated last position where the
    // last word can end
    let mut start = Vec::with_capacity(frames + 1);
    let mut end = Vec::with_capacity(frames + 1);
    for r in logits.as_chunks::<2>().0.iter().take(frames) {
        start.push(log_sigmoid(f64::from(r[0])));
        end.push(log_sigmoid(f64::from(r[1])));
    }
    if let (Some(&s), Some(&e)) = (start.last(), end.last()) {
        start.push(s);
        end.push(e);
    }
    let anchors: Vec<(i64, i64)> = spans
        .iter()
        .map(|(_, s, e)| (*s as i64, *e as i64))
        .collect();
    match place_word_boundaries(
        &start,
        &end,
        &anchors,
        cfg.words.window_frames as f64,
        cfg.words.penalty,
        cfg.words.min_duration as i64,
    ) {
        Some(b) => ChunkWords {
            words: spans
                .iter()
                .zip(b)
                .map(|((w, _, _), (s, e))| FrameWord {
                    text: w.clone(),
                    start: s as usize,
                    end: e as usize,
                })
                .collect(),
            ..Default::default()
        },
        None => ChunkWords {
            words: ctc_words,
            unaligned: Vec::new(),
            error: Some(format!(
                "Infeasible word boundary placement: {} words in {frames} spectrogram frames with \
                 `word_boundary_min_duration_frames={}` and `word_boundary_window_frames={}`; the \
                 words keep the word timestamp head's times.",
                spans.len(),
                cfg.words.min_duration,
                cfg.words.window_frames
            )),
        },
    }
}

/// Times `text` (the chunk's transcript, or any text to force-align) on one
/// chunk of `frames` valid mel frames and `head_frames` encoder rows.
/// `ctc` returns the word timestamp head's log-probabilities at the given
/// classes (`[head_frames][classes]`); `boundary`, the word boundary head's
/// `[frames][2]` logits, refines the 80 ms spans - without it the words keep
/// the CTC spans, as the vLLM integration serves them.
#[allow(clippy::too_many_arguments)]
pub fn time_chunk(
    cfg: &CohereAsrConfig,
    tok: &CohereAsrText,
    ctc: &mut dyn FnMut(&[u32]) -> Result<Vec<f32>, String>,
    boundary: Option<&[f32]>,
    frames: usize,
    head_frames: usize,
    text: &str,
    language: Option<&str>,
) -> Result<ChunkWords, String> {
    let words = labelled_words(tok, text, language)?;
    let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
    if labels.is_empty() {
        return Ok(ChunkWords::default());
    }
    let t = Targets::new(&labels, tok.blank());
    if t.split(head_frames).is_none() {
        return Ok(ChunkWords {
            words: Vec::new(),
            unaligned: words
                .iter()
                .filter(|(_, l)| !l.is_empty())
                .map(|(w, _)| w.clone())
                .collect(),
            error: Some(format!(
                "{head_frames} frames are too few for {} CTC labels with {} adjacent repeats, \
                 even with each frame split in two.",
                labels.len(),
                t.repeats
            )),
        });
    }
    let lp = ctc(&t.classes)?;
    let spans = label_spans(&t, &lp, head_frames, cfg.encoder.sub_factor)?;
    let spans = word_spans(&words, &spans)?;
    Ok(place(cfg, &spans, frames, boundary))
}

/// One chunk of a text force-aligned across several: its valid mel frames,
/// head frames, the head's log-probabilities at the text's classes
/// (`[head_frames][classes]`, the classes of [`align_text`]'s `classes`) and,
/// for 10 ms times, its boundary logits `[frames][2]`.
pub struct AlignChunk<'a> {
    pub frames: usize,
    pub head_frames: usize,
    pub lp: &'a [f32],
    pub boundary: Option<&'a [f32]>,
}

/// Forced alignment of one text over all the chunks of a long audio, the
/// processor's `_align_text_across_chunks` (one chunk: [`time_chunk`]'s
/// path): the labels aligned across the chunks as one sequence, words whose
/// labels the audio could not all hold unaligned, times in frames from the
/// audio's start. `classes` = the text's distinct classes with the blank,
/// sorted ([`Targets::new`]'s).
pub fn align_text(
    cfg: &CohereAsrConfig,
    words: &[(String, Vec<u32>)],
    blank: u32,
    classes: &[u32],
    chunks: &[AlignChunk<'_>],
) -> Result<ChunkWords, String> {
    let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
    if labels.is_empty() {
        return Ok(ChunkWords::default());
    }
    let sub = cfg.encoder.sub_factor;
    let lengths: Vec<usize> = chunks.iter().map(|c| c.frames).collect();
    let total: usize = lengths.iter().sum();
    let boundary: Option<Vec<f32>> = chunks
        .iter()
        .map(|c| c.boundary.map(|b| &b[..2 * c.frames]))
        .collect::<Option<Vec<_>>>()
        .map(|v| v.concat());
    if chunks.len() == 1 {
        let c = &chunks[0];
        let t = Targets::new(&labels, blank);
        if t.split(c.head_frames).is_none() {
            return Ok(ChunkWords {
                words: Vec::new(),
                unaligned: words
                    .iter()
                    .filter(|(_, l)| !l.is_empty())
                    .map(|(w, _)| w.clone())
                    .collect(),
                error: Some(format!(
                    "{} frames are too few for {} CTC labels with {} adjacent repeats, even with \
                     each frame split in two.",
                    c.head_frames,
                    labels.len(),
                    t.repeats
                )),
            });
        }
        // the chunk's rows are at the text's classes already: the target
        // classes are those, in the same order
        let spans = label_spans(&t, c.lp, c.head_frames, sub)?;
        let spans = word_spans(words, &spans)?;
        return Ok(place(cfg, &spans, total, boundary.as_deref()));
    }
    let head: Vec<usize> = chunks.iter().map(|c| c.head_frames).collect();
    let lps: Vec<&[f32]> = chunks.iter().map(|c| c.lp).collect();
    let spans = align_across_chunks(&labels, blank, classes, &lps, &head)?;
    // words with all their labels kept are timed; the rest run past the audio
    let mut kept = Vec::new();
    let mut kept_labels = 0usize;
    for (w, l) in words {
        if kept_labels + l.len() > spans.len() {
            break;
        }
        kept.push((w.clone(), l.clone()));
        kept_labels += l.len();
    }
    let unaligned: Vec<String> = words[kept.len()..]
        .iter()
        .filter(|(_, l)| !l.is_empty())
        .map(|(w, _)| w.clone())
        .collect();
    let label_spans = spectrogram_spans(&spans[..kept_labels], &lengths, &head, sub);
    let spans = word_spans(&kept, &label_spans)?;
    let mut out = place(cfg, &spans, total, boundary.as_deref());
    if !unaligned.is_empty() {
        let leftover = format!(
            "The last {} words of the text could not be aligned; it may not match the audio.",
            unaligned.len()
        );
        out.error = Some(match out.error {
            None => leftover,
            Some(e) => format!("{leftover} {e}"),
        });
        out.unaligned = unaligned;
    }
    Ok(out)
}

/// A frame count as the processor's seconds (`round(frames * 0.01, 2)`).
pub fn frames_to_seconds(frames: usize, hop: usize, sample_rate: usize) -> f64 {
    // whole frames: k hops of hop / sr seconds; at 10 ms the nearest double
    // to k / 100 is what round(.., 2) yields
    (frames * hop) as f64 / sample_rate as f64
}
