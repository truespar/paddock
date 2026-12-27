//! Cohere Transcribe 2 (`CohereLabs/cohere-transcribe-2.0` and its Nano
//! sibling; transformers `cohere_asr_v2`): what the checkpoint directory
//! fixes for a native lane - the encoder / decoder / alignment-head geometry
//! from `config.json`, the front end and the word-boundary placement from
//! `processor_config.json`, and the processor's host-side arithmetic that a
//! transcript depends on: where long audio is cut, the deterministic dither
//! noise, the decoder prompt and how chunk texts are joined.
//!
//! Both sizes share one graph; every count below is read, none assumed, and a
//! sibling with another layout (a different subsampling, a non-square
//! attention, an unknown prompt slot) is refused at load.

pub mod align;
mod casefold;
pub mod dither;
pub mod fp8;

use std::path::Path;

use serde_json::Value;

/// The encoder: a FastConformer with rope, per-head q/k RMSNorm, SwiGLU and
/// RMSNorm (Macaron blocks, the conv module's BatchNorm folded at load).
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderGeom {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub conv_kernel: usize,
    /// the subsampler's conv channels (256) and its total stride (8)
    pub sub_channels: usize,
    pub sub_factor: usize,
    pub mel: usize,
    pub rope_theta: f64,
    pub eps: f32,
}

/// The decoder: pre-RMSNorm, GQA self-attention with q/k RMSNorm and rope,
/// cross-attention with q/k RMSNorm over the projected encoder rows, SwiGLU.
#[derive(Clone, Debug, PartialEq)]
pub struct DecoderGeom {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub vocab: usize,
    pub max_positions: usize,
    pub rope_theta: f64,
    pub eps: f32,
}

/// The two alignment heads on the encoder: the word timestamp (CTC) head on
/// block `timestamp_layer`'s output and the word boundary head on block
/// `boundary_layer`'s, both before the final norm.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadsGeom {
    pub timestamp_layer: usize,
    pub boundary_layer: usize,
    /// CTC classes including the blank (the alignment tokenizer's `▁`)
    pub ctc_vocab: usize,
    pub hidden: usize,
    pub kernel: usize,
    pub dilations: Vec<usize>,
}

/// The feature extractor (`CohereAsrFeatureExtractor`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrontEnd {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub win: usize,
    pub hop: usize,
    pub preemphasis: f32,
    pub dither: f32,
    /// longest chunk, and the span before a chunk's end searched for a quiet
    /// cut, in samples; audio of at most `fast` samples is never cut
    pub chunk: usize,
    pub context: usize,
    pub fast: usize,
    pub energy_window: usize,
}

/// The processor's word-boundary placement (spectrogram frames).
#[derive(Clone, Debug, PartialEq)]
pub struct WordBoundary {
    pub window_frames: usize,
    pub penalty: f64,
    pub min_duration: usize,
}

/// Everything the lane reads from the checkpoint directory.
#[derive(Clone, Debug, PartialEq)]
pub struct CohereAsrConfig {
    pub encoder: EncoderGeom,
    pub decoder: DecoderGeom,
    pub heads: HeadsGeom,
    pub front: FrontEnd,
    pub words: WordBoundary,
    /// `<|endoftext|>`, `<pad>`, and `▁` (the decoder start)
    pub eos: u32,
    pub pad: u32,
    pub decoder_start: u32,
    /// `generation_config.json`'s `max_length` (prompt included)
    pub max_length: usize,
    /// the prompt's languages in the checkpoint's order, and its modes
    pub languages: Vec<String>,
    pub modes: Vec<String>,
    /// the token the language slot takes when the caller names none
    pub auto_language: String,
    pub default_mode: String,
}

fn bad(what: impl std::fmt::Display) -> String {
    format!("Cohere Transcribe 2 checkpoint: {what}")
}

fn read_json(dir: &Path, name: &str) -> Result<Value, String> {
    let p = dir.join(name);
    let s = std::fs::read(&p).map_err(|e| bad(format!("{}: {e}", p.display())))?;
    serde_json::from_slice(&s).map_err(|e| bad(format!("{name}: {e}")))
}

fn uint(v: &Value, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| bad(format!("`{key}` missing or not an integer")))
}

fn float(v: &Value, key: &str) -> Result<f64, String> {
    v.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| bad(format!("`{key}` missing or not a number")))
}

fn want(ok: bool, what: &str) -> Result<(), String> {
    if ok { Ok(()) } else { Err(bad(what)) }
}

fn rope_theta(v: &Value) -> Result<f64, String> {
    let r = v
        .get("rope_parameters")
        .ok_or_else(|| bad("rope_parameters missing"))?;
    want(
        r.get("rope_type").and_then(Value::as_str) == Some("default"),
        "rope_type other than `default`",
    )?;
    float(r, "rope_theta")
}

impl CohereAsrConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let c = read_json(dir, "config.json")?;
        want(
            c.get("model_type").and_then(Value::as_str) == Some("cohere_asr_v2"),
            "model_type is not cohere_asr_v2",
        )?;
        let e = c
            .get("encoder_config")
            .ok_or_else(|| bad("encoder_config missing"))?;
        let d = c
            .get("decoder_config")
            .ok_or_else(|| bad("decoder_config missing"))?;
        let h = c
            .get("alignment_head_config")
            .ok_or_else(|| bad("alignment_head_config missing"))?;

        let ed = uint(e, "hidden_size")?;
        let eh = uint(e, "num_attention_heads")?;
        want(
            eh > 0 && ed % eh == 0,
            "encoder width not a multiple of its heads",
        )?;
        let encoder = EncoderGeom {
            d: ed,
            layers: uint(e, "num_hidden_layers")?,
            heads: eh,
            head_dim: ed / eh,
            ff: uint(e, "intermediate_size")?,
            conv_kernel: uint(e, "conv_kernel_size")?,
            sub_channels: uint(e, "subsampling_conv_channels")?,
            sub_factor: uint(e, "subsampling_factor")?,
            mel: uint(e, "num_mel_bins")?,
            rope_theta: rope_theta(e)?,
            eps: float(e, "rms_norm_eps")? as f32,
        };
        // the graph this lane runs: what the transformers port fixes for v2
        want(
            e.get("hidden_act").and_then(Value::as_str) == Some("silu")
                && e.get("subsampling_act").and_then(Value::as_str) == Some("silu"),
            "encoder activations other than SiLU",
        )?;
        want(
            e.get("qk_norm").and_then(Value::as_bool) == Some(true)
                && e.get("attention_bias").and_then(Value::as_bool) == Some(false)
                && e.get("mlp_bias").and_then(Value::as_bool) == Some(true)
                && e.get("convolution_bias").and_then(Value::as_bool) == Some(true)
                && e.get("attention_output_bias").and_then(Value::as_bool) == Some(true),
            "encoder bias / q-k norm layout other than v2's",
        )?;
        want(
            (float(e, "feed_forward_residual_scale")? - 0.5).abs() < 1e-12,
            "feed-forward residual scale other than 0.5",
        )?;
        want(
            uint(e, "subsampling_conv_kernel_size")? == 3
                && uint(e, "subsampling_conv_stride")? == 2
                && encoder.sub_factor == 8
                && encoder.mel.is_multiple_of(8)
                && encoder.conv_kernel % 2 == 1,
            "subsampler other than three k3 / s2 stages over the mel",
        )?;

        let dd = uint(d, "hidden_size")?;
        let decoder = DecoderGeom {
            d: dd,
            layers: uint(d, "num_hidden_layers")?,
            heads: uint(d, "num_attention_heads")?,
            kv_heads: uint(d, "num_key_value_heads")?,
            head_dim: uint(d, "head_dim")?,
            ff: uint(d, "intermediate_size")?,
            vocab: uint(d, "vocab_size")?,
            max_positions: uint(d, "max_position_embeddings")?,
            rope_theta: rope_theta(d)?,
            eps: float(d, "rms_norm_eps")? as f32,
        };
        want(
            decoder.heads * decoder.head_dim == dd
                && decoder.kv_heads > 0
                && decoder.heads.is_multiple_of(decoder.kv_heads)
                && uint(d, "encoder_hidden_size")? == ed,
            "decoder attention layout",
        )?;
        want(
            d.get("hidden_act").and_then(Value::as_str) == Some("silu")
                && d.get("attention_bias").and_then(Value::as_bool) == Some(false)
                && d.get("mlp_bias").and_then(Value::as_bool) == Some(false),
            "decoder activation / bias layout other than v2's",
        )?;
        want(
            c.get("tie_word_embeddings").and_then(Value::as_bool) == Some(true)
                && uint(&c, "vocab_size")? == decoder.vocab,
            "untied or mismatched vocabulary",
        )?;

        let dil: Vec<usize> = h
            .get("word_boundary_dilations")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("word_boundary_dilations missing"))?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("word_boundary_dilations not integers"))?;
        let heads = HeadsGeom {
            timestamp_layer: uint(h, "word_timestamp_layer")?,
            boundary_layer: uint(h, "word_boundary_layer")?,
            ctc_vocab: uint(h, "vocab_size")?,
            hidden: uint(h, "hidden_size")?,
            kernel: uint(h, "kernel_size")?,
            dilations: dil,
        };
        // the boundary head's blocks: `hidden_act`, the config class's
        // default "gelu" (the exact form) when the file leaves it out
        want(
            h.get("hidden_act")
                .and_then(Value::as_str)
                .unwrap_or("gelu")
                == "gelu",
            "word boundary head activation other than the exact GELU",
        )?;
        want(
            heads.timestamp_layer < encoder.layers
                && heads.boundary_layer < encoder.layers
                && heads.kernel % 2 == 1
                && !heads.dilations.is_empty(),
            "alignment heads outside the encoder",
        )?;

        let p = read_json(dir, "processor_config.json")?;
        let fe = p
            .get("feature_extractor")
            .ok_or_else(|| bad("processor feature_extractor missing"))?;
        let sr = uint(fe, "sampling_rate")?;
        let clip = float(fe, "max_audio_clip_s")?;
        let overlap = float(fe, "overlap_chunk_second")?;
        let front = FrontEnd {
            sample_rate: sr,
            n_fft: uint(fe, "n_fft")?,
            win: uint(fe, "win_length")?,
            hop: uint(fe, "hop_length")?,
            preemphasis: float(fe, "preemphasis")? as f32,
            dither: float(fe, "dither")? as f32,
            chunk: ((clip * sr as f64).round() as usize).max(1),
            context: ((overlap * sr as f64).round() as usize).max(1),
            fast: ((clip - overlap).max(0.0) * sr as f64) as usize,
            energy_window: fe
                .get("min_energy_window_samples")
                .and_then(Value::as_u64)
                .unwrap_or(1600) as usize,
        };
        want(
            front.sample_rate == 16000
                && front.n_fft == 512
                && front.win == 400
                && front.hop == 160
                && uint(fe, "feature_size")? == encoder.mel,
            "front end other than the 16 kHz 512 / 400 / 160 log-mel",
        )?;
        want(
            uint(&p, "subsampling_factor")? == encoder.sub_factor,
            "processor subsampling factor disagrees with the encoder",
        )?;
        let words = WordBoundary {
            window_frames: uint(&p, "word_boundary_window_frames")?,
            penalty: float(&p, "word_boundary_penalty")?,
            min_duration: uint(&p, "word_boundary_min_duration_frames")?,
        };

        // the prompt: `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
        // <|{transcript_mode}|> <|{language}|>`, nothing else
        let tmpl: Vec<&str> = p
            .get("prompt_template")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("prompt_template missing"))?
            .iter()
            .map(|x| x.as_str().unwrap_or(""))
            .collect();
        want(
            tmpl == PROMPT_TEMPLATE,
            "prompt template other than v2's six tokens",
        )?;
        let slots = p
            .get("prompt_slots")
            .ok_or_else(|| bad("prompt_slots missing"))?;
        let strings = |v: Option<&Value>| -> Vec<String> {
            v.and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default()
        };
        let lang = slots
            .get("language")
            .ok_or_else(|| bad("language slot missing"))?;
        let mode = slots
            .get("transcript_mode")
            .ok_or_else(|| bad("transcript_mode slot missing"))?;
        let languages = strings(lang.get("values"));
        let modes = strings(mode.get("values"));
        let auto_language = lang
            .get("auto")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("language slot has no auto value"))?
            .to_owned();
        let default_mode = mode
            .get("default")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("transcript_mode slot has no default"))?
            .to_owned();
        want(
            !languages.is_empty() && modes.contains(&default_mode),
            "empty prompt slots",
        )?;

        let g = read_json(dir, "generation_config.json")?;
        let eos = uint(&c, "eos_token_id")? as u32;
        let decoder_start = uint(&c, "decoder_start_token_id")? as u32;
        want(
            uint(&g, "eos_token_id")? as u32 == eos
                && uint(&g, "decoder_start_token_id")? as u32 == decoder_start,
            "generation_config disagrees with config",
        )?;
        Ok(Self {
            encoder,
            decoder,
            heads,
            front,
            words,
            eos,
            pad: uint(&c, "pad_token_id")? as u32,
            decoder_start,
            max_length: uint(&g, "max_length")?,
            languages,
            modes,
            auto_language,
            default_mode,
        })
    }

    /// The decoder prompt's tokens for `language` (None = detect) and
    /// `mode`, as strings the tokenizer resolves; refuses what the
    /// checkpoint's slots do not list.
    pub fn prompt_tokens(&self, language: Option<&str>, mode: &str) -> Result<[String; 6], String> {
        if let Some(l) = language
            && !self.languages.iter().any(|x| x == l)
        {
            return Err(format!(
                "language `{l}` is not one this model transcribes ({})",
                self.languages.join(", ")
            ));
        }
        if !self.modes.iter().any(|x| x == mode) {
            return Err(format!(
                "transcript_mode `{mode}` is not one of {}",
                self.modes.join(", ")
            ));
        }
        let lang = language.unwrap_or(&self.auto_language);
        Ok([
            "\u{2581}".to_owned(),
            "<|startofcontext|>".to_owned(),
            "<|startoftranscript|>".to_owned(),
            "<|pnc|>".to_owned(),
            format!("<|{mode}|>"),
            format!("<|{lang}|>"),
        ])
    }

    /// Encoder rows of a chunk of `samples` samples: its valid mel frames
    /// (`samples / hop`, the centered STFT's last frame being padding) through
    /// three `(L - 1) / 2 + 1` stages.
    pub fn encoder_rows(&self, samples: usize) -> usize {
        let mut l = samples / self.front.hop;
        for _ in 0..3 {
            l = l.saturating_sub(1) / 2 + 1;
        }
        if samples / self.front.hop == 0 { 0 } else { l }
    }

    /// The chunks long audio is transcribed in, as sample ranges: the
    /// processor's `_split_audio_chunks_energy` (each cut at the start of the
    /// quietest `energy_window` in the last `context` samples of a
    /// `chunk`-long span; audio of at most `fast` samples is one chunk).
    ///
    /// The window energies are summed in f64 where the reference reduces in
    /// f32; the two pick different windows only on a near tie of two
    /// distinct energies (digital silence ties exactly in both, and both then
    /// keep the first).
    pub fn chunks(&self, pcm: &[f32]) -> Vec<std::ops::Range<usize>> {
        let f = &self.front;
        let total = pcm.len();
        if total <= f.fast || total <= f.chunk {
            return std::iter::once(0..total).collect();
        }
        let mut out = Vec::new();
        let mut idx = 0usize;
        while idx < total {
            if idx + f.chunk >= total {
                out.push(idx..total);
                break;
            }
            let start = idx.max((idx + f.chunk).saturating_sub(f.context));
            let end = (idx + f.chunk).min(total);
            let split = if end <= start {
                idx + f.chunk
            } else {
                quietest(pcm, start, end, f.energy_window)
            };
            let split = split.min(total).max(idx + 1);
            out.push(idx..split);
            idx = split;
        }
        out.retain(|r| r.end > r.start);
        out
    }
}

/// The processor's prompt template, slot names unfilled.
pub const PROMPT_TEMPLATE: [&str; 6] = [
    "\u{2581}",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|{transcript_mode}|>",
    "<|{language}|>",
];

/// `_find_split_point_energy`: the start of the window of `w` samples with
/// the least RMS in `pcm[start..end]`, stepping `w`; the midpoint when the
/// span holds no whole window plus one.
fn quietest(pcm: &[f32], start: usize, end: usize, w: usize) -> usize {
    let n = end - start;
    if n <= w {
        return (start + end) / 2;
    }
    let mut best = f64::INFINITY;
    let mut at = start;
    let mut i = 0usize;
    while i < n - w {
        let s: f64 = pcm[start + i..start + i + w]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let e = (s / w as f64).sqrt();
        if e < best {
            best = e;
            at = start + i;
        }
        i += w;
    }
    at
}

/// Languages written without spaces between words: their chunk texts join
/// with nothing between them, and their words are timed token by token.
pub const NO_SPACE: [&str; 2] = ["ja", "zh"];

/// Whether most letters of `text` are Chinese characters or kana - the
/// processor's guess for a transcript decoded with language detection, which
/// does not say what it heard (`_is_chinese_or_japanese_script`).
pub fn mostly_cjk(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for c in text.chars() {
        if !c.is_alphabetic() {
            continue;
        }
        letters += 1;
        let u = c as u32;
        if (0x4E00..=0x9FFF).contains(&u)
            || (0x3400..=0x4DBF).contains(&u)
            || (0x20000..=0x2A6DF).contains(&u)
            || (0x2A700..=0x2B73F).contains(&u)
            || (0x2B740..=0x2B81F).contains(&u)
            || (0x2B820..=0x2CEAF).contains(&u)
            || (0xF900..=0xFAFF).contains(&u)
            || (0x2F800..=0x2FA1F).contains(&u)
            || (0x3040..=0x30FF).contains(&u)
            || (0x31F0..=0x31FF).contains(&u)
            || (0xFF66..=0xFF9F).contains(&u)
        {
            cjk += 1;
        }
    }
    2 * cjk > letters
}

/// Whether a transcript in `language` (None = detected) is written without
/// spaces: the processor's rule for joining chunks and timing words.
pub fn no_space(language: Option<&str>, text: &str) -> bool {
    match language {
        Some(l) => NO_SPACE.contains(&l),
        None => mostly_cjk(text),
    }
}

/// One text from the chunk texts of an audio, as the processor's `decode`
/// joins them: the non-empty texts trimmed, with one space between them, or
/// none for a language written without spaces.
pub fn join_chunks<S: AsRef<str>>(texts: &[S], language: Option<&str>) -> String {
    let parts: Vec<&str> = texts
        .iter()
        .map(|t| t.as_ref().trim())
        .filter(|t| !t.is_empty())
        .collect();
    let unspaced = parts.concat();
    if no_space(language, &unspaced) {
        unspaced
    } else {
        parts.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> Option<std::path::PathBuf> {
        let d = std::path::PathBuf::from(std::env::var("COHERE_ASR_DIR").ok()?);
        d.join("config.json").is_file().then_some(d)
    }

    #[test]
    fn geometry_of_the_2b() {
        let Some(d) = dir() else { return };
        let c = CohereAsrConfig::from_dir(&d).unwrap();
        assert_eq!(c.encoder.layers % 24, 0);
        assert_eq!(c.decoder.vocab, 16384);
        assert_eq!(c.languages.len(), 14);
        assert_eq!(c.front.chunk, 560_000);
        assert_eq!(c.front.fast, 480_000);
        // 160320 samples: 1002 valid frames -> 501 -> 251 -> 126 rows
        assert_eq!(c.encoder_rows(160_320), 126);
        let p = c.prompt_tokens(Some("ar"), "clean").unwrap();
        assert_eq!(p[4], "<|clean|>");
        assert_eq!(p[5], "<|ar|>");
        assert_eq!(c.prompt_tokens(None, "verbatim").unwrap()[5], "<|unklang|>");
        assert!(c.prompt_tokens(Some("sv"), "verbatim").is_err());
    }

    #[test]
    fn join_follows_the_language() {
        assert_eq!(join_chunks(&[" a b ", "", "c"], Some("en")), "a b c");
        assert_eq!(join_chunks(&["日本", "語"], Some("ja")), "日本語");
        assert_eq!(join_chunks(&["日本", "語"], None), "日本語");
        assert_eq!(join_chunks(&["one", "two"], None), "one two");
    }

    #[test]
    fn short_audio_is_one_chunk() {
        let Some(d) = dir() else { return };
        let c = CohereAsrConfig::from_dir(&d).unwrap();
        let pcm = vec![0.1f32; 400_000];
        assert_eq!(c.chunks(&pcm), vec![0..400_000]);
        // 33 s: past the fast path, under one chunk - still one chunk
        let pcm = vec![0.1f32; 528_000];
        assert_eq!(c.chunks(&pcm), vec![0..528_000]);
    }

    #[test]
    fn long_audio_cuts_at_the_quiet_window() {
        let Some(d) = dir() else { return };
        let c = CohereAsrConfig::from_dir(&d).unwrap();
        // 50 s of tone with silence at 32.0 .. 32.2 s
        let mut pcm: Vec<f32> = (0..800_000)
            .map(|i| (i as f32 * 0.05).sin() * 0.3)
            .collect();
        for x in &mut pcm[512_000..515_200] {
            *x = 0.0;
        }
        let ch = c.chunks(&pcm);
        assert_eq!(ch.len(), 2);
        assert_eq!(ch[0], 0..512_000);
        assert_eq!(ch[1], 512_000..800_000);
    }
}
