//! Loading a model into a running engine, and the served-model handle the
//! routes use (engine + tokenizer + id + stop tokens).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use paddock_engine::encoder::Encoder;
use paddock_engine::generator::Generator;
use paddock_engine::service::Engine;
use paddock_engine::transcriber::Transcriber;
use paddock_models::mapped::MappedGguf;
use paddock_tokenizer::GgufTokenizer;

mod calib;
mod mistral5;
pub use calib::{CalibCache, calib_corpus, calib_rerank_corpus};
use mistral5::{load_mistral5_dir, load_mistral5_gguf};

/// Everything the completion routes need for one served model.
/// What speculation the LOAD actually wired - self-reported over the admin
/// surface so the manager's catalog-side prediction (describe_spec) defers
/// to the process that did the attaching. `heads` = the family drafts from
/// heads in the weights (qwen nextn, nemotron MTP); `drafter` = the attached
/// companion's file stem, which the manager maps back to its catalog label.
#[derive(Debug, Clone, Default)]
pub struct SpecReport {
    pub heads: bool,
    pub drafter: Option<String>,
}

/// Families whose speculative heads live in the weights file. Family-level
/// truth: a stripped export (nextn removed) would still claim heads here -
/// acceptable for a provenance badge, and the engine refuses spec rounds on
/// such a file anyway.
fn arch_has_infile_heads(arch: &str) -> bool {
    matches!(
        arch,
        "qwen35" | "qwen35moe" | "nemotron_h_moe" | "nemotron-h"
    )
}

/// Nemotron 3.5 Transcribe's tag tokens - `<spk:N>` speaker turns, `<ev:*>`
/// events, `<sty:*>` styles - read off the vocabulary (they sit among the
/// low added ids).
pub(crate) fn transcribe_tags(tok: &paddock_tokenizer::GgufTokenizer) -> Vec<String> {
    (0..1024u32)
        .filter_map(|id| tok.id_to_token(id))
        .filter(|t| ["<spk:", "<ev:", "<sty:"].iter().any(|p| t.starts_with(p)) && t.ends_with('>'))
        .collect()
}

pub struct ServingModel {
    pub id: String,
    /// speculation mechanisms this load wired (see [`SpecReport`])
    pub spec: SpecReport,
    /// `general.architecture` (or the HF `model_type`) - the checkpoint's own
    /// family name. `id` is the SERVED name and a user can rename it, so this
    /// is what anything keyed on family reads: today the elected sampling
    /// profile, which must not follow a renamed file.
    pub arch: String,
    /// Sampling this CHECKPOINT publishes in its own header, for the case
    /// `arch` cannot decide: granite 4.1 and 4.2 are both `granite` but only
    /// 4.2 publishes (temperature 1.0, top_p 0.95). Consulted only where the
    /// arch-keyed table has no row - see `paddock_models::sampling`.
    pub published_sampling: Option<paddock_models::sampling::Elected>,
    pub engine: crate::generation_residency::Handle,
    pub tokenizer: Arc<GgufTokenizer>,
    /// BOS to prepend, or None when the model's tokenizer says not to.
    pub bos: Option<u32>,
    /// tokens that end generation (eos + family-specific stops)
    pub stop_tokens: Vec<u32>,
    /// the model's Jinja chat template, if it ships one.
    pub chat_template: Option<String>,
    /// task tags that template expands (granite-vision's `<chart2csv>` and
    /// friends) - extracted once at load, empty for every other model. A
    /// client can't reach them without knowing they exist.
    pub task_tags: Vec<crate::chat_template::TaskTag>,
    /// The template renders a `system` turn past the opening run in place
    /// itself (Kolibri's), so such turns reach it as they are instead of the
    /// `<system-reminder>` fold - probed once at load,
    /// `chat_template::renders_late_system`.
    pub late_system_native: bool,
    /// Qwen4's chat protocol: prompts are built by the native encoder
    /// (`chat_template::qwen4`) instead of a render of the checkpoint's
    /// compatibility template. Keyed on the tokenizer's identity - the
    /// GGUF's `qwen4` pre-tokenizer, the HF config's `qwen4_moe` - because
    /// Qwen3.8's template writes the same effort line.
    pub qwen4_chat: bool,
    /// Mistral 5's chat protocol, encoded natively
    /// (`chat_template::mistral5`): the release ships no template.
    pub mistral5_chat: bool,
    /// The template renders image parts inside tool replies (probed at load,
    /// `chat_template::renders_tool_images`) - with a vision tower, a picture a
    /// tool returned reaches the model; otherwise it becomes a text note.
    pub tool_images: bool,
    /// The template closes prior reasoning with its own newline (probed at
    /// load, `chat_template::reasoning_close_newline`) - echoed reasoning
    /// loses one trailing newline before it renders.
    pub reasoning_close_nl: bool,
    /// which assistant-output syntax to parse (tool calls, reasoning)
    pub dialect: crate::parsers::Dialect,
    /// what reasoning control this checkpoint's own template implements -
    /// measured from it at load (`crate::reasoning::probe`), because neither
    /// `arch` nor `dialect` can tell Qwen3.8's three-rung ladder apart from
    /// Qwen3.6's on/off switch: they report the same value for both.
    pub reasoning: crate::reasoning::ReasoningCaps,
    /// an mmproj was loaded - image content parts are accepted
    pub supports_vision: bool,
    /// the operator switched the tower off (`vision = false` / `--no-mmproj`),
    /// so an image request is refused naming the switch, not a missing file
    pub vision_off: bool,
    /// an AUDIO mmproj was loaded - /v1/audio/transcriptions serves
    pub supports_audio: bool,
    /// which host frontend this model's audio goes through. Only meaningful
    /// when `supports_audio`; the two contracts share no geometry, so the
    /// wrong one produces a plausible-looking plane of the wrong width.
    pub audio_frontend: AudioFrontend,
    /// the token the chat template emits once per image (`<|image_pad|>`),
    /// where the vision embeddings get injected
    pub image_pad_id: Option<u32>,
    /// the token the chat template emits once per audio clip
    /// (`<|audio_pad|>` on Qwen3-ASR, `<|audio|>` on granite-speech), where
    /// the tower embeddings get spliced
    pub audio_pad_id: Option<u32>,
    /// Set when the served checkpoint's own chat template is written against a
    /// string content with the audio marker written into it (granite-speech,
    /// both variants), so the OpenAI wire's parts list has to be flattened
    /// before rendering. See `chat_template::inline_audio_content`.
    pub audio_inline_marker: Option<String>,
    /// Special tokens that are CONTENT markup a request writes on purpose,
    /// not control tokens: Nemotron 3.5 Transcribe's speaker, event and style
    /// tags. The card's speaker-attribution instruction names `<spk:0>` ...
    /// `<spk:3>` in the user text and the reference tokenizes them as the
    /// tag tokens, so the content shield lets them through.
    pub content_tags: Vec<String>,
    /// This checkpoint can be INSTRUCTED to emit word end times in its
    /// transcript (granite-speech-plus).
    ///
    /// Not a property of the frontend - the two granite-speech siblings share
    /// their mel geometry exactly and differ only in what they were trained to
    /// answer. So it rides as its own flag, and the transcription handler
    /// refuses `word` granularity by name on the sibling that cannot, rather
    /// than sending an instruction that would come back as a plain transcript
    /// with no tags in it.
    pub audio_word_times: bool,
    /// The deepseek2-ocr family is serving: the `ocr` request object, the
    /// canonical prompt vocabulary, the sliding-ngram sampling default and
    /// the grounding-region parse all key off this (see `crate::deepseek_ocr`).
    pub ocr: bool,
    /// ...and it is Unlimited-OCR-2 (SR-SWA): `ocr` stays set, with the
    /// one-instruction vocabulary, the `<PAGE>`-marked prompt and the in-engine
    /// page-count guard (see `crate::deepseek_ocr::resolve`).
    pub unlimited_ocr2: bool,
    /// The paddleocr family is serving: its `ocr` request object maps modes
    /// to the checkpoint's six task prompts (see `crate::paddle_ocr`).
    pub paddleocr: bool,
    /// A LightOnOCR-3 checkpoint is serving on the qwen35 graph: its `ocr`
    /// request object (plain / grounding), its trained page size and its own
    /// sampling row all key off this (see `crate::lighton_ocr`). Read off the
    /// file's identity, because the arch string is Qwen's.
    pub lightonocr: bool,
    /// Nemotron 3.5 Parse is serving: its `ocr` object (document / layout),
    /// the one-page turn rewrite and the block parse (`crate::nemotron_parse`).
    pub nemotron_parse: bool,
    /// This model only reads documents (deepseek2-ocr, paddleocr, LightOnOCR-3): its decoder
    /// was trained to transcribe pages, and a text-only prompt is
    /// out-of-distribution - it free-runs transcription-vocabulary noise to
    /// the token cap (observed live). The chat surfaces refuse
    /// text-only requests on it, and /v1/models advertises the flag so a
    /// client can gate its composer instead of discovering this by burning
    /// tokens. Broader than `ocr` (which keys deepseek's request object).
    pub document_parser: bool,
    /// PaddleOCR-VL's layout companion (PP-DocLayoutV3), when it is
    /// installed beside the weights: it serves `ocr.mode = "document"`, the
    /// checkpoint's own region pipeline (`crate::paddle_layout`).
    pub layout: Option<paddock_engine::doclayout::LayoutService>,
    /// per-id byte table for constrained decoding, built on first use
    vocab_cache: std::sync::OnceLock<Arc<crate::constrained::VocabBytes>>,
}

pub use crate::audio_frontend::AudioFrontend;

impl ServingModel {
    /// The vocab byte table (lazy; ~1MB, a one-time full-vocab decode).
    pub fn vocab_bytes(&self) -> Arc<crate::constrained::VocabBytes> {
        self.vocab_cache
            .get_or_init(|| Arc::new(crate::constrained::VocabBytes::build(&self.tokenizer)))
            .clone()
    }

    /// The special-token strings a chat template may name (`bos_token`,
    /// `eos_token`), read off the vocab by the file's own ids - see
    /// `chat_template::render_with_specials`. Absent ids bind an empty string,
    /// which is what minja renders for them too.
    pub fn template_specials(&self) -> Vec<(&'static str, String)> {
        let text = |id: Option<u32>| {
            id.and_then(|i| self.tokenizer.id_to_token(i))
                .unwrap_or_default()
        };
        vec![
            ("bos_token", text(self.tokenizer.bos_id)),
            ("eos_token", text(self.tokenizer.eos_id)),
        ]
    }

    /// The shield for one chat request's content (`paddock_tokenizer::Shield`):
    /// control-token strings the client sent inside messages or tools render
    /// as text, not as turn markers. None for the document parsers, whose
    /// published prompts put `<image>` and grounding tokens in the request
    /// text on purpose. The media placeholders a model card writes inside
    /// text (`<|audio|>` on granite-speech, the image/audio pads) pass
    /// through: a stray one still meets the media-count checks downstream.
    pub fn content_shield(&self) -> Option<paddock_tokenizer::Shield<'_>> {
        // the Qwen4 encoder encodes message data as plain text itself
        if self.document_parser || self.qwen4_chat || self.mistral5_chat {
            return None;
        }
        let pads: Vec<String> = [self.image_pad_id, self.audio_pad_id]
            .into_iter()
            .flatten()
            .filter_map(|id| self.tokenizer.id_to_token(id))
            .chain(self.audio_inline_marker.clone())
            .chain(self.content_tags.iter().cloned())
            .collect();
        let exempt: Vec<&str> = pads.iter().map(String::as_str).collect();
        self.tokenizer.shield(&exempt)
    }

    /// A chat request's prompt and how it encodes: the Qwen4 encoder's
    /// segments where the checkpoint speaks that protocol, else the template
    /// render with its shielded ranges.
    pub(crate) fn render_chat(
        &self,
        shield: Option<&mut paddock_tokenizer::Shield<'_>>,
        template: &str,
        messages: &mut [serde_json::Value],
        tools: Option<&[serde_json::Value]>,
        kwargs: Option<&serde_json::Value>,
    ) -> Result<(String, crate::chat::PromptEncoding), String> {
        if self.qwen4_chat {
            let c = crate::chat_template::qwen4::controls(kwargs)?;
            let r = crate::chat_template::qwen4::encode(messages, tools, c)?;
            return Ok((r.text, crate::chat::PromptEncoding::Segments(r.segments)));
        }
        if self.mistral5_chat {
            let c = crate::chat_template::mistral5::controls(kwargs)?;
            let r = crate::chat_template::mistral5::encode(messages, tools, &c)?;
            return Ok((r.text, crate::chat::PromptEncoding::Segments(r.segments)));
        }
        let (prompt, shielded) = crate::chat_template::render_shielded(
            shield,
            template,
            messages,
            tools,
            kwargs,
            &self.template_specials(),
        )?;
        Ok((prompt, crate::chat::PromptEncoding::Shielded(shielded)))
    }

    /// The request's template kwargs with this checkpoint's own defaults
    /// filled in under the caller's: the family table, plus LightOnOCR-3's
    /// thinking-off - its template thinks whenever `enable_thinking` is
    /// defined true, and the renderer defines it true for everyone else.
    pub fn template_defaults(
        &self,
        kwargs: Option<serde_json::Value>,
    ) -> Option<serde_json::Value> {
        if !self.lightonocr {
            return crate::chat_template::family_defaults(&self.arch, kwargs);
        }
        let mut kwargs = kwargs.unwrap_or_else(|| serde_json::json!({}));
        if let Some(object) = kwargs.as_object_mut() {
            object.entry("enable_thinking").or_insert(false.into());
        }
        Some(kwargs)
    }

    /// The `ocr` capability object of the document-parser family serving
    /// here - also the test for whether the `ocr` request object is served.
    pub fn ocr_caps(&self) -> Option<serde_json::Value> {
        if self.ocr {
            Some(crate::deepseek_ocr::caps_json(self.unlimited_ocr2))
        } else if self.paddleocr {
            Some(crate::paddle_ocr::caps_json(self.layout.is_some()))
        } else if self.lightonocr {
            Some(crate::lighton_ocr::caps_json())
        } else if self.nemotron_parse {
            Some(crate::nemotron_parse::caps_json())
        } else {
            None
        }
    }

    /// An untouched request decodes greedy. The document parsers default to
    /// it because their checkpoints ship greedy generation configs - except
    /// LightOnOCR-3, whose authors sample at 0.2 (its elected row).
    pub fn greedy_default(&self) -> bool {
        self.document_parser && !self.lightonocr
    }

    /// Word times from Transcribe's CTC timestamp head - the same test the
    /// transcription handler serves `word` granularity by, so the
    /// advertisement and the endpoint cannot disagree.
    pub fn ctc_word_times(&self) -> bool {
        self.audio_frontend == AudioFrontend::Transcribe && self.engine.media_aligner().is_some()
    }

    /// What `/v1/audio/transcriptions` reads its `prompt` as, where that is
    /// pinned: Transcribe takes it as the card's context terms (names and
    /// jargon to spell right) - its task is fixed by the endpoint, and
    /// questions about a clip go to chat, which takes audio.
    pub fn transcription_prompt(&self) -> Option<&'static str> {
        (self.audio_frontend == AudioFrontend::Transcribe).then_some("context")
    }

    /// The key the elected-sampling table is read with: the arch, except for
    /// a fine-tune that keeps a base graph but publishes its own sampling.
    pub fn sampling_key(&self) -> &str {
        if self.lightonocr {
            paddock_models::sampling::LIGHTONOCR3
        } else if self.audio_frontend == AudioFrontend::Transcribe {
            paddock_models::sampling::TRANSCRIBE
        } else if self.qwen4_chat {
            paddock_models::sampling::QWEN4
        } else {
            &self.arch
        }
    }

    /// The page size this checkpoint was trained at, when it fixes one: PDF
    /// pages render to it and larger pictures are fitted down to it.
    pub fn page_edge(&self) -> Option<u32> {
        self.lightonocr.then_some(crate::lighton_ocr::PAGE_EDGE)
    }

    /// The long edge PDF pages render to, when the checkpoint fixes one. Only
    /// LightOnOCR-3 also FITS pictures to its edge ([`Self::page_edge`]):
    /// Nemotron 3.5 Parse resizes pictures itself with its processor's own
    /// filter, so only its PDFs are rendered to its height cap.
    pub fn pdf_edge(&self) -> Option<u32> {
        self.page_edge().or(self
            .nemotron_parse
            .then_some(crate::nemotron_parse::PDF_EDGE))
    }

    /// Decode a request's image parts for this model - the shared decode,
    /// with the checkpoint's own page fit when it has one.
    pub(crate) fn decode_images(
        &self,
        refs: Vec<crate::chat::ImageRef<'_>>,
    ) -> Result<Vec<crate::chat::RequestImage>, String> {
        crate::chat::decode_images(refs, self.engine.vision_budget(), self.page_edge())
    }

    /// Resolve the `ocr` request object and prompt vocabulary for whichever
    /// document parser is serving - one seam for all three API surfaces.
    /// `messages` is the normalized array the template renders, mutated when
    /// a canonical task string is injected. `kwargs` is the
    /// `chat_template_kwargs.ocr` channel, None where a surface has none
    /// (/v1/messages). A top-level `ocr` on any other model is a 400.
    /// The surfaces that do not serve PaddleOCR-VL's document pipeline
    /// (/v1/messages, /v1/responses) resolve here; chat completions through
    /// [`Self::resolve_ocr_on`].
    pub(crate) fn resolve_ocr(
        &self,
        top: Option<&serde_json::Value>,
        kwargs: Option<&serde_json::Value>,
        messages: &mut [serde_json::Value],
        images: &[crate::chat::RequestImage],
    ) -> Result<Option<crate::deepseek_ocr::OcrResolved>, String> {
        self.resolve_ocr_on(top, kwargs, messages, images, false)
    }

    /// [`Self::resolve_ocr`] on a surface that may serve the document
    /// pipeline (`document_surface`: /v1/chat/completions does).
    pub(crate) fn resolve_ocr_on(
        &self,
        top: Option<&serde_json::Value>,
        kwargs: Option<&serde_json::Value>,
        messages: &mut [serde_json::Value],
        images: &[crate::chat::RequestImage],
        document_surface: bool,
    ) -> Result<Option<crate::deepseek_ocr::OcrResolved>, String> {
        if top.is_some() && self.ocr_caps().is_none() {
            return Err("the `ocr` request object is only served by document-parser models".into());
        }
        if self.ocr {
            let opts = crate::deepseek_ocr::OcrOpts::from_request(top, kwargs)?;
            let sizes: Vec<(usize, usize)> =
                images.iter().map(crate::chat::RequestImage::size).collect();
            let max_tiles = self
                .engine
                .vision_budget()
                .map_or(0, |b| (b.max_pixels / (640 * 640)) as usize);
            crate::deepseek_ocr::resolve(messages, opts, &sizes, max_tiles, self.unlimited_ocr2)
        } else if self.paddleocr {
            let mode = crate::paddle_ocr::opts_from_request(top, kwargs)?;
            let document = if self.layout.is_none() {
                Err("no layout model (PP-DocLayoutV3) is installed beside this model")
            } else if !document_surface {
                Err("the document pipeline is served on /v1/chat/completions")
            } else {
                Ok(())
            };
            crate::paddle_ocr::resolve(messages, mode, images.len(), document)
        } else if self.nemotron_parse {
            let mode = crate::nemotron_parse::opts_from_request(top, kwargs)?;
            crate::nemotron_parse::resolve(messages, mode, images.len())
        } else if self.lightonocr {
            let mode = crate::lighton_ocr::opts_from_request(top, kwargs)?;
            crate::lighton_ocr::resolve(messages, mode, images.len())
        } else {
            Ok(None)
        }
    }
}

/// An encoder-only served model (Qwen3 dense): serves `/v1/embeddings` and
/// `/v1/rerank`, not the generative chat/completion routes.
pub struct EmbedModel {
    pub id: String,
    pub encoder: Encoder,
    pub tokenizer: Arc<GgufTokenizer>,
    /// EOS to append so last-token pooling reads it (add_eos convention).
    pub eos: Option<u32>,
    /// reranker yes/no relevance tokens (present when the vocab has them).
    pub yes_id: Option<u32>,
    pub no_id: Option<u32>,
    /// whether the GGUF names itself a reranker (diagnostics / model list).
    pub is_reranker: bool,
    /// EmbeddingGemma 2 uses BOS+EOS, mean pooling and MRL, not Qwen's
    /// last-token retrieval contract. Never infer this from the serving id.
    pub embedding_gemma2: bool,
    /// Effective per-sequence context, including special/task/media tokens.
    pub max_input_tokens: usize,
    /// EmbeddingGemma 2 with its mmproj attached: the soft-token budget a
    /// picture resizes to (None = text only). The runner sizes each
    /// picture's placeholder run from it before the encoder sees the job.
    pub image_budget: Option<usize>,
    /// EmbeddingGemma 2 with its audio tower built: `input_audio` parts.
    pub audio: bool,
    /// Nemotron 3.5 Embed / Rerank: the checkpoint's template contract
    /// (`crate::nemotron_embed`), pictures included.
    pub nemotron: Option<crate::nemotron_embed::Family>,
    /// The encoder's memory counters, so `/api/stats` has an `engine`
    /// block on an embedding/rerank runner too. Only the memory rows are
    /// filled - an encoder emits no tokens, so tok/s and phase are
    /// honestly zero. Before an encoder lane published
    /// `"engine": null` and the Studio's memory breakdown was blank.
    pub metrics: Arc<paddock_engine::metrics::EngineMetrics>,
}

impl EmbedModel {
    /// Whether `/v1/rerank` works: a yes/no judge's two tokens, or a score head.
    pub fn reranks(&self) -> bool {
        (self.yes_id.is_some() && self.no_id.is_some())
            || self
                .nemotron
                .as_ref()
                .is_some_and(|f| f.kind() == paddock_models::nemotron_embed::Kind::Rerank)
    }

    /// Whether `/v1/embeddings` works (a score-head reranker pools no vector).
    pub fn embeds(&self) -> bool {
        self.nemotron
            .as_ref()
            .is_none_or(|f| f.kind() == paddock_models::nemotron_embed::Kind::Embed)
    }

    /// Whether inputs may carry pictures.
    pub fn takes_images(&self) -> bool {
        self.image_budget.is_some() || self.nemotron.as_ref().is_some_and(|f| f.pictures)
    }
}

/// A speech-to-text served model (the whisper family): serves
/// `/v1/audio/transcriptions` only. Whisper is an encoder-DECODER - it has
/// no text prompt to page and no continuous batch to join, so it rides its
/// own thread seam rather than the generative `Engine`, the same way the
/// embeddings encoder does.
pub struct AsrModel {
    pub residency_budget: Option<u64>,
    /// Only advertise the teacher-forced alignment pass when this backend implements it.
    pub word_times: bool,
    pub id: String,
    pub transcriber: crate::asr_residency::Handle,
    pub tokenizer: Arc<GgufTokenizer>,
    /// decoder position budget - the served cap on one window's tokens
    pub max_tokens: usize,
    /// the checkpoint's timestamp-token geometry, read once at load: what
    /// turns an emitted `<|2.48|>` into 2.48 s of the clip
    pub time_scale: paddock_engine::gpu_model::whisper::TimeScale,
    /// The bare language codes this checkpoint declares, from its own
    /// `lang_to_id` map. Three jobs, and none of them can be done
    /// from a baked list: it validates `language`/`languages[]` so a code the
    /// model has never heard of is a 400 rather than a decode that fails
    /// mid-flight, it is published on `/v1/models` so a client offers exactly
    /// the languages that exist here, and it bounds the transcript's own
    /// language check to what this model could have written.
    pub languages: Vec<String>,
    /// Memory counters for `/api/stats` - see `EmbedModel::metrics`.
    pub metrics: Arc<paddock_engine::metrics::EngineMetrics>,
}

impl AsrModel {
    pub fn timestamp_granularities(&self) -> serde_json::Value {
        if self.word_times {
            serde_json::json!(["segment", "word"])
        } else {
            serde_json::json!(["segment"])
        }
    }
}

/// The forced-alignment served model (Qwen3-ForcedAligner):
/// serves `/v1/audio/alignments` only. Like the embeddings encoder it is a
/// single-forward lane on its own thread seam - audio + transcript in, word
/// times out, no decode loop.
pub struct AlignModel {
    pub id: String,
    pub aligner: paddock_engine::align::Aligner,
    pub tokenizer: Arc<GgufTokenizer>,
    pub audio_start: u32,
    pub audio_pad: u32,
    pub audio_end: u32,
    pub timestamp: u32,
    /// milliseconds per predicted time-bin class (80 on the 0.6B)
    pub segment_ms: f32,
    /// the packing ceiling - audio rows + word tokens + timestamp slots
    pub max_ctx: usize,
    pub mel_policy: paddock_engine::audio::MelPolicy,
    /// Effective backend clip ceiling, no greater than bin count × bin width.
    pub max_clip_s: f32,
}

/// The checkpoint DIRECTORY a safetensors shard belongs to: `path` is a
/// `.safetensors` file whose directory holds the export's `config.json` (or a
/// Splash `manifest.json`). None for a directory, a GGUF, or a safetensors
/// file that is not part of a checkpoint.
///
/// The manager's spawn path hands a directory checkpoint's entry-point FILE -
/// shard 1 of a sharded export - exactly as it hands every GGUF, and every
/// safetensors-primary lane loads the directory. A shard passed on as-is fell
/// through to the GGUF loader ("not a GGUF file (bad magic)"), so Flash-Next's
/// and Nemotron's NVFP4 exports could not be started from the Studio at all.
/// `aligner_dir` below already resolved its own case this way; this does it
/// once, before the id and the arch are read, for every lane.
pub fn checkpoint_dir_of_shard(path: &Path) -> Option<std::path::PathBuf> {
    if path.is_dir() || !path.extension().is_some_and(|x| x == "safetensors") {
        return None;
    }
    let dir = path.parent()?;
    (dir.join("config.json").is_file() || dir.join("manifest.json").is_file())
        .then(|| dir.to_path_buf())
}

/// The forced-aligner checkpoint DIRECTORY for `path`, if it is one - the
/// first (and so far only) safetensors-primary route: a dir whose config.json
/// names `Qwen3ASRForTokenClassification`. Accepts either the directory
/// itself (hand-written configs) or a `.safetensors` file inside it - the
/// manager's spawn path hands the artifact's entry-point FILE, same as every
/// GGUF model, and resolving to the parent here keeps that path uniform
/// instead of teaching the spawner about directory models.
pub fn aligner_dir(path: &Path) -> Option<std::path::PathBuf> {
    let dir = if path.is_dir() {
        path
    } else if path.extension().is_some_and(|x| x == "safetensors") {
        path.parent()?
    } else {
        return None;
    };
    paddock_models::safetensors::AlignerConfig::read(&dir.join("config.json"))
        .ok()
        .map(|_| dir.to_path_buf())
}

/// The dense-prediction served model (tic-forestry-v1: DINOv3 + a multi-scale
/// decoder): serves `/v1/segmentations` only. Chips in, rasters out - no
/// tokenizer, no context, no sampling, so the handle is the engine seam and
/// the checkpoint's own description of its input and output.
pub struct SegmentModel {
    pub id: String,
    pub segmenter: paddock_engine::segment::Segmenter,
}

/// The dense-prediction checkpoint directory for `path`, if it is one: a dir
/// whose config.json names this family. Same contract as [`aligner_dir`] -
/// the directory itself, or the `.safetensors` entry-point file the manager's
/// spawn path hands every model.
pub fn segment_dir(path: &Path) -> Option<std::path::PathBuf> {
    let dir = if path.is_dir() {
        path
    } else if path.extension().is_some_and(|x| x == "safetensors") {
        path.parent()?
    } else {
        return None;
    };
    paddock_models::dinov3::Dinov3SegConfig::is_ours(dir).then(|| dir.to_path_buf())
}

/// Load a dense-prediction model from its checkpoint directory. CUDA only.
/// `max_batch` is the chips one forward pass takes - the width requests are
/// coalesced (and short passes padded) to, and what sizes the resident
/// workspace. It is capped at the engine's elected width: the runner's
/// server-wide default of 32 is a decode-slot count, and here it would buy
/// under 2% of throughput for 1.6 GB and a slower lone chip.
pub fn load_segmenter(
    id: String,
    dir: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_batch: usize,
    vram_budget: Option<u64>,
) -> Result<SegmentModel, ServeError> {
    if device != "cuda" {
        return Err(ServeError::Engine(format!(
            "dense-prediction models need cuda (got {device:?})"
        )));
    }
    // parse here first so a malformed config is an Open error naming the
    // directory, not an opaque engine-thread string
    paddock_models::dinov3::Dinov3SegConfig::read(dir)
        .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
    let pack = pack.map(Path::to_path_buf);
    let dir_owned = dir.to_path_buf();
    let segmenter = paddock_engine::segment::Segmenter::spawn(move || {
        let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
            .map_err(|e| e.to_string())?;
        note_device_cc(&exec);
        // the cap is the die's: the pass width this card measured fastest at
        let max_batch = max_batch.clamp(
            1,
            paddock_engine::gpu_model::dinov3::max_pass_width(exec.compute_capability()),
        );
        if let Some(b) = vram_budget {
            exec.set_vram_budget(b);
        }
        paddock_engine::gpu_model::dinov3::GpuDinov3Seg::load_dir(
            Arc::new(exec),
            &dir_owned,
            max_batch,
        )
        .map_err(|e| e.to_string())
    })
    .map_err(ServeError::Engine)?;
    Ok(SegmentModel { id, segmenter })
}

/// The promptable-segmentation served model (Meta's SAM 3): serves
/// `/v1/masks` only - a picture and a prompt in, every instance's mask out.
/// The tokenizer lives here, on the request side, as it does for every text
/// model; the engine thread takes token ids.
pub struct MaskModel {
    pub id: String,
    pub masker: paddock_engine::masks::Masker,
    pub tokenizer: Arc<paddock_tokenizer::sam3::Sam3Tokenizer>,
}

/// The SAM 3 checkpoint directory for `path`, if it is one: `facebook/sam3`
/// or `facebook/sam3.1` as downloaded (their config.json names
/// `Sam3VideoModel`). The directory, or its weights file - SAM 3's
/// `model.safetensors`, SAM 3.1's `sam3.1_multiplex.pt` (the manager's spawn
/// path hands the entry file).
pub fn sam3_dir(path: &Path) -> Option<std::path::PathBuf> {
    let dir = if path.is_dir() {
        path
    } else if path
        .extension()
        .is_some_and(|x| x == "safetensors" || x == "pt")
    {
        path.parent()?
    } else {
        return None;
    };
    paddock_models::sam3::Sam3VisionConfig::is_ours(dir).then(|| dir.to_path_buf())
}

/// The largest picture `/v1/masks` takes, in pixels: 24 MP covers a phone
/// camera's full frame and sizes the resident staging and mask planes
/// (about 100 MB together).
pub const SAM3_MAX_PIXELS: usize = 24_000_000;

/// Exemplar boxes one prompt may carry.
pub const SAM3_MAX_BOXES: usize = 16;

/// Load SAM 3 from its checkpoint directory. CUDA only.
pub fn load_masker(
    id: String,
    dir: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    vram_budget: Option<u64>,
) -> Result<MaskModel, ServeError> {
    if device != "cuda" {
        return Err(ServeError::Engine(format!(
            "SAM 3 needs cuda (got {device:?})"
        )));
    }
    paddock_models::sam3::Sam3VisionConfig::read(dir)
        .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
    let tokenizer = paddock_tokenizer::sam3::Sam3Tokenizer::from_file(&dir.join("tokenizer.json"))
        .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
    let pack = pack.map(Path::to_path_buf);
    let dir_owned = dir.to_path_buf();
    let masker = paddock_engine::masks::Masker::spawn(move || {
        let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
            .map_err(|e| e.to_string())?;
        note_device_cc(&exec);
        if let Some(b) = vram_budget {
            exec.set_vram_budget(b);
        }
        paddock_engine::gpu_model::sam3::GpuSam3::load_dir(
            Arc::new(exec),
            &dir_owned,
            SAM3_MAX_PIXELS,
            SAM3_MAX_BOXES,
        )
        .map_err(|e| e.to_string())
    })
    .map_err(ServeError::Engine)?;
    Ok(MaskModel {
        id,
        masker,
        tokenizer: Arc::new(tokenizer),
    })
}

/// The Clef checkpoint directory for `path`, if it is one: the joint schema
/// head's two files beside a sharded Qwen3.5 backbone. The directory, or any
/// `.safetensors` / index file inside it (the manager's spawn path hands a
/// checkpoint directory's first file).
pub fn clef_dir(path: &Path) -> Option<std::path::PathBuf> {
    let dir = if path.is_dir() {
        path
    } else if path
        .extension()
        .is_some_and(|x| x == "safetensors" || x == "json")
    {
        path.parent()?
    } else {
        return None;
    };
    paddock_models::clef::ClefConfig::is_clef_dir(dir).then(|| dir.to_path_buf())
}

/// Where a Clef is read from: the official checkpoint directory (BF16
/// shards + the joint head's files), or a GGUF (ggml-org's conversions) with
/// its vision companion when there is one.
pub enum ClefSource {
    Dir(std::path::PathBuf),
    Gguf {
        path: std::path::PathBuf,
        companion: Option<std::path::PathBuf>,
    },
}

/// The vision companion beside a Clef GGUF, if one is there: a
/// `.safetensors` file in the GGUF's folder whose header carries a Clef
/// config (`paddock_models::clef::COMPANION_CONFIG`) - the layout catalog
/// pulls produce. Whether it belongs to THIS GGUF is checked at load.
pub fn clef_companion_beside(gguf: &Path) -> Option<std::path::PathBuf> {
    let dir = gguf.parent()?;
    let mut found: Vec<_> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .filter(|p| {
            paddock_models::safetensors::SafetensorsFile::open(p).is_ok_and(|f| {
                f.metadata
                    .contains_key(paddock_models::clef::COMPANION_CONFIG)
            })
        })
        .collect();
    found.sort();
    (found.len() == 1).then(|| found.remove(0))
}

/// Load a Clef on its own decision thread. Native CUDA or Metal (the
/// checkpoint directory or GGUF); both use the identical tokenizer, request
/// batching and SystemOne contract.
pub fn load_clef(
    id: String,
    src: ClefSource,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    vram_budget: Option<u64>,
) -> Result<crate::systemone::clef::ClefModel, ServeError> {
    use crate::systemone::clef::{ClefModel, encode::ClefTok};
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if device == "metal" {
        let (tok, path) = match &src {
            ClefSource::Dir(dir) => (
                ClefTok::load(dir).map_err(|e| ServeError::Open(dir.clone(), e))?,
                dir.clone(),
            ),
            ClefSource::Gguf { path, .. } => {
                let g = MappedGguf::open(path)
                    .map_err(|e| ServeError::Open(path.clone(), e.to_string()))?;
                (
                    ClefTok::from_gguf(g.gguf()).map_err(|e| ServeError::Open(path.clone(), e))?,
                    path.clone(),
                )
            }
        };
        let companion = match &src {
            ClefSource::Gguf { companion, .. } => companion.clone(),
            _ => None,
        };
        let cfg = match &src {
            ClefSource::Dir(dir) => paddock_models::clef::ClefConfig::read(dir),
            ClefSource::Gguf { path, .. } => {
                let g = MappedGguf::open(path)
                    .map_err(|e| ServeError::Open(path.clone(), e.to_string()))?;
                let meta = companion
                    .as_ref()
                    .map(|p| {
                        paddock_models::safetensors::SafetensorsFile::open(p).map(|f| f.metadata)
                    })
                    .transpose()
                    .map_err(|e| ServeError::Engine(e.to_string()))?;
                paddock_models::clef::ClefConfig::from_gguf(g.gguf(), meta.as_ref())
            }
        }
        .map_err(ServeError::Engine)?;
        let vision = cfg
            .vision
            .as_ref()
            .map(|(v, ip)| crate::systemone::clef::ClefVision {
                pad: v.image_token,
                min_pixels: ip.min_pixels,
                max_pixels: ip.max_pixels,
            });
        let decider = paddock_engine::clef_decision::ClefDecider::spawn(move || {
            let mut model =
                paddock_metal::Clef::load_with_companion(&path, companion.as_deref(), vram_budget)
                    .map_err(|e| e.to_string())?;
            let ids: Vec<u32> = (1..=24).collect();
            let q = paddock_engine::clef_decision::ClefQuestion {
                qtype: 1,
                span: (4, 8),
                options: vec![(10, 14), (16, 20)],
            };
            model
                .forward(&[paddock_engine::clef_decision::ClefRequest {
                    ids: &ids,
                    questions: std::slice::from_ref(&q),
                    images: &[],
                }])
                .map_err(|e| format!("Clef Metal warm-up: {e}"))?;
            if let Some(v) = vision {
                let mut ids = ids;
                ids.extend(std::iter::repeat_n(v.pad, 64));
                let image = paddock_engine::clef_decision::ClefImage {
                    rgb: vec![128; 64 * 48 * 3],
                    width: 64,
                    height: 48,
                    resized: (256, 256),
                    row: 24,
                };
                model
                    .forward(&[paddock_engine::clef_decision::ClefRequest {
                        ids: &ids,
                        questions: std::slice::from_ref(&q),
                        images: std::slice::from_ref(&image),
                    }])
                    .map_err(|e| format!("Clef Metal image warm-up: {e}"))?;
            }
            Ok(model)
        })
        .map_err(ServeError::Engine)?;
        return Ok(ClefModel::new(id, decider, tok, vision));
    }
    if device != "cuda" {
        return Err(ServeError::Engine(format!(
            "Clef needs CUDA or a macOS build with Metal enabled (got {device:?})"
        )));
    }
    let (tok, cfg) = match &src {
        ClefSource::Dir(dir) => (
            ClefTok::load(dir).map_err(|e| ServeError::Open(dir.to_path_buf(), e))?,
            paddock_models::clef::ClefConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?,
        ),
        ClefSource::Gguf { path, companion } => {
            let open = |e: String| ServeError::Open(path.to_path_buf(), e);
            let g = MappedGguf::open(path).map_err(|e| open(e.to_string()))?;
            let meta = match companion {
                Some(c) => Some(
                    paddock_models::safetensors::SafetensorsFile::open(c)
                        .map_err(|e| ServeError::Open(c.to_path_buf(), e.to_string()))?
                        .metadata,
                ),
                None => None,
            };
            (
                ClefTok::from_gguf(g.gguf()).map_err(open)?,
                paddock_models::clef::ClefConfig::from_gguf(g.gguf(), meta.as_ref())
                    .map_err(open)?,
            )
        }
    };
    let vision = cfg
        .vision
        .as_ref()
        .map(|(v, ip)| crate::systemone::clef::ClefVision {
            pad: v.image_token,
            min_pixels: ip.min_pixels,
            max_pixels: ip.max_pixels,
        });
    let pack = pack.map(Path::to_path_buf);
    let decider = paddock_engine::clef_decision::ClefDecider::spawn(move || {
        let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
            .map_err(|e| e.to_string())?;
        note_device_cc(&exec);
        if let Some(b) = vram_budget {
            exec.set_vram_budget(b);
        }
        let exec = Arc::new(exec);
        let mut m = match &src {
            ClefSource::Dir(dir) => paddock_engine::gpu_model::clef::GpuClef::load(exec, dir),
            ClefSource::Gguf { path, companion } => {
                paddock_engine::gpu_model::clef::GpuClef::load_gguf(
                    exec,
                    path,
                    companion.as_deref(),
                )
            }
        }
        .map_err(|e| format!("clef: {e}"))?;
        // one small pass before the first request: every kernel's first
        // launch pays its module load, which belongs to startup
        let ids: Vec<u32> = (1..=24).collect();
        let q = paddock_engine::clef_decision::ClefQuestion {
            qtype: 1,
            span: (4, 8),
            options: vec![(10, 14), (16, 20)],
        };
        m.forward(&[paddock_engine::clef_decision::ClefRequest {
            ids: &ids,
            questions: std::slice::from_ref(&q),
            images: &[],
        }])
        .map_err(|e| format!("clef warm-up: {e}"))?;
        // and the image lane's, with a small gray picture (resized up to
        // 256 x 256: 64 tokens)
        if let Some(pad) = vision.filter(|_| m.has_vision()).map(|v| v.pad) {
            let mut ids: Vec<u32> = (1..=24).collect();
            ids.extend(std::iter::repeat_n(pad, 64));
            let im = paddock_engine::clef_decision::ClefImage {
                rgb: vec![128; 48 * 64 * 3],
                width: 64,
                height: 48,
                resized: (256, 256),
                row: 24,
            };
            m.forward(&[paddock_engine::clef_decision::ClefRequest {
                ids: &ids,
                questions: std::slice::from_ref(&q),
                images: std::slice::from_ref(&im),
            }])
            .map_err(|e| format!("clef image warm-up: {e}"))?;
        }
        Ok(m)
    })
    .map_err(ServeError::Engine)?;
    Ok(ClefModel::new(id, decider, tok, vision))
}

/// The decision-model (Laya) bundle directory for `path`, if it is one: its
/// root holds a checkpoint (`rl_agent_config.json` + `encoder/` +
/// `model.safetensors`). The directory, or the root `model.safetensors` the
/// manager's spawn path hands every model.
pub fn laya_dir(path: &Path) -> Option<std::path::PathBuf> {
    let dir = if path.is_dir() {
        path
    } else if path.extension().is_some_and(|x| x == "safetensors") {
        path.parent()?
    } else {
        return None;
    };
    paddock_models::laya::LayaBundle::is_ours(dir).then(|| dir.to_path_buf())
}

/// Tokens one decision pass packs, and questions (sequences) - the resident
/// workspace's shape. A question is one sequence of at most 1024 tokens, so
/// sixteen thousand rows is sixteen long questions or a hundred short ones a
/// pass - wide enough to fill the GEMMs, ~0.3 GB of workspace on the English
/// checkpoint's planes.
const LAYA_PASS_TOKENS: usize = 16_384;
const LAYA_PASS_SEQUENCES: usize = 512;

/// Load a Laya bundle: every checkpoint it holds on one engine thread, one
/// shared workspace, a tokenizer per checkpoint. Native CUDA or Metal.
pub fn load_laya(
    id: String,
    dir: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    vram_budget: Option<u64>,
) -> Result<crate::systemone::laya::LayaModel, ServeError> {
    use crate::systemone::laya::{LayaModel, sequence::LayaTok};
    use paddock_engine::gpu_model::laya::{GpuLaya, LayaWorkspace};
    if !matches!(device, "cuda" | "metal") {
        return Err(ServeError::Engine(format!(
            "decision models need cuda or metal (got {device:?})"
        )));
    }
    let bundle = paddock_models::laya::LayaBundle::read(dir)
        .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
    let mut toks = Vec::new();
    for (c, cfg) in &bundle.checkpoints {
        let t = LayaTok::load(cfg).map_err(|e| ServeError::Open(cfg.dir.clone(), e))?;
        let clamped = cfg.clamped_temperatures();
        if !clamped.is_empty() {
            tracing::warn!(
                checkpoint = c.name(),
                entries = ?clamped,
                "laya: shipped temperatures outside [0.5, 5] are applied clamped - confidence \
                 from those buckets is uncalibrated"
            );
        }
        toks.push((*c, Arc::new(t)));
    }
    if device == "metal" {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let path = dir.to_path_buf();
            let decider = paddock_engine::decision::Decider::spawn_backend(move || {
                paddock_metal::Laya::load(&path, vram_budget).map_err(|e| e.to_string())
            })
            .map_err(ServeError::Engine)?;
            return Ok(LayaModel::new(id, decider, toks));
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        return Err(ServeError::Engine("this build has no Metal backend".into()));
    }
    let pack = pack.map(Path::to_path_buf);
    let decider = paddock_engine::decision::Decider::spawn(move || {
        let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
            .map_err(|e| e.to_string())?;
        note_device_cc(&exec);
        if let Some(b) = vram_budget {
            exec.set_vram_budget(b);
        }
        let exec = Arc::new(exec);
        let mut models = Vec::with_capacity(bundle.checkpoints.len());
        for (c, cfg) in &bundle.checkpoints {
            let m = GpuLaya::load(Arc::clone(&exec), cfg)
                .map_err(|e| format!("laya {}: {e}", c.name()))?;
            models.push((*c, m));
        }
        let (d, wide) = models
            .iter()
            .map(|(_, m)| m.plane_dims())
            .fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let ws_bytes = LayaWorkspace::bytes_for(d, wide, LAYA_PASS_TOKENS, LAYA_PASS_SEQUENCES);
        exec.vram_load_gate(ws_bytes, "laya workspace")?;
        let mut ws = LayaWorkspace::new(&exec, d, wide, LAYA_PASS_TOKENS, LAYA_PASS_SEQUENCES)
            .map_err(|e| e.to_string())?;
        // One tiny pass per checkpoint before the first request: the first
        // launch of each kernel pays its module load (the first live read
        // measured 56 ms against ~4 ms warm), and that belongs to startup.
        for (c, m) in &models {
            let ids = [1u32, 2, 3, 4, 5, 6];
            let seq = paddock_engine::gpu_model::laya::LayaSeq {
                ids: &ids,
                markers: &[2, 4],
                qtype: paddock_models::laya::QTYPE_CHOICE,
            };
            m.forward(&mut ws, std::slice::from_ref(&seq))
                .map_err(|e| format!("laya {} warm-up: {e}", c.name()))?;
        }
        Ok((models, ws))
    })
    .map_err(ServeError::Engine)?;
    Ok(LayaModel::new(id, decider, toks))
}

/// The image-generation served model (Qwen-Image): serves `/v1/images/*`
/// only. Three files - the DiT GGUF, the Qwen3-VL text-encoder GGUF and the
/// VAE safetensors - behind one engine thread; the tokenizer is the text
/// encoder's, applied to the model's raw prompt template here.
pub struct ImageModel {
    pub id: String,
    pub service: paddock_engine::image::ImageService,
    pub tokenizer: Arc<GgufTokenizer>,
    /// The tokenizer's `<|image_pad|>` id - the slot a reference picture's
    /// tokens fill in the editing template. None when the tokenizer has no
    /// such control token, in which case editing is refused by name.
    pub image_pad_id: Option<u32>,
    /// Memory counters for `/api/stats` - see `EmbedModel::metrics`.
    pub metrics: Arc<paddock_engine::metrics::EngineMetrics>,
}

/// The text encoder's prompt window, pictures included: the OpenAI images
/// API caps a prompt at 32k characters, which this tokenizer keeps well
/// under 8k tokens, and a 1024^2 reference is 1024 tokens more.
pub const IMAGE_TEXT_CTX: usize = 8192;

/// Is `path` an image-generation DiT GGUF? The unsloth conversion carries no
/// metadata at all, so this is decided by tensor names, not an arch string.
pub fn is_image_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|x| x == "gguf")
        && MappedGguf::open(path)
            .is_ok_and(|m| paddock_engine::gpu_model::qwen_image::is_dit_gguf(&m))
}

/// A self-contained MLX diffusion directory, never a causal language model.
pub fn image_mlx_dir(path: &Path) -> Option<std::path::PathBuf> {
    let root = if path.is_dir() {
        path
    } else if path.file_name()?.to_str()? == "model_index.json" && path.is_file() {
        path.parent()?
    } else {
        return None;
    };
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("transformer/config.json")).ok()?).ok()?;
    (v["_class_name"] == "QwenImage21Transformer2DModel" && v["mlx_format"] == true)
        .then(|| root.to_path_buf())
}

#[cfg(test)]
mod checkpoint_shard_tests {
    use super::*;

    /// The manager hands shard 1 of a directory checkpoint; the runner must
    /// load the directory - and must leave every other kind of path alone.
    #[test]
    fn a_checkpoint_shard_resolves_to_its_directory() {
        let root = std::env::temp_dir().join(format!("paddock-shard-{}", uuid::Uuid::new_v4()));
        let ckpt = root.join("Some-Export-NVFP4");
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::write(ckpt.join("config.json"), b"{}").unwrap();
        let shard = ckpt.join("model-00001-of-00036.safetensors");
        std::fs::write(&shard, b"").unwrap();
        assert_eq!(checkpoint_dir_of_shard(&shard), Some(ckpt.clone()));
        // the directory itself is already what the lanes load
        assert_eq!(checkpoint_dir_of_shard(&ckpt), None);
        // a GGUF is never re-pointed
        let gguf = ckpt.join("model.gguf");
        std::fs::write(&gguf, b"").unwrap();
        assert_eq!(checkpoint_dir_of_shard(&gguf), None);
        // a safetensors file outside a checkpoint (no config.json beside it)
        let loose = root.join("adapter.safetensors");
        std::fs::write(&loose, b"").unwrap();
        assert_eq!(checkpoint_dir_of_shard(&loose), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod image_mlx_tests {
    use super::*;
    #[test]
    fn diffusion_directory_and_catalog_entry_route_without_claiming_causal_models() {
        let root =
            std::env::temp_dir().join(format!("paddock-image-route-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        let config = root.join("transformer/config.json");
        std::fs::write(
            &config,
            br#"{"_class_name":"QwenImage21Transformer2DModel","mlx_format":true}"#,
        )
        .unwrap();
        assert_eq!(image_mlx_dir(&root), Some(root.clone()));
        assert_eq!(image_mlx_dir(&root.join("model_index.json")), None);
        std::fs::write(root.join("model_index.json"), b"{}").unwrap();
        assert_eq!(
            image_mlx_dir(&root.join("model_index.json")),
            Some(root.clone())
        );
        std::fs::write(root.join("unrelated.json"), b"{}").unwrap();
        assert_eq!(image_mlx_dir(&root.join("unrelated.json")), None);
        std::fs::write(
            &config,
            br#"{"_class_name":"QwenForCausalLM","mlx_format":true}"#,
        )
        .unwrap();
        assert_eq!(image_mlx_dir(&root), None);
        std::fs::write(
            &config,
            br#"{"_class_name":"QwenImage21Transformer2DModel","mlx_format":false}"#,
        )
        .unwrap();
        assert_eq!(image_mlx_dir(&root), None);
        std::fs::remove_dir_all(root).unwrap();
    }
}

pub fn load_image_mlx(
    id: String,
    root: &Path,
    device: &str,
    budget: Option<u64>,
) -> Result<ImageModel, ServeError> {
    if device != "metal" {
        return Err(ServeError::Engine("Qwen-Image MLX requires Metal".into()));
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    {
        let tokenizer = Arc::new(
            GgufTokenizer::from_hf_dir(&root.join("processor"))
                .map_err(|e| ServeError::Tokenizer(e.to_string()))?,
        );
        let image_pad_id = tokenizer
            .encode("<|image_pad|>")
            .ok()
            .filter(|ids| ids.len() == 1)
            .map(|ids| ids[0]);
        if image_pad_id.is_none() {
            return Err(ServeError::Tokenizer(
                "Qwen-Image editing requires an image_pad control token".into(),
            ));
        }
        let root = root.to_path_buf();
        let service = paddock_engine::image::ImageService::spawn(move || {
            paddock_metal::QwenImage::load_mlx(&root, IMAGE_TEXT_CTX, budget)
                .map_err(|e| e.to_string())
        })
        .map_err(ServeError::Engine)?;
        Ok(ImageModel {
            id,
            service,
            tokenizer,
            image_pad_id,
            metrics: Arc::new(paddock_engine::metrics::EngineMetrics::default()),
        })
    }
    #[cfg(not(all(target_os = "macos", feature = "metal")))]
    {
        let _ = (id, root, budget);
        Err(ServeError::Engine(
            "this runner was built without Metal".into(),
        ))
    }
}

/// Load an image-generation model. `mmproj` (the Qwen3-VL vision
/// tower) wires the editing lane; without it the model makes pictures from
/// text alone and `/v1/images/edits` refuses by name.
#[allow(clippy::too_many_arguments)]
pub fn load_image(
    id: String,
    dit: &Path,
    text_encoder: &Path,
    vae: &Path,
    mmproj: Option<&Path>,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    vram_budget: Option<u64>,
) -> Result<ImageModel, ServeError> {
    if device != "cuda" && device != "metal" {
        return Err(ServeError::Engine(format!(
            "image-generation models need cuda or metal (got {device:?})"
        )));
    }
    for (what, p) in [("text encoder", text_encoder), ("VAE", vae)] {
        if !p.is_file() {
            return Err(ServeError::Open(
                p.to_path_buf(),
                format!("{what} file not found"),
            ));
        }
    }
    // the text encoder's tokenizer, checked here so a mispaired file is an
    // Open error naming it rather than an engine-thread string
    let te_map = MappedGguf::open(text_encoder)
        .map_err(|e| ServeError::Open(text_encoder.to_path_buf(), e.to_string()))?;
    if te_map.gguf().architecture() != Some("qwen3vl") {
        return Err(ServeError::Open(
            text_encoder.to_path_buf(),
            format!(
                "not a Qwen3-VL text encoder (architecture {:?})",
                te_map.gguf().architecture()
            ),
        ));
    }
    let tokenizer = Arc::new(
        GgufTokenizer::from_gguf(te_map.gguf())
            .map_err(|e| ServeError::Tokenizer(e.to_string()))?,
    );
    drop(te_map);
    // the editing template's image slot: one control token, or the lane is
    // off - a multi-token spelling could not be expanded into a grid
    let image_pad_id = tokenizer
        .encode("<|image_pad|>")
        .ok()
        .filter(|ids| ids.len() == 1)
        .map(|ids| ids[0]);
    if let Some(p) = mmproj
        && !p.is_file()
    {
        return Err(ServeError::Open(
            p.to_path_buf(),
            "vision tower (mmproj) file not found".into(),
        ));
    }
    let metrics = Arc::new(paddock_engine::metrics::EngineMetrics::default());
    let pack = pack.map(Path::to_path_buf);
    let (dit, te, vae) = (
        dit.to_path_buf(),
        text_encoder.to_path_buf(),
        vae.to_path_buf(),
    );
    let mmproj = mmproj.map(Path::to_path_buf);
    let service = if device == "metal" {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            paddock_engine::image::ImageService::spawn(move || {
                paddock_metal::QwenImage::load_with_vision(
                    &dit,
                    &te,
                    &vae,
                    mmproj.as_deref(),
                    IMAGE_TEXT_CTX,
                    vram_budget,
                )
                .map_err(|e| e.to_string())
            })
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            return Err(ServeError::Engine(
                "this runner was built without Metal".into(),
            ));
        }
    } else {
        paddock_engine::image::ImageService::spawn(move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
                .map_err(|e| e.to_string())?;
            note_device_cc(&exec);
            if let Some(b) = vram_budget {
                exec.set_vram_budget(b);
            }
            // the prompt budget: the OpenAI images API caps a prompt at 32k
            // characters, which this tokenizer keeps well under 8k tokens
            paddock_engine::gpu_model::qwen_image::QwenImage::load(
                Arc::new(exec),
                &dit,
                &te,
                &vae,
                mmproj.as_deref(),
                IMAGE_TEXT_CTX,
            )
            .map_err(|e| e.to_string())
        })
    }
    .map_err(ServeError::Engine)?;
    Ok(ImageModel {
        id,
        service,
        tokenizer,
        image_pad_id,
        metrics,
    })
}

/// True for architectures Paddock serves as SPEECH-TO-TEXT models - the
/// server routes these to `/v1/audio/transcriptions` and nothing else.
pub fn is_asr_arch(arch: &str) -> bool {
    arch == "whisper"
}

/// True for architectures Paddock serves as ENCODERS (embeddings/rerank),
/// not as generators - the server routes these to `/v1/embeddings` + rerank.
///
/// Arch `qwen3` is ambiguous: bare, it is the Qwen3-Embedding/Reranker
/// encoder; paired with an AUDIO mmproj it is the Qwen3-ASR generative
/// family. The caller disambiguates with [`mmproj_is_audio`].
pub fn is_encoder_arch(arch: &str) -> bool {
    matches!(arch, "qwen3" | "gemma-embedding2")
}

/// Whether the checkpoint folder ships Qwen4's picture tower: the visual
/// tensors in its shard index and the processor file the tower's pixel
/// budget comes from. The official release names it `model.visual.*`; the
/// MLX conversion (MLX-VLM's sanitize) `model.vision_tower.*`.
fn qwen4_checkpoint_tower(dir: &Path) -> bool {
    dir.join("preprocessor_config.json").is_file()
        && std::fs::read_to_string(dir.join("model.safetensors.index.json")).is_ok_and(|s| {
            s.contains("\"model.visual.patch_embed.proj.weight\"")
                || s.contains("\"model.vision_tower.patch_embed.proj.weight\"")
        })
}

/// True when the companion mmproj GGUF carries an audio tower
/// (`clip.has_audio_encoder`) - the discriminator that routes arch `qwen3`
/// to the ASR generative family instead of the embeddings encoder.
/// Gemma 4 12B's (encoder-free) mmproj with its audio half: `gemma4ua`
/// beside the `gemma4uv` picture embedder in one file.
pub fn mmproj_is_gemma4_unified_audio(path: &Path) -> bool {
    MappedGguf::open(path).is_ok_and(|m| {
        matches!(
            m.gguf().metadata.get("clip.audio.projector_type"),
            Some(paddock_models::gguf::Value::Str(s)) if s == "gemma4ua"
        )
    })
}

pub fn mmproj_is_audio(path: &Path) -> bool {
    MappedGguf::open(path).is_ok_and(|m| {
        matches!(
            m.gguf().metadata.get("clip.has_audio_encoder"),
            Some(paddock_models::gguf::Value::Bool(true))
        )
    })
}

/// Load a dense Qwen3 retrieval model through the shared encoder scheduler.
pub fn load_embedder(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    vram_budget: Option<u64>,
) -> Result<EmbedModel, ServeError> {
    let map =
        MappedGguf::open(path).map_err(|e| ServeError::Open(path.to_path_buf(), e.to_string()))?;
    let arch = map
        .gguf()
        .architecture()
        .ok_or(ServeError::NoArch)?
        .to_owned();
    if arch == "gemma-embedding2" {
        return crate::embedding_gemma2::load(
            id,
            path,
            device,
            gpu,
            pack,
            max_ctx,
            vram_budget,
            None,
        );
    }
    if !matches!(device, "cuda" | "metal") {
        return Err(ServeError::Engine(format!(
            "{arch} encoder needs cuda or metal (got {device:?})"
        )));
    }
    let tokenizer =
        GgufTokenizer::from_gguf(map.gguf()).map_err(|e| ServeError::Tokenizer(e.to_string()))?;
    let eos = tokenizer.eos_id;
    let yes_id = tokenizer.token_to_id("yes");
    let no_id = tokenizer.token_to_id("no");
    let is_reranker = map
        .gguf()
        .metadata
        .get("general.basename")
        .and_then(|v| match v {
            // case-insensitive: real GGUFs ship "Qwen3-Reranker-..."
            paddock_models::gguf::Value::Str(s) => Some(s.to_lowercase().contains("rerank")),
            _ => None,
        })
        .unwrap_or(false);
    let tokenizer = Arc::new(tokenizer);

    let pack = pack.map(Path::to_path_buf);
    let path = path.to_path_buf();
    let metrics = Arc::new(paddock_engine::metrics::EngineMetrics::default());
    let encoder = if device == "metal" {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            if gpu != 0 || pack.is_some() {
                return Err(ServeError::Engine("Metal encoder uses the system Apple GPU and native kernels; CUDA ordinal/pack is not applicable".into()));
            }
            Encoder::spawn(move || paddock_metal::Qwen3Encoder::load(&path, max_ctx, vram_budget).map_err(|e|e.to_string()), Some(Arc::clone(&metrics)))
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        { return Err(ServeError::Engine("this runner has no native Metal encoder".into())); }
    } else { Encoder::spawn(
        move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
                .map_err(|e| e.to_string())?;
            note_device_cc(&exec);
            if let Some(b) = vram_budget {
                exec.set_vram_budget(b);
            }
            let exec = Arc::new(exec);
            let map = MappedGguf::open(&path).map_err(|e| e.to_string())?;
            paddock_engine::gpu_model::qwen3::GpuQwen3::load(exec, &map, max_ctx)
                .map_err(|e| e.to_string())
        },
        Some(Arc::clone(&metrics)),
    ) }
    .map_err(ServeError::Engine)?;

    Ok(EmbedModel {
        id,
        encoder,
        tokenizer,
        eos,
        yes_id,
        no_id,
        is_reranker,
        embedding_gemma2: false,
        max_input_tokens: max_ctx,
        image_budget: None,
        audio: false,
        nemotron: None,
        metrics,
    })
}

/// Load the forced aligner from its HF checkpoint directory. Native CUDA or Metal.
/// Special ids are looked up by literal token text in the checkpoint's own
/// tokenizer.json and CROSS-CHECKED against config.json's stamped ids - a
/// drifted pair means the packing would silently address the wrong rows.
pub fn load_aligner(
    id: String,
    dir: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    vram_budget: Option<u64>,
) -> Result<AlignModel, ServeError> {
    if !matches!(device, "cuda" | "metal") {
        return Err(ServeError::Engine(format!(
            "forced aligner needs cuda or metal (got {device:?})"
        )));
    }
    let cfg = paddock_models::safetensors::AlignerConfig::read(&dir.join("config.json"))
        .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
    // Same constructor as the nemotron HF-dir lane; the aligner ignores the
    // generative-contract fields and looks its special ids up by literal
    // token text below.
    let tokenizer =
        GgufTokenizer::from_hf_dir(dir).map_err(|e| ServeError::Tokenizer(e.to_string()))?;
    let need = |t: &str| {
        tokenizer
            .token_to_id(t)
            .ok_or_else(|| ServeError::Tokenizer(format!("aligner vocab is missing {t}")))
    };
    let audio_start = need("<|audio_start|>")?;
    let audio_pad = need("<|audio_pad|>")?;
    let audio_end = need("<|audio_end|>")?;
    let timestamp = need("<timestamp>")?;
    if audio_pad != cfg.audio_token_id || timestamp != cfg.timestamp_token_id {
        return Err(ServeError::Tokenizer(format!(
            "aligner id drift: tokenizer says pad {audio_pad}/ts {timestamp}, config stamps {}/{}",
            cfg.audio_token_id, cfg.timestamp_token_id
        )));
    }
    let max_clip_s = cfg.n_labels as f32 * cfg.segment_ms / 1000.0;
    let max_clip_s = if device == "metal" {
        max_clip_s.min(120.)
    } else {
        max_clip_s
    };
    if device == "metal" && (audio_start != 151669 || audio_end != 151670) {
        return Err(ServeError::Tokenizer(
            "Metal aligner audio boundary token drift".into(),
        ));
    }

    let pack = pack.map(Path::to_path_buf);
    let dir_owned = dir.to_path_buf();
    let aligner = if device == "metal" {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            if gpu != 0 || pack.is_some() {
                return Err(ServeError::Engine(
                    "Metal aligner requires the default Apple GPU and no CUDA pack".into(),
                ));
            }
            paddock_engine::align::Aligner::spawn(move || {
                paddock_metal::Qwen3Aligner::load(&dir_owned, max_ctx, vram_budget)
                    .map_err(|e| e.to_string())
            })
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            return Err(ServeError::Engine(
                "Metal alignment requires a macOS Metal runner".into(),
            ));
        }
    } else {
        paddock_engine::align::Aligner::spawn(move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
                .map_err(|e| e.to_string())?;
            note_device_cc(&exec);
            if let Some(b) = vram_budget {
                exec.set_vram_budget(b);
            }
            paddock_engine::gpu_model::qwen3_asr::GpuQwen3Asr::load_aligner(
                Arc::new(exec),
                &dir_owned,
                max_ctx,
            )
            .map(|(m, _meta)| m)
            .map_err(|e| e.to_string())
        })
    }
    .map_err(ServeError::Engine)?;

    Ok(AlignModel {
        id,
        aligner,
        tokenizer: Arc::new(tokenizer),
        audio_start,
        audio_pad,
        audio_end,
        timestamp,
        segment_ms: cfg.segment_ms,
        max_ctx,
        mel_policy: if device == "metal" {
            paddock_engine::audio::MelPolicy::Qwen3Aligner
        } else {
            paddock_engine::audio::MelPolicy::Qwen3Asr
        },
        max_clip_s,
    })
}

/// Load a speech-to-text model (the whisper family). CUDA only.
///
/// `max_ctx` narrows the decoder's own learned position table (448 rows
/// trained); the runner's default serve context is far larger and simply
/// caps there - see the loader, which says so out loud rather than
/// refusing to serve.
#[allow(clippy::too_many_arguments)]
/// --kv-cache-dtype (config-normalized into this env var by lib.rs). Both
/// directions are explicit: f16 is the way back to the exact class for the
/// families that default to fp8 - every generative family since 2026-10-04
/// (KV8) except paddleocr-vl, deepseek-ocr and qwen3-asr, whose loaders say
/// why they stay f16 - and fp8_e4m3 is the opt-in for those three. Saying
/// nothing leaves each family on its own default.
/// The compute capability this runner serves on, so the fp8-KV gate below can
/// reach it without threading a device handle through eleven family arms.
///
/// A process singleton because a runner is one: one model, one device
/// (manager-runner doc §3). Zero means "not recorded yet", and an unrecorded
/// device never gates - guessing would be worse than the status quo.
static DEVICE_CC: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Called by every executor constructor, for the reason `make_exec` gives
/// about the VRAM budget: put it where a new family arm cannot forget it.
pub(crate) fn note_device_cc(exec: &paddock_engine::gpu::GpuExecutor) {
    let (major, minor) = exec.compute_capability();
    DEVICE_CC.store(major * 100 + minor, std::sync::atomic::Ordering::Relaxed);
}

fn device_cc() -> Option<(u32, u32)> {
    let v = DEVICE_CC.load(std::sync::atomic::Ordering::Relaxed);
    (v > 0).then_some((v / 100, v % 100))
}

fn apply_kv_dtype(set: impl FnOnce(paddock_engine::gpu::KvDtype)) {
    use paddock_engine::gpu::KvDtype;
    match std::env::var("PADDOCK_KV_CACHE_DTYPE").as_deref() {
        Ok("fp8_e4m3") => {
            // **fp8 KV needs sm_89.** e4m3 is a tensor-core format from Ada
            // onward; on Ampere there is no hardware for it and the cache
            // round-trip is wrong rather than merely lossy. Measured on this
            // A6000 (sm_86) with Qwen3.8-27B, temp 0, one variable changed:
            //
            //   f16 KV   -> "Paris"                     finish_reason: stop
            //   fp8 KV   -> invents a riddle nobody      finish_reason: length
            //               asked about, never closes
            //               its think block
            //
            // Nothing checked the device before (reporting
            // gibberish from a config that simply asked for fp8). The same
            // shape as the NVFP4 checkpoint gate in gpu/fp4.rs: a setting said
            // yes and nobody asked the hardware.
            //
            // Serve f16 rather than refuse to start - the model then works,
            // which is what the person wanted. Loud, because it is not what
            // they asked for and it DOUBLES the KV pool: a server that fit
            // under its budget on fp8 may now not, and that has to be
            // attributable to this line rather than a mystery.
            // The threshold itself lives in paddock_models::gpu_support beside
            // the support table, because the estimator and the Studio need the
            // same answer - the manager used to have no copy at all, so the
            // will-it-fit panel priced a width this runner then refused
            if let Some((major, minor)) = device_cc()
                && let Some(why) = paddock_models::gpu_support::fp8_kv_blocked((major, minor))
            {
                tracing::error!(
                    "kv cache: --kv-cache-dtype fp8_e4m3 asked for, but {why} (this GPU is \
                     sm_{major}{minor}). Serving f16 instead. The KV pool is twice the \
                     size it would have been - lower max_ctx or max_batch if the \
                     server no longer fits."
                );
                set(KvDtype::Fp16);
                return;
            }
            tracing::info!("kv cache: fp8-e4m3 (--kv-cache-dtype; halves KV bytes)");
            set(KvDtype::Fp8E4m3);
        }
        Ok("f16") => {
            tracing::info!("kv cache: f16 (--kv-cache-dtype; exact, doubles KV bytes)");
            set(KvDtype::Fp16);
        }
        // Nothing asked, so the FAMILY default stands: fp8 (KV8) for every
        // generative family but paddleocr-vl, deepseek-ocr and qwen3-asr
        // (each loader states its reason), whisper included in its own loader.
        //
        // This arm used to force the fp8 families back to f16 below sm_89,
        // under the blanket rule "fp8 KV on fp8 hardware, f16 on Ampere". That
        // rule rested on a mis-diagnosis: the garbage it was written for came
        // from the QK8/P8 e4m3-mma arms storing zeros, not from the
        // format - fp8 STORAGE is software-emulated and byte-exact on Ampere.
        // gpu_support::fp8_kv now answers yes on every die we serve, so the
        // guard below no longer fires and these defaults stand everywhere.
        //
        // Decided with the blast radius named: this changes
        // those four families on Ampere without anyone asking for it, and of
        // them only gemma4's fused KV writer is covered at fp8. whisper has its
        // own fp8 kernel gates; muse-glimmer and paddleocr-vl have neither, and
        // granite's writer is. The evidence, more importantly,
        // its limits.
        _ => {
            if let Some((major, minor)) = device_cc()
                && paddock_models::gpu_support::fp8_kv_blocked((major, minor)).is_some()
            {
                tracing::info!(
                    "kv cache: f16 (sm_{major}{minor} cannot store an fp8 KV cache, so \
                     any family default of fp8-e4m3 is overridden)"
                );
                set(KvDtype::Fp16);
            }
        }
    }
}

pub fn load_asr(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    vram_budget: Option<u64>,
) -> Result<AsrModel, ServeError> {
    let map = MappedGguf::open(path).map_err(|e| ServeError::Open(path.into(), e.to_string()))?;
    let tokenizer = Arc::new(
        GgufTokenizer::from_gguf(map.gguf()).map_err(|e| ServeError::Tokenizer(e.to_string()))?,
    );
    load_asr_reusing(
        id,
        path,
        device,
        gpu,
        pack,
        max_ctx,
        max_batch,
        vram_budget,
        tokenizer,
    )
}

/// GPU residency changes do not change tokenization. Keep the already validated
/// immutable CPU tokenizer instead of rebuilding its tables on every cold load.
pub(crate) fn load_asr_reusing(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    vram_budget: Option<u64>,
    tokenizer: Arc<GgufTokenizer>,
) -> Result<AsrModel, ServeError> {
    let _load_gate = crate::device_admission::load_lock(device, gpu).map_err(ServeError::Engine)?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if device == "metal" {
        return load_asr_metal(id, path, max_ctx, max_batch, vram_budget, tokenizer);
    }
    let map =
        MappedGguf::open(path).map_err(|e| ServeError::Open(path.to_path_buf(), e.to_string()))?;
    let arch = map
        .gguf()
        .architecture()
        .ok_or(ServeError::NoArch)?
        .to_owned();
    if device != "cuda" {
        return Err(ServeError::Engine(format!(
            "{arch} requires native CUDA or Metal (got {device:?})"
        )));
    }
    let pack = pack.map(Path::to_path_buf);
    let path = path.to_path_buf();
    // `max_batch` is the decode-slot count, and for whisper that is a real
    // VRAM decision rather than a queue depth: every slot holds its window's
    // cross-attention K/V for all 32 layers (~246 MiB at f16 on the large-v3
    // geometry). The scheduler runs one decode step across all live slots.
    let metrics = Arc::new(paddock_engine::metrics::EngineMetrics::default());
    let (transcriber, card) = Transcriber::spawn(
        move || {
            let exec = paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack.as_deref())
                .map_err(|e| e.to_string())?;
            note_device_cc(&exec);
            if let Some(b) = vram_budget {
                exec.set_vram_budget(b);
            }
            let exec = Arc::new(exec);
            let map = MappedGguf::open(&path).map_err(|e| e.to_string())?;
            let required = paddock_engine::gpu_model::whisper::GpuWhisper::residency_bytes(
                &map,
                max_ctx,
                max_batch.max(1),
            )?;
            exec.vram_load_gate(required, "Whisper serving envelope")?;
            // Source/staging RAM is needed even on a discrete GPU. On unified
            // CUDA devices the executor additionally gates against host memory.
            let host = paddock_engine::host_memory::sample()
                .ok_or("cannot read physical memory availability")?;
            paddock_engine::host_memory::check(
                map.total_len(),
                host.available.saturating_sub(1 << 30),
                None,
            )?;
            let mut m = paddock_engine::gpu_model::whisper::GpuWhisper::load(exec, &map, max_ctx)
                .map_err(|e| e.to_string())?;
            // Whisper's KV is unlike any other family's: the CROSS planes are a
            // full 1500-frame window per slot per layer, static for the decode
            // and never shorter, so at 32 slots a decode step reads ~7.9 GB per
            // token and that one kernel is ~27% of all GPU time. fp8-e4m3 is
            // the default (whisper/load.rs) and halves those bytes; f16, the
            // arbiter's own class, is there for callers who ask. Must run
            // before `prepare_batch` sizes
            // the pool - `set_kv_dtype` drops a pool sized for the other width.
            apply_kv_dtype(|d| m.set_kv_dtype(d));
            Ok(m)
        },
        max_batch.max(1),
        Some(Arc::clone(&metrics)),
    )
    .map_err(ServeError::Engine)?;

    // one window's output can never exceed the trained decoder context, and
    // the prompt takes four of those rows
    let max_tokens = max_ctx.min(448).saturating_sub(8).max(16);
    Ok(AsrModel {
        residency_budget: None,
        word_times: card.word_times,
        id,
        transcriber: crate::asr_residency::Handle::Loaded(transcriber),
        metrics,
        tokenizer,
        max_tokens,
        time_scale: card.time_scale,
        languages: card.languages,
    })
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn load_asr_metal(
    id: String,
    path: &Path,
    max_ctx: usize,
    max_batch: usize,
    budget: Option<u64>,
    tokenizer: Arc<GgufTokenizer>,
) -> Result<AsrModel, ServeError> {
    let metrics = Arc::new(paddock_engine::metrics::EngineMetrics::default());
    let path = path.to_owned();
    let (transcriber, card) = Transcriber::spawn(
        move || {
            paddock_metal::Whisper::load_for_batch(&path, max_ctx, budget, max_batch)
                .map_err(|e| e.to_string())
        },
        max_batch,
        Some(Arc::clone(&metrics)),
    )
    .map_err(ServeError::Engine)?;
    Ok(AsrModel {
        residency_budget: None,
        id,
        transcriber: crate::asr_residency::Handle::Loaded(transcriber),
        tokenizer,
        metrics,
        word_times: card.word_times,
        max_tokens: max_ctx.min(448).saturating_sub(8).max(16),
        time_scale: card.time_scale,
        languages: card.languages,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("cannot open model {0}: {1}")]
    Open(PathBuf, String),
    #[error(
        "unsupported architecture {0:?} for serving (supported: gpt-oss, qwen35, qwen35moe, gemma4, laguna, granite)"
    )]
    UnsupportedArch(String),
    #[error("model has no architecture metadata")]
    NoArch,
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("engine startup: {0}")]
    Engine(String),
}

/// Build a served model from a GGUF path. `device` must be "cuda" (GPU-only;
/// there is no CPU arm);
/// `gpu` is the resolved CUDA ordinal; `pack` is required for cuda;
/// `fp8_native` is the optional safetensors snapshot for native-fp8 planes;
/// `vram_budget` (bytes) is the hard cap the executor sizes everything
/// inside - an explicit load option like fp8_native, never env.
#[allow(clippy::too_many_arguments)]
pub fn load(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    mmproj: Option<&Path>,
    mtp: Option<&Path>,
    fp8_native: Option<&Path>,
    vram_budget: Option<u64>,
) -> Result<ServingModel, ServeError> {
    load_with(
        id,
        path,
        device,
        gpu,
        pack,
        max_ctx,
        max_batch,
        mmproj,
        mtp,
        fp8_native,
        vram_budget,
        None,
    )
}

/// `load` plus the endpoint options that only some families read.
/// `max_image_tokens` is the per-image soft-token ceiling from
/// `servers/<port>.toml` (None = the checkpoint's published budget).
#[allow(clippy::too_many_arguments)]
pub fn load_with(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    mmproj: Option<&Path>,
    mtp: Option<&Path>,
    fp8_native: Option<&Path>,
    vram_budget: Option<u64>,
    max_image_tokens: Option<u32>,
) -> Result<ServingModel, ServeError> {
    load_with_residency(
        id,
        path,
        device,
        gpu,
        pack,
        max_ctx,
        max_batch,
        mmproj,
        mtp,
        fp8_native,
        vram_budget,
        max_image_tokens,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_with_residency(
    id: String,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    mmproj: Option<&Path>,
    mtp: Option<&Path>,
    fp8_native: Option<&Path>,
    vram_budget: Option<u64>,
    max_image_tokens: Option<u32>,
    residency: Option<crate::generation_residency::Options>,
) -> Result<ServingModel, ServeError> {
    // The safetensors-primary fork: a checkpoint DIRECTORY is the
    // HF-native lane - no GGUF exists in it, so everything (arch, tokenizer,
    // template, weights) comes from the checkpoint's own files. First family:
    // nemotron_h_moe served straight from the NVFP4 export.
    // Mistral's consolidated format (params.json + tekken.json): Mistral 5
    if path.is_dir()
        && !path.join("config.json").exists()
        && paddock_models::mistral5::Mistral5Config::is_dir(path)
    {
        return load_mistral5_dir(id, path, device, gpu, pack, max_ctx, max_batch, vram_budget);
    }
    if path.is_dir() && (path.join("config.json").exists() || path.join("manifest.json").is_file())
    {
        if device == "metal" && (mmproj.is_some() || fp8_native.is_some()) {
            return Err(ServeError::Open(path.to_path_buf(),
                "native MLX Metal does not accept GGUF vision/FP8 companions; supported vision towers are embedded in the checkpoint".into()));
        }
        if device == "metal" && max_image_tokens.is_some() {
            tracing::warn!(
                "native MLX Metal uses the checkpoint's fixed image processor budget; max_image_tokens is not applied"
            );
        }
        return load_hf_dir(
            id,
            path,
            device,
            gpu,
            pack,
            max_ctx,
            max_batch,
            vram_budget,
            // CUDA's directory lane takes a sideloaded drafter too: nemotron's
            // official DFlash drafter is a safetensors dir (this used to pass
            // None off Metal, so `mtp` never reached attach_dflash and the NVFP4
            // lane served spec = "on" at the no-spec rate)
            mtp,
            // Qwen4's checkpoint serves pictures through the mmproj companion
            // (its `model.visual.*` is that file's tensors, bit for bit), Muse
            // Glimmer 1.5's NVFP4 release through its BF16 tower's
            mmproj,
            max_image_tokens,
            residency,
        );
    }
    // open once here for tokenizer + metadata; the engine reopens on its thread
    let map =
        MappedGguf::open(path).map_err(|e| ServeError::Open(path.to_path_buf(), e.to_string()))?;
    let arch = map
        .gguf()
        .architecture()
        .ok_or(ServeError::NoArch)?
        .to_owned();
    // Mistral 5 Nano's GGUF exports (`nemochonk`): the release's lane with
    // its tekken vocabulary and native protocol, the export's MTP file and
    // mmproj as companions
    if arch == "nemochonk" {
        return load_mistral5_gguf(
            id,
            path,
            &map,
            device,
            gpu,
            pack,
            max_ctx,
            max_batch,
            vram_budget,
            mmproj,
            mtp,
        );
    }
    // Inkling 2's GGUF exports name their graph (`inkling2_loop`); the lane,
    // its dialect and its sampling row go by "inkling2", as the release's do
    let arch = if arch == "inkling2_loop" {
        "inkling2".to_owned()
    } else {
        arch
    };

    // sidecar-aware: SPM-class GGUFs (paddleocr) carry no merges, so the
    // checkpoint's tokenizer.json next to the weights is the source of truth
    let weights_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let tokenizer = GgufTokenizer::from_gguf_with_sidecar(map.gguf(), weights_dir)
        .map_err(|e| ServeError::Tokenizer(e.to_string()))?;
    // only lead with BOS when the model's tokenizer asks for it
    let bos = tokenizer.add_bos.then_some(tokenizer.bos_id).flatten();

    // stop tokens: eos plus known family-specific enders
    let mut stop_tokens = Vec::new();
    if let Some(eos) = tokenizer.eos_id {
        stop_tokens.push(eos);
    }
    // The DECLARED end-of-turn token, when the file has one. Two families ship
    // it and both need it: laguna's eot 24 is `</assistant>` (its
    // eos is the BOS/EOS marker 2, which the model never emits mid-turn), and
    // muse-glimmer's is `<|eot|>` 200008 - its eos `<|end_of_text|>` likewise
    // never appears, so without this a turn ran past its own ending and the
    // model carried on writing the next one.
    // Every other served file leaves the key unset, so this changes nothing
    // for them.
    if let Some(eot) = tokenizer.eot_id
        && !stop_tokens.contains(&eot)
    {
        stop_tokens.push(eot);
    }
    // The tokenizer's own family enders: Flint ends a turn on the next role
    // marker (`<|user|>`, `<|observation|>`, `<|developer|>`, its eog list),
    // and without them a served turn wrote the user's next message itself.
    for id in tokenizer.stop_ids() {
        if !stop_tokens.contains(&id) {
            stop_tokens.push(id);
        }
    }
    // `<|im_end|>` by name: MiniCPM5's GGUF stamps eos `</s>` (1) and no eot
    // key, while its ChatML template ends every turn with `<|im_end|>`
    // (130073) - config.json lists both as eos, the conversion kept one.
    // Without it the turn ran on, `<|im_end|><|im_end|>...` in the content.
    // Same rule llama.cpp applies (its EOG scan matches this name), and a
    // no-op for every family that already declares it as eos (qwen, bonsai).
    // `<turn|>` is Gemma 4's spelling of the turn closer (106): the Gemma 4
    // chat GGUFs declare it as eot, the DiffusionGemma conversion does not
    // (eos 1, no eot key), and a canvas that closes its answer with it then
    // showed a literal `<turn|>` in the content, pads behind it.
    for name in [
        "<|return|>",
        "<|call|>",
        "<|endoftext|>",
        "<|im_end|>",
        "<end_of_turn>",
        "<turn|>",
        // Gemma 4 writes it after its tool calls: the checkpoint's
        // generation_config lists it as an eos (50) beside `<turn|>` (106)
        "<|tool_response>",
        "<eos>",
        "</assistant>",
    ] {
        if let Some(id) = tokenizer.token_to_id(name)
            && !stop_tokens.contains(&id)
        {
            stop_tokens.push(id);
        }
    }

    // An attached audio mmproj on the ASR arch means chat requests must
    // render the OFFICIAL audio chat template (what vLLM renders - the parity
    // target), not whatever the GGUF embedded: the checkpoint ships its
    // template in the Omni-style `chat_template.json`, which GGUF converters
    // reading `tokenizer_config.json` never see, so converted files carry the
    // generic ChatML fallback with no audio branch at all. Computed here,
    // before the struct init, because `supports_audio` below uses the same
    // predicate.
    //
    // granite-speech's GGUF does carry its official template - and the two
    // variants carry different ones (the base's bare `USER: ... ASSISTANT:`,
    // -plus's full granite-4 envelope with a default system message). Both are
    // written against a string content the caller wrote `<|audio|>` into, so
    // the parts list gets flattened into that shape before rendering and the
    // checkpoint's own template stands. Serving one variant's envelope to the
    // other cost -plus its entire system block.
    let granite_audio = arch == "granite" && mmproj.is_some_and(mmproj_is_audio);
    // Gemma 4 12B: the text file is plain gemma4, its unified mmproj carries
    // the audio embedder; clips render through the checkpoint's own
    // template (its audio parts become `<|audio|>`), so nothing below swaps
    // the template or inlines a marker for it
    let g4u_audio = arch == "gemma4" && mmproj.is_some_and(mmproj_is_gemma4_unified_audio);
    let audio_serving = mmproj.is_some() && (arch == "qwen3vl" || granite_audio || g4u_audio);
    // Which granite-speech sibling this is. IBM's own conversion stamps
    // `general.finetune = "plus"` on the -plus weights and leaves the field off
    // the base one, so the checkpoint says which it is and we never have to
    // guess from a filename the user may have renamed. `general.name` ("Granite
    // Speech 4.1 2b Plus") is checked too, as the one that survives a
    // re-conversion that drops the finetune field.
    let granite_plus = granite_audio
        && ["general.finetune", "general.name"].iter().any(|k| {
            matches!(map.gguf().metadata.get(*k),
                Some(paddock_models::gguf::Value::Str(s)) if s.to_lowercase().ends_with("plus"))
        });
    // The DeepSeek-OCR family ships no chat template anywhere in the
    // checkpoint, so a GGUF converter has nothing to copy: llama.cpp writes the
    // placeholder `{% for m in messages %}{{m['content']}}{% endfor %}`, which
    // concatenates content but never renders an image marker - every picture
    // would be dropped on the floor before `build_mm_chunks` ever saw a pad.
    // The family override carries the real shape (bare concat, markers at the
    // prefix, caller's own `<image>` wins); see the constant's docs and
    let deepseek_ocr = arch == "deepseek2-ocr";
    // Unlimited-OCR-2 is this arch plus the SR-SWA router keys: one trained
    // instruction, a `<PAGE>` before every image, its own block markup
    let unlimited_ocr2 =
        deepseek_ocr && paddock_engine::gpu_model::deepseek_ocr::is_unlimited_ocr2(map.gguf());
    // LightOnOCR-3 is a qwen35 file, so only its identity can say it reads
    // pages; its own template (thinking off by default) serves unchanged.
    let lightonocr = crate::lighton_ocr::is_checkpoint(&arch, map.gguf());
    let chat_template = if granite_audio || g4u_audio {
        tokenizer.chat_template.clone()
    } else if audio_serving {
        Some(crate::chat_template::QWEN3_ASR_AUDIO_TEMPLATE.to_owned())
    } else if unlimited_ocr2 {
        Some(crate::chat_template::UNLIMITED_OCR2_TEMPLATE.to_owned())
    } else if deepseek_ocr {
        Some(crate::chat_template::DEEPSEEK_OCR_TEMPLATE.to_owned())
    } else if arch == "paddleocr" {
        // the GGUF's own template with its system-string arm aligned to the
        // checkpoint's list-walk bytes - see the constant's docs
        Some(crate::chat_template::PADDLEOCR_VL_TEMPLATE.to_owned())
    } else {
        tokenizer.chat_template.clone()
    };
    // Costs a handful of renders of a one-message conversation, once per
    // process, and only on a template that has candidates at all.
    let task_tags = chat_template
        .as_deref()
        .map(crate::chat_template::task_tags)
        .unwrap_or_default();
    let late_system_native = chat_template
        .as_deref()
        .is_some_and(crate::chat_template::renders_late_system);
    let qwen4_chat = arch == "qwen4exp"
        && map
            .gguf()
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(paddock_models::gguf::Value::as_str)
            == Some("qwen4");
    let tool_images = chat_template
        .as_deref()
        .is_some_and(crate::chat_template::renders_tool_images);
    let reasoning_close_nl = chat_template
        .as_deref()
        .is_some_and(crate::chat_template::reasoning_close_newline);
    // What reasoning control this checkpoint implements, read off its own
    // template once at load - see `crate::reasoning` for why it cannot be a
    // table keyed on `arch` or `dialect`.
    // Read off the template too, not just `arch`: one arch string can cover
    // two incompatible dialects (granite 4.1 JSON vs 4.2 XML+thinking).
    let dialect = if granite_audio {
        crate::parsers::Dialect::Transcript
    } else {
        crate::parsers::Dialect::for_arch_and_template(&arch, chat_template.as_deref())
    };
    // Same split, other axis: what this file publishes for sampling, used only
    // where the arch-keyed table has nothing.
    let published_sampling = paddock_models::sampling::published_in_gguf(map.gguf());
    // LightOnOCR-3 keeps Qwen's template, so the probe would find a working
    // `enable_thinking` switch - but LightOn trained and evaluated with
    // thinking off and calls everything else out of distribution, so no
    // reasoning control is offered (a client then sends none, and
    // `reasoning_effort` is an honest 400). `template_defaults` holds the
    // default off.
    let reasoning = match chat_template.as_deref() {
        Some(t) if !lightonocr => crate::reasoning::probe(t, dialect),
        _ => crate::reasoning::ReasoningCaps::none(),
    };
    // per-image template placeholder: qwen renders <|image_pad|>, gemma4
    // renders <|image|> (the engine replaces it with begin+soft+end), granite
    // renders <image> (which mtmd treats as the whole marker - no end token),
    // muse-glimmer renders <|patch|> (and brackets with <|image_start|> /
    // <|image_end|>, which the engine adds). Only ever consulted once
    // `supports_vision` is true, so a text model that happens to carry one of
    // these strings in its vocab is unaffected.
    //
    // ORDER MATTERS where a vocab has several: muse-glimmer's carries both
    // <|image|> (200090, unused by its template) and <|patch|> (200092, what
    // the template actually emits), so <|image|> must not win. Keyed off the
    // arch rather than off vocab-probe order, because "which token does this
    // model's template render" is not something the vocab can answer.
    let image_pad_id = if arch == "muse-glimmer" {
        tokenizer.token_to_id("<|patch|>")
    } else if arch == "paddleocr" {
        // its vocab also holds an <|image_pad|> the template never emits -
        // the exact muse trap; the ERNIE template renders <|IMAGE_PLACEHOLDER|>
        tokenizer.token_to_id("<|IMAGE_PLACEHOLDER|>")
    } else if arch == "inkling2" {
        // one per picture in the render, as on the release's lane; the
        // engine expands it a cell at a time
        tokenizer.token_to_id("<|unused_200054|>")
    } else {
        tokenizer
            .token_to_id("<|image_pad|>")
            .or_else(|| tokenizer.token_to_id("<|image|>"))
            .or_else(|| tokenizer.token_to_id("<image>"))
    };
    // per-audio template placeholder: the ASR template renders
    // <|audio_start|><|audio_pad|><|audio_end|> per clip and granite-speech
    // renders a bare <|audio|>; the pad is the splice marker, consulted only
    // once `supports_audio` is true.
    let audio_pad_id = tokenizer
        .token_to_id("<|audio_pad|>")
        .or_else(|| tokenizer.token_to_id("<|audio|>"));
    let tokenizer = Arc::new(tokenizer);
    let engine = build_engine(
        &arch,
        path.to_path_buf(),
        device,
        gpu,
        pack.map(Path::to_path_buf),
        max_ctx,
        max_batch,
        mmproj.map(Path::to_path_buf),
        mtp.map(Path::to_path_buf),
        fp8_native.map(Path::to_path_buf),
        vram_budget,
        max_image_tokens,
        residency,
        // a document parser's pictures are one-shot pages
        deepseek_ocr || arch == "paddleocr" || lightonocr,
    )?;

    Ok(ServingModel {
        vision_off: false,
        id,
        spec: SpecReport {
            // LightOn ships its qwen35 fine-tunes without the MTP layer
            heads: arch_has_infile_heads(&arch)
                && !lightonocr
                && (device != "metal"
                    || (matches!(arch.as_str(), "qwen35" | "qwen35moe") && mtp.is_none())),
            drafter: mtp.and_then(|m| m.file_stem().map(|f| f.to_string_lossy().into_owned())),
        },
        arch: arch.clone(),
        published_sampling,
        engine,
        tokenizer,
        bos,
        stop_tokens,
        chat_template,
        task_tags,
        late_system_native,
        qwen4_chat,
        mistral5_chat: false,
        tool_images,
        reasoning_close_nl,
        dialect,
        reasoning,
        // An attached mmproj is the whole test: every arm below fails the load
        // outright when the mmproj does not match the text model, so reaching
        // here with one means vision is really serving. `granite` is the one
        // arch that takes either kind of mmproj, so an audio one must not
        // advertise vision - the two towers are mutually exclusive there.
        supports_vision: mmproj.is_some()
            && !granite_audio
            && (arch == "qwen35"
                || arch == "qwen35moe"
                || arch == "qwen4exp"
                || arch == "gemma4"
                // the gemma4 body again, with its own converted tower
                || arch == "diffusion-gemma"
                || arch == "muse-glimmer"
                || arch == "granite"
                || arch == "deepseek2-ocr"
                || arch == "paddleocr"
                // Inkling 2's GGUF lane (`Tower::load_mmproj` refuses another tower)
                || arch == "inkling2"),
        // same contract: the qwen3vl (ASR) and granite-speech arms hard-require
        // the audio tower and `attach_audio` refuses a mismatched file, so
        // reaching here means transcription really serves
        supports_audio: audio_serving,
        audio_frontend: if !audio_serving {
            AudioFrontend::None
        } else if granite_audio && device == "metal" {
            AudioFrontend::GraniteSpeechMetal
        } else if granite_audio {
            AudioFrontend::GraniteSpeech
        } else if g4u_audio {
            AudioFrontend::Gemma4Raw
        } else if device == "metal" {
            AudioFrontend::Qwen3AsrMetal
        } else {
            AudioFrontend::Qwen3Asr
        },
        image_pad_id,
        audio_pad_id,
        // Only granite-speech: Qwen3-ASR renders its clips through the audio
        // slots in its own (overridden) template, so its parts must stay parts.
        audio_inline_marker: granite_audio.then(|| "<|audio|>".to_owned()),
        content_tags: Vec::new(),
        audio_word_times: granite_plus,
        ocr: deepseek_ocr,
        unlimited_ocr2,
        paddleocr: arch == "paddleocr",
        lightonocr,
        nemotron_parse: false,
        document_parser: deepseek_ocr || arch == "paddleocr" || lightonocr,
        layout: None,
        vocab_cache: std::sync::OnceLock::new(),
    })
}

/// Serve an HF checkpoint directory (safetensors-primary lane).
/// Arch detection and strict backend-specific validation use `config.json`.
/// Unknown geometries fail loudly rather than guessing a graph.
/// The tokenizer, complete terminal-token set and chat template all
/// come from the checkpoint's own files via `GgufTokenizer::from_hf_dir`.
#[allow(clippy::too_many_arguments)]
fn load_hf_dir(
    id: String,
    dir: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    vram_budget: Option<u64>,
    mtp: Option<&Path>,
    mmproj: Option<&Path>,
    max_image_tokens: Option<u32>,
    residency: Option<crate::generation_residency::Options>,
) -> Result<ServingModel, ServeError> {
    let splash = dir.join("manifest.json").is_file() && dir.join("target").is_dir();
    if splash && mtp.is_some_and(|p| p != dir) {
        return Err(ServeError::Open(
            dir.to_path_buf(),
            "Splash packages use their bundled DFlash2 draft".into(),
        ));
    }
    let mtp = if splash { Some(dir) } else { mtp };
    let tokenizer_dir = if splash {
        if device != "metal" {
            return Err(ServeError::Open(
                dir.to_path_buf(),
                "Splash packages require the native Metal backend".into(),
            ));
        }
        paddock_models::splash::tokenizer_dir(dir)
            .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?
    } else {
        dir.to_path_buf()
    };
    // The family comes from the checkpoint's own `model_type`, because in this
    // lane there is no GGUF header to ask. Parsing the config here is also the
    // validation: reaching `build_engine` means the geometry is readable, so a
    // malformed checkpoint fails with its own name rather than inside a loader.
    let model_type = std::fs::read(tokenizer_dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| {
            v.get("model_type")
                .and_then(|x| x.as_str())
                .map(str::to_owned)
        })
        .ok_or_else(|| {
            ServeError::Open(dir.to_path_buf(), "config.json has no model_type".into())
        })?;
    let mut lightonocr = false;
    let mut small_mlx_vision = false;
    let arch = match model_type.as_str() {
        "kolibri1" if device == "metal" => {
            paddock_models::kolibri::KolibriConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?;
            "kolibri1".to_owned()
        }
        // CUDA serves the compressed-tensors NVFP4 build (routed experts
        // NVFP4, the rest BF16) on the laguna body; the MLX build is Metal's
        "kolibri1" => {
            paddock_models::kolibri::KolibriConfig::read_nvfp4(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?;
            "kolibri1".to_owned()
        }
        // Ricursive's Ripple-65B: the official NVFP4 build (MLP NVFP4, the
        // rest BF16) on the laguna body, CUDA only
        "ricursive" => {
            paddock_models::ripple::RippleConfig::read_nvfp4(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?;
            "ripple".to_owned()
        }
        // Thinking Machines' Inkling 2 Mini: the official release (routed
        // experts NVFP4 / MXFP8, the rest BF16), CUDA only
        "inkling2_loop" => {
            paddock_models::inkling2::Inkling2Config::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?;
            "inkling2".to_owned()
        }
        "diffusion_gemma" if device == "metal" => {
            paddock_models::mlx::DiffusionConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?;
            "diffusion-gemma".to_owned()
        }
        "llama" if device == "metal" => {
            paddock_models::mlx::MiniCpmConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "llama".to_owned()
        }
        "gemma4" | "muse_glimmer" if device == "metal" => {
            let config = paddock_models::mlx::MultimodalConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            match config.family {
                paddock_models::mlx::MultimodalFamily::Gemma31 => "gemma4",
                paddock_models::mlx::MultimodalFamily::Muse30 => "muse-glimmer",
            }
            .to_owned()
        }
        // Muse Glimmer 1.5's ModelOpt NVFP4 release on CUDA: the weights reach
        // the GGUF-shaped muse lane through a zero-copy view
        // (`paddock_models::muse_view`), the tokenizer and template come from
        // the checkpoint's own files like every directory lane
        "muse_glimmer" => {
            if device != "cuda" || !paddock_models::muse_view::is_nvfp4_dir(dir) {
                return Err(ServeError::Open(
                    dir.to_path_buf(),
                    format!(
                        "Muse Glimmer checkpoint directories serve on CUDA from the ModelOpt \
                         NVFP4 release (got {device:?})"
                    ),
                ));
            }
            "muse-glimmer".to_owned()
        }
        "qwen3_5" if device == "metal" => {
            let cfg = paddock_models::mlx::QwenConfig::read(&tokenizer_dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            lightonocr = crate::lighton_ocr::is_hf_checkpoint(&tokenizer_dir, &cfg);
            small_mlx_vision = cfg.tied;
            "qwen35".to_owned()
        }
        "prism_hadamard_qwen35" if device == "metal" => {
            paddock_models::bonsai::BonsaiConfig::read(&tokenizer_dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "qwen35".to_owned()
        }
        "nemotron_parse" => {
            if device != "cuda" {
                return Err(ServeError::Open(
                    dir.to_path_buf(),
                    format!("Nemotron 3.5 Parse serves on CUDA only (got {device:?})"),
                ));
            }
            paddock_models::nemotron_parse::NemotronParseConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            crate::nemotron_parse::ARCH.to_owned()
        }
        "nemotron_h" => {
            paddock_models::nemotron::NemotronConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "nemotron".to_owned()
        }
        // Nemotron 3.5 Super VL: the same family on CUDA (the language model
        // under its vision-language wrapper); Metal's MLX lane reads the
        // Lightning graph only
        "nemotron_h_omni" => {
            if device != "cuda" {
                return Err(ServeError::Open(
                    dir.to_path_buf(),
                    format!("Nemotron 3.5 Super VL serves on CUDA only (got {device:?})"),
                ));
            }
            paddock_models::nemotron::NemotronConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "nemotron".to_owned()
        }
        // Nemotron 3.5 Transcribe: NeMo's speech LM around the same family's
        // language model (CUDA only, the NVFP4 checkpoint)
        "nemo_speechlm" => {
            if device != "cuda" {
                return Err(ServeError::Open(
                    dir.to_path_buf(),
                    format!("Nemotron 3.5 Transcribe serves on CUDA only (got {device:?})"),
                ));
            }
            paddock_models::nemotron::NemotronConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "nemotron".to_owned()
        }
        // granite 4.2's NVFP4 export ships no GGUF, so this is the only way to
        // serve it. Same arch string as the GGUF lane deliberately - it is the
        // same decoder, and everything keyed on family (dialect, sampling,
        // reasoning) must resolve identically for both.
        "granite" => {
            paddock_models::granite::GraniteConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "granite".to_owned()
        }
        // Off macOS this arm returns before its tail, which the lint reads as
        // dead code; the two halves belong to different builds.
        #[allow(unreachable_code)]
        "qwen4_exp" | "qwen4_moe" if device == "metal" => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            paddock_metal::FlashNextMlxPlan::inspect(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            return Err(ServeError::Open(
                dir.to_path_buf(),
                "native Flash Next MLX requires a macOS Metal build".into(),
            ));
            "qwen4exp".to_owned()
        }
        // CUDA retains its independent NVFP4 schema. In particular, do not
        // weaken its required PLE dtype to admit an affine MLX checkpoint.
        // `qwen3_8_flash_next` is the same architecture under Mia-AiLab's
        // spelling - see Qwen4ExpConfig::read, which validates the fields
        // rather than the name.
        "qwen4_exp" | "qwen3_8_flash_next" | "qwen4_moe" => {
            paddock_models::qwen4exp::Qwen4ExpConfig::read(dir)
                .map_err(|e| ServeError::Open(dir.to_path_buf(), e.to_string()))?;
            "qwen4exp".to_owned()
        }
        other => {
            return Err(ServeError::Open(
                dir.to_path_buf(),
                format!(
                    "no safetensors-primary lane for model_type {other:?}; \
                     checkpoint directories require an implemented backend-specific loader"
                ),
            ));
        }
    };

    let tokenizer = GgufTokenizer::from_hf_dir(&tokenizer_dir)
        .map_err(|e| ServeError::Tokenizer(e.to_string()))?;
    let bos = tokenizer.add_bos.then_some(tokenizer.bos_id).flatten();
    let stop_tokens = tokenizer.stop_ids();
    let chat_template = tokenizer.chat_template.clone();
    let task_tags = chat_template
        .as_deref()
        .map(crate::chat_template::task_tags)
        .unwrap_or_default();
    let late_system_native = chat_template
        .as_deref()
        .is_some_and(crate::chat_template::renders_late_system);
    let qwen4_chat = model_type == "qwen4_moe";
    let tool_images = chat_template
        .as_deref()
        .is_some_and(crate::chat_template::renders_tool_images);
    let reasoning_close_nl = chat_template
        .as_deref()
        .is_some_and(crate::chat_template::reasoning_close_newline);
    // What reasoning control this checkpoint implements, read off its own
    // template once at load - see `crate::reasoning` for why it cannot be a
    // table keyed on `arch` or `dialect`.
    let dialect = crate::parsers::Dialect::for_arch_and_template(&arch, chat_template.as_deref());
    let reasoning = chat_template
        .as_deref()
        .filter(|_| !lightonocr)
        .map_or_else(crate::reasoning::ReasoningCaps::none, |t| {
            crate::reasoning::probe(t, dialect)
        });
    let bonsai = model_type == "prism_hadamard_qwen35";
    let nemotron_parse = arch == crate::nemotron_parse::ARCH;
    // Nemotron 3.5 Transcribe: the speech encoder ships inside the
    // checkpoint (CUDA only, gated above); its template renders one
    // `<|audio|>` a recording
    let transcribe = model_type == "nemo_speechlm";
    let transcribe_pad = transcribe
        .then(|| tokenizer.token_to_id("<|audio|>"))
        .flatten();
    if transcribe && transcribe_pad.is_none() {
        return Err(ServeError::Tokenizer(
            "Nemotron 3.5 Transcribe checkpoint lacks its <|audio|> placeholder".into(),
        ));
    }
    // Super VL's tower ships inside the checkpoint (CUDA only, gated above)
    let super_vl = model_type == "nemotron_h_omni";
    // so does Inkling 2's (`vision_config`); the engine loads it unless
    // `vision = false`, which the request side answers through `vision_off`
    let inkling_vision = arch == "inkling2"
        && device != "metal"
        && paddock_models::inkling2::Inkling2Config::read(dir)
            .is_ok_and(|c| c.value().get("vision_config").is_some());
    // Qwen4's tower on its checkpoint lane: the configured mmproj, else the
    // checkpoint's own `model.visual.*` unless `vision = false` (the engine
    // leaves it unloaded and the request side answers through `vision_off`).
    // Metal serves the MLX checkpoint's own `model.vision_tower.*` only.
    let qwen4_vision = arch == "qwen4exp"
        && if device == "metal" {
            dir.is_dir() && model_type == "qwen4_moe" && qwen4_checkpoint_tower(dir)
        } else {
            mmproj.is_some() || model_type == "qwen4_moe" && qwen4_checkpoint_tower(dir)
        };
    // Muse Glimmer 1.5's NVFP4 release: its tower is the BF16 mmproj
    // companion (the release's own is a PTQ cut)
    let muse_vision = arch == "muse-glimmer" && device == "cuda" && mmproj.is_some();
    if mmproj.is_some() && !qwen4_vision && !muse_vision {
        tracing::warn!(
            arch,
            "mmproj is set, but this checkpoint lane loads no GGUF tower - serving without it"
        );
    }
    let supports_vision = nemotron_parse
        || super_vl
        || inkling_vision
        || qwen4_vision
        || muse_vision
        || device == "metal"
            && (splash
                || bonsai
                || small_mlx_vision
                || matches!(arch.as_str(), "gemma4" | "muse-glimmer" | "diffusion-gemma"));
    let image_pad_id = if nemotron_parse {
        tokenizer.token_to_id(crate::nemotron_parse::IMAGE_MARKER)
    } else if super_vl {
        // the template's bare `<image>`; the engine wraps it in <img>..</img>
        tokenizer.token_to_id("<image>")
    } else if inkling_vision {
        // one per picture in the render; the engine expands it a cell at a
        // time
        tokenizer.token_to_id("<|unused_200054|>")
    } else if supports_vision {
        tokenizer.token_to_id(if splash || bonsai || small_mlx_vision || qwen4_vision {
            "<|image_pad|>"
        } else if arch == "muse-glimmer" {
            "<|patch|>"
        } else {
            "<|image|>"
        })
    } else {
        None
    };
    if supports_vision && image_pad_id.is_none() {
        return Err(ServeError::Tokenizer(
            "vision checkpoint lacks its image placeholder".into(),
        ));
    }
    let tokenizer = Arc::new(tokenizer);
    let engine = build_engine(
        &arch,
        dir.to_path_buf(),
        device,
        gpu,
        pack.map(Path::to_path_buf),
        max_ctx,
        max_batch,
        mmproj
            .filter(|_| qwen4_vision || muse_vision)
            .map(Path::to_path_buf),
        mtp.map(Path::to_path_buf),
        None,
        vram_budget,
        // Embedded MLX towers use their validated checkpoint processor budget;
        // the muse tower takes the endpoint's like the GGUF lane's
        max_image_tokens.filter(|_| muse_vision),
        residency,
        lightonocr,
    )?;

    let content_tags = if transcribe {
        transcribe_tags(&tokenizer)
    } else {
        Vec::new()
    };
    Ok(ServingModel {
        vision_off: false,
        id,
        spec: SpecReport {
            heads: false,
            drafter: if splash {
                Some("DFlash2".into())
            } else {
                mtp.and_then(|m| m.file_stem().map(|f| f.to_string_lossy().into_owned()))
            },
        },
        arch: arch.clone(),
        // Read from `generation_config.json`, so this lane and the GGUF lane
        // answer at the same sampling for the same model - granite 4.2 serves
        // from either file and must not change behaviour with the format.
        published_sampling: paddock_models::sampling::published_in_hf_dir(&tokenizer_dir),
        engine,
        tokenizer,
        bos,
        stop_tokens,
        chat_template,
        task_tags,
        late_system_native,
        qwen4_chat,
        mistral5_chat: false,
        tool_images,
        reasoning_close_nl,
        dialect,
        reasoning,
        supports_vision,
        supports_audio: transcribe,
        audio_frontend: if transcribe {
            AudioFrontend::Transcribe
        } else {
            AudioFrontend::None
        },
        image_pad_id,
        audio_pad_id: transcribe_pad,
        audio_inline_marker: None,
        content_tags,
        audio_word_times: false,
        ocr: false,
        unlimited_ocr2: false,
        paddleocr: false,
        lightonocr,
        nemotron_parse,
        document_parser: lightonocr || nemotron_parse,
        layout: None,
        vocab_cache: std::sync::OnceLock::new(),
    })
}

/// Where this engine's scheduler calibration lives
/// (`paddock_engine::tick_calibration`): `<data root>/calibration`, keyed by
/// every input a step time depends on - this build, the GPU, the model and
/// its companions (`[mmproj, drafter, fp8 planes]`), the kernel pack, batch
/// width, context, KV format and the format of the dense weights. CUDA only:
/// the key names the GPU by its own tag. Elsewhere the scheduler learns from
/// cold, as it always did.
#[allow(clippy::too_many_arguments)]
fn step_calibration(
    arch: &str,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    companions: [Option<&Path>; 3],
) -> Option<paddock_engine::tick_calibration::Home> {
    if device != "cuda" {
        return None;
    }
    let gpu_tag = paddock_engine::cuda::device_tag(gpu)?;
    // a file by name and size; a checkpoint directory by name and the sizes
    // of its files
    let id = |p: &Path| -> String {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes: u64 = if p.is_dir() {
            std::fs::read_dir(p)
                .map(|rd| {
                    rd.flatten()
                        .filter_map(|e| e.metadata().ok())
                        .filter(|m| m.is_file())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0)
        } else {
            std::fs::metadata(p).map_or(0, |m| m.len())
        };
        format!("{name} {bytes}")
    };
    let [mmproj, drafter, fp8] = companions.map(|p| p.map_or_else(|| "-".to_owned(), id));
    // a pack file is rebuilt in place, so it is known by its mtime too
    let pack = pack.map_or_else(
        || "built-in".to_owned(),
        |p| {
            let mtime = std::fs::metadata(p)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            format!("{} {mtime}", id(p))
        },
    );
    let asked = |name| std::env::var(name).unwrap_or_else(|_| "auto".to_owned());
    let (kv, dense) = (
        asked("PADDOCK_KV_CACHE_DTYPE"),
        asked("PADDOCK_Q38FN_DENSE"),
    );
    let key = format!(
        "runner {}\ndevice {gpu_tag}\narch {arch}\nmodel {}\nmmproj {mmproj}\n\
         drafter {drafter}\nfp8 {fp8}\npack {pack}\nmax_batch {max_batch}\n\
         max_ctx {max_ctx}\nkv {kv}\ndense {dense}",
        paddock_admin::version::LONG,
        id(path),
    );
    let dir = paddock_admin::data_root().join("calibration");
    Some(paddock_engine::tick_calibration::Home::new(&dir, key))
}

#[allow(clippy::too_many_arguments)]
fn build_engine(
    arch: &str,
    path: PathBuf,
    device: &str,
    gpu: usize,
    pack: Option<PathBuf>,
    max_ctx: usize,
    max_batch: usize,
    mmproj: Option<PathBuf>,
    mtp: Option<PathBuf>,
    fp8_native: Option<PathBuf>,
    vram_budget: Option<u64>,
    max_image_tokens: Option<u32>,
    residency: Option<crate::generation_residency::Options>,
    // every picture prompt is a one-shot page (`Generator::set_page_reader`)
    page_reader: bool,
) -> Result<crate::generation_residency::Handle, ServeError> {
    // a video request decodes on this model's GPU, through its pack
    if device == "cuda" {
        crate::video_mp4::set_device(gpu, pack.clone());
    }
    let (residency, reservation) = if let Some(options) = residency {
        if arch != "diffusion-gemma"
            || device != "metal"
            || mtp.is_some()
            || pack.is_some()
            || fp8_native.is_some()
            || max_image_tokens.is_some()
        {
            return Err(ServeError::Engine("text-engine residency currently supports native Metal DiffusionGemma and its vision companion".into()));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            let vision = (path.is_dir() || mmproj.is_some())
                .then(paddock_metal::Gemma4::diffusion_vision_budget);
            let options = options
                .with_vision(mmproj.as_deref(), vision)
                .map_err(ServeError::Engine)?;
            let companion_bytes = mmproj
                .as_ref()
                .map(|p| std::fs::metadata(p).map(|m| m.len() + (1 << 30)))
                .transpose()
                .map_err(|e| ServeError::Engine(e.to_string()))?
                .unwrap_or(0);
            let bytes = paddock_metal::Gemma4::diffusion_residency_bytes(&path, max_ctx, max_batch)
                .map_err(|e| ServeError::Engine(e.to_string()))?
                + companion_bytes;
            (Some(options), bytes)
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            let _ = options;
            return Err(ServeError::Engine(
                "DiffusionGemma residency requires a Metal build".into(),
            ));
        }
    } else {
        (None, 0)
    };
    let resident_path = path.clone();
    let resident_device = device.to_owned();
    let calibration = step_calibration(
        arch,
        &path,
        device,
        gpu,
        pack.as_deref(),
        max_ctx,
        max_batch,
        [mmproj.as_deref(), mtp.as_deref(), fp8_native.as_deref()],
    );
    let arch = arch.to_owned();
    let device = device.to_owned();

    // Continuous-batching width (config `max_batch` / PADDOCK_MAX_BATCH / --max-batch;
    // 1 forces the serial loop). GPU models batch concurrent requests through one
    // weight-amortized step; the CPU reference ignores this and runs serial.
    let max_batch = max_batch.max(1);

    // the factory runs on the engine thread (required for CUDA context binding)
    let metrics = Arc::new(paddock_engine::metrics::EngineMetrics::default());
    let loaded_metrics = metrics.clone();
    let build = move || {
        let (arch, path, device, pack, mmproj, mtp, fp8_native) = (
            arch.clone(),
            path.clone(),
            device.clone(),
            pack.clone(),
            mmproj.clone(),
            mtp.clone(),
            fp8_native.clone(),
        );
        Engine::spawn_with_calibration(
            max_batch,
            loaded_metrics.clone(),
            calibration.clone(),
            move || {
                let mut generator = build_generator(
                    &arch,
                    &path,
                    &device,
                    gpu,
                    pack.as_deref(),
                    max_ctx,
                    max_batch,
                    mmproj.as_deref(),
                    mtp.as_deref(),
                    fp8_native.as_deref(),
                    vram_budget,
                    max_image_tokens,
                )?;
                generator.set_page_reader(page_reader);
                Ok(generator)
            },
        )
    };
    if let Some(options) = residency {
        crate::generation_residency::configure(
            options,
            resident_path,
            resident_device,
            gpu,
            reservation,
            metrics,
            build,
        )
        .map_err(ServeError::Engine)
    } else {
        build().map(Into::into).map_err(ServeError::Engine)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_generator(
    arch: &str,
    path: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    // qwen4exp sizes its GDN recurrent state, both conv windows and every
    // scratch plane by the SLOT COUNT at load, so unlike the families that
    // allocate lazily in `enable_batch` it needs the serve width here.
    max_batch: usize,
    mmproj: Option<&Path>,
    mtp: Option<&Path>,
    fp8_native: Option<&Path>,
    vram_budget: Option<u64>,
    max_image_tokens: Option<u32>,
) -> Result<Box<dyn Generator>, String> {
    // Only the CUDA gemma4 tower takes the endpoint image budget today.
    // Warn before Metal's early return too: accepting the config must not
    // imply that a backend silently applied a budget it does not support.
    if max_image_tokens.is_some() {
        if mmproj.is_none() {
            tracing::warn!(
                arch,
                "max_image_tokens is set but this endpoint has no mmproj - it serves no images"
            );
        } else if !matches!(arch, "gemma4" | "muse-glimmer") || device != "cuda" {
            tracing::warn!(
                arch,
                device,
                "max_image_tokens is set but only the CUDA gemma4 / muse towers read it - this endpoint keeps its checkpoint's own image budget"
            );
        }
    }
    if device == "metal" {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            if paddock_metal::kv_offload_config().is_some()
                && !matches!(
                    arch,
                    "qwen35" | "qwen35moe" | "granite" | "llama" | "gpt-oss" | "laguna"
                )
            {
                return Err(format!(
                    "Metal KV offload supports Qwen35, Granite/Llama, GPT-OSS and Laguna checkpoints, not {arch}"
                ));
            }
            if arch == "kolibri1" && path.is_dir() {
                if mmproj.is_some() || mtp.is_some() || fp8_native.is_some() || pack.is_some() {
                    return Err(
                        "Kolibri MLX is text-only, without speculative companions or CUDA packs"
                            .into(),
                    );
                }
                return paddock_metal::Kolibri::load(path, max_ctx, max_batch, vram_budget)
                    .map(|m| Box::new(m) as Box<dyn Generator>)
                    .map_err(|e| e.to_string());
            }
            if matches!(arch, "gemma4" | "muse-glimmer") && path.is_dir() {
                if mmproj.is_some() || mtp.is_some() || fp8_native.is_some() || pack.is_some() {
                    return Err("native Gemma/Muse MLX uses its embedded vision tower; GGUF companions and CUDA packs are not accepted".into());
                }
                tracing::warn!(
                    "native Gemma/Muse MLX: affine4 text, BF16 tower/KV; parity and performance qualification pending"
                );
                return paddock_metal::Gemma4::load(path, max_ctx, max_batch, vram_budget)
                    .map(|m| Box::new(m) as Box<dyn Generator>)
                    .map_err(|e| e.to_string());
            }
            if arch == "diffusion-gemma" {
                if mtp.is_some()
                    || fp8_native.is_some()
                    || pack.is_some()
                    || (path.is_dir() && mmproj.is_some())
                {
                    return Err("DiffusionGemma uses its own denoising sampler, not speculative drafters or CUDA packs; MLX uses its embedded vision tower".into());
                }
                return paddock_metal::Gemma4::load(path, max_ctx, max_batch, vram_budget)
                    .and_then(|mut m| {
                        if let Some(mp) = mmproj {
                            m.attach_vision(mp)?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    })
                    .map_err(|e| e.to_string());
            }
            if arch == "qwen4exp" && path.is_dir() {
                if mmproj.is_some() || mtp.is_some() || fp8_native.is_some() || pack.is_some() {
                    return Err("native Flash Next MLX takes its bundled vision tower only; no GGUF vision/MTP companions, FP8 sidecars or CUDA packs".into());
                }
                return paddock_metal::FlashNext::load(path, max_ctx, max_batch, vram_budget)
                    .and_then(|mut m| {
                        // Qwen4's own tower, unless `vision = false`.
                        if qwen4_checkpoint_tower(path)
                            && std::env::var_os("PADDOCK_NO_VISION").is_none()
                        {
                            m.attach_vision(path)?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    })
                    .map_err(|e| e.to_string());
            }
            if arch == "qwen35" && path.is_dir() {
                if mmproj.is_some() || fp8_native.is_some() || pack.is_some() {
                    return Err(
                        "native Qwen MLX Metal uses its bundled tower when present; no external vision companions or CUDA packs"
                            .into(),
                    );
                }
                if path.join("hadamard.json").is_file() {
                    tracing::info!(
                        "native Bonsai packed ternary-2/group-128: signed Hadamard, F32 activations/KV/recurrent state"
                    );
                } else if path.join("manifest.json").is_file() {
                    tracing::info!(
                        "native Splash packed-Q4/group-64: BF16 KV, F32 recurrent state, bundled vision and DFlash2"
                    );
                } else if paddock_models::mlx::QwenConfig::read(path).is_ok_and(|c| c.tied) {
                    tracing::info!(
                        "native MLX affine-4/group-64 tied text graph with embedded BF16 vision tower; BF16 KV, F32 recurrent state"
                    );
                } else {
                    tracing::info!(
                        "native MLX affine-4/group-64 text path: BF16 KV, F32 recurrent state; text-only checkpoint serving"
                    );
                }
                return paddock_metal::Qwen35::load(path, max_ctx, max_batch, vram_budget)
                    .and_then(|mut m| {
                        if path.join("manifest.json").is_file()
                            || path.join("hadamard.json").is_file()
                            || paddock_models::mlx::QwenConfig::read(path).is_ok_and(|c| c.tied)
                        {
                            m.attach_vision(path)?;
                        }
                        if std::env::var_os("PADDOCK_NO_SPEC").is_none()
                            && let Some(draft) = mtp
                        {
                            // This export has no MTP weights. Only its validated
                            // DFlash2 companion can use the native BF16 verifier.
                            m.attach_dflash(draft)?;
                        }
                        if let Some(config) = paddock_metal::kv_offload_config() {
                            let mut paths = vec![path];
                            paths.extend(mtp);
                            m.enable_kv_offload(config, &paths)?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    })
                    .map_err(|e| e.to_string());
            }
            if arch == "nemotron" && path.is_dir() {
                if mmproj.is_some() || mtp.is_some() || fp8_native.is_some() || pack.is_some() {
                    return Err("Nemotron MLX Metal is text-only without speculative companions or CUDA packs".into());
                }
                return paddock_metal::Nemotron::load(path, max_ctx, max_batch, vram_budget)
                    .map(|m| Box::new(m) as Box<dyn Generator>)
                    .map_err(|e| e.to_string());
            }
            if arch == "llama" && path.is_dir() {
                if mmproj.is_some() || mtp.is_some() || fp8_native.is_some() || pack.is_some() {
                    return Err("MiniCPM5 MLX Metal is text-only; speculative companions and CUDA packs are not implemented".into());
                }
                return paddock_metal::Granite::load(path, max_ctx, max_batch, vram_budget)
                    .and_then(|mut m| {
                        if let Some(config) = paddock_metal::kv_offload_config() {
                            m.enable_kv_offload(config, &[path])?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    })
                    .map_err(|e| e.to_string());
            }
            if !matches!(
                arch,
                "granite"
                    | "llama"
                    | "qwen35"
                    | "qwen35moe"
                    | "gemma4"
                    | "muse-glimmer"
                    | "gpt-oss"
                    | "laguna"
                    | "nemotron_h_moe"
                    | "paddleocr"
                    | "deepseek2-ocr"
                    | "qwen3vl"
                    | "qwen4exp"
            ) || path.is_dir()
            {
                return Err("Metal supports elected Granite/Llama (MiniCPM5), Qwen dense/35B MoE/ASR/Flash Next IQ3, Gemma 4, Muse Glimmer, GPT-OSS, Laguna XS/S, Nemotron Q8, PaddleOCR-VL and Unlimited-OCR GGUF graphs".into());
            }
            if matches!(
                arch,
                "llama" | "gpt-oss" | "laguna" | "nemotron_h_moe" | "qwen4exp"
            ) && (mmproj.is_some() || mtp.is_some())
            {
                return Err(format!(
                    "Metal {arch} is text-only without vision or speculative companions"
                ));
            }
            if fp8_native.is_some() || pack.is_some() || (arch == "granite" && mtp.is_some()) {
                return Err(
                    "Metal supports vision companions for Granite/Qwen/Gemma/Muse/PaddleOCR/Unlimited-OCR; Granite drafters, FP8 sidecars and CUDA packs are not implemented".into(),
                );
            }
            tracing::warn!(
                "experimental Metal backend: native GGUF weights, F16 KV; performance qualification is pending"
            );
            return match arch {
                "qwen4exp" => paddock_metal::FlashNext::load(path, max_ctx, max_batch, vram_budget)
                    .map(|m| Box::new(m) as Box<dyn Generator>),
                "qwen3vl" => {
                    let mp = mmproj.ok_or_else(|| {
                        "Qwen3-ASR Metal requires its BF16 audio mmproj".to_string()
                    })?;
                    if mtp.is_some() {
                        return Err("Qwen3-ASR Metal has no speculative companion".into());
                    }
                    paddock_metal::Qwen3Asr::load(path, max_ctx, max_batch, vram_budget).and_then(
                        |mut m| {
                            m.attach_audio(mp)?;
                            Ok(Box::new(m) as Box<dyn Generator>)
                        },
                    )
                }
                "deepseek2-ocr" => {
                    let mp = mmproj.ok_or_else(|| {
                        "Unlimited-OCR Metal requires its DeepEncoder mmproj".to_string()
                    })?;
                    if mtp.is_some() {
                        return Err("Unlimited-OCR Metal has no speculative companion".into());
                    }
                    paddock_metal::UnlimitedOcr::load(path, max_ctx, max_batch, vram_budget)
                        .and_then(|mut m| {
                            m.attach_vision(mp)?;
                            Ok(Box::new(m) as Box<dyn Generator>)
                        })
                }
                "paddleocr" => {
                    let mp = mmproj
                        .ok_or_else(|| "PaddleOCR Metal requires its vision mmproj".to_string())?;
                    if mtp.is_some() {
                        return Err("PaddleOCR Metal has no speculative companion".into());
                    }
                    paddock_metal::PaddleOcr::load(path, max_ctx, max_batch, vram_budget).and_then(
                        |mut m| {
                            m.attach_vision(mp)?;
                            Ok(Box::new(m) as Box<dyn Generator>)
                        },
                    )
                }
                "nemotron_h_moe" => {
                    paddock_metal::Nemotron::load(path, max_ctx, max_batch, vram_budget)
                        .map(|m| Box::new(m) as Box<dyn Generator>)
                }
                "laguna" => paddock_metal::Laguna::load(path, max_ctx, max_batch, vram_budget)
                    .and_then(|mut m| {
                        if let Some(config) = paddock_metal::kv_offload_config() {
                            m.enable_kv_offload(config, &[path])?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    }),
                "gpt-oss" => paddock_metal::GptOss::load(path, max_ctx, max_batch, vram_budget)
                    .and_then(|mut m| {
                        if let Some(config) = paddock_metal::kv_offload_config() {
                            m.enable_kv_offload(config, &[path])?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    }),
                "gemma4" | "muse-glimmer" => {
                    paddock_metal::Gemma4::load(path, max_ctx, max_batch, vram_budget).and_then(
                        |mut m| {
                            if let Some(mp) = mmproj {
                                m.attach_vision(mp)?;
                            }
                            if std::env::var_os("PADDOCK_NO_SPEC").is_none()
                                && let Some(dp) = mtp
                            {
                                if arch == "muse-glimmer" {
                                    m.attach_dflash(dp)?;
                                } else {
                                    m.attach_mtp(dp)?;
                                }
                            }
                            Ok(Box::new(m) as Box<dyn Generator>)
                        },
                    )
                }
                "qwen35" | "qwen35moe" => {
                    paddock_metal::Qwen35::load(path, max_ctx, max_batch, vram_budget).and_then(
                        |mut m| {
                            if let Some(mp) = mmproj {
                                m.attach_vision(mp)?;
                            }
                            if std::env::var_os("PADDOCK_NO_SPEC").is_none() {
                                let mapped = paddock_models::mapped::MappedGguf::open(path)
                                    .map_err(|e| paddock_metal::MetalError::Model(e.to_string()))?;
                                // Explicit companions select the drafting mode. Do
                                // not warm an unused nextn graph on every DFlash2
                                // commit: hybrid routing needs its own measured
                                // election, not both graphs running unconditionally.
                                let companion_arch = mtp
                                    .map(paddock_models::mapped::MappedGguf::open)
                                    .transpose()
                                    .map_err(|e| paddock_metal::MetalError::Model(e.to_string()))?;
                                if let (Some(dp), Some(draft)) = (mtp, companion_arch.as_ref())
                                    && draft.gguf().architecture() != Some("dflash")
                                {
                                    m.attach_mtp(dp)?;
                                }
                                if companion_arch.is_none()
                                    && mapped
                                        .gguf()
                                        .arch_field("nextn_predict_layers")
                                        .and_then(|v| v.as_u64())
                                        == Some(1)
                                {
                                    m.attach_mtp(path)?;
                                }
                                if let (Some(dp), Some(draft)) = (mtp, companion_arch.as_ref())
                                    && draft.gguf().architecture() == Some("dflash")
                                {
                                    m.attach_dflash(dp)?;
                                }
                            }
                            if let Some(config) = paddock_metal::kv_offload_config() {
                                let mut paths = vec![path];
                                paths.extend(mmproj);
                                paths.extend(mtp);
                                m.enable_kv_offload(config, &paths)?;
                            }
                            Ok(Box::new(m) as Box<dyn Generator>)
                        },
                    )
                }
                _ => paddock_metal::Granite::load(path, max_ctx, max_batch, vram_budget).and_then(
                    |mut m| {
                        if m.requires_audio() && mmproj.is_none() {
                            return Err(paddock_metal::MetalError::Model(
                                "Granite Speech Metal requires its audio mmproj".into(),
                            ));
                        }
                        if let Some(mp) = mmproj {
                            if mmproj_is_audio(mp) {
                                m.attach_audio(mp)?;
                            } else {
                                m.attach_vision(mp)?;
                            }
                        }
                        if let Some(config) = paddock_metal::kv_offload_config() {
                            let mut paths = vec![path];
                            paths.extend(mmproj);
                            m.enable_kv_offload(config, &paths)?;
                        }
                        Ok(Box::new(m) as Box<dyn Generator>)
                    },
                ),
            }
            .map_err(|e| e.to_string());
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        return Err("Metal requires macOS and a runner built with --features metal".into());
    }
    // one constructor applies the config'd VRAM budget so a new family arm
    // can't forget it - the executor's headroom seam does the enforcing
    let make_exec = |pack: Option<&Path>| -> Result<Arc<paddock_engine::gpu::GpuExecutor>, String> {
        let exec =
            paddock_engine::gpu::GpuExecutor::with_pack(gpu, pack).map_err(|e| e.to_string())?;
        note_device_cc(&exec);
        if let Some(b) = vram_budget {
            tracing::info!(
                "VRAM budget {:.1} GiB (config vram_budget) - load gate, pools and caches keep inside it",
                b as f64 / (1u64 << 30) as f64
            );
            exec.set_vram_budget(b);
        }
        Ok(Arc::new(exec))
    };
    // The safetensors-primary arm reads the checkpoint DIRECTORY itself - no
    // GGUF exists in this lane, so it forks before the mmap below.
    //
    // The fork is on the PATH SHAPE, not on the arch string: granite serves
    // both lanes under the same `general.architecture`, so "is this a
    // directory" is the only thing that actually distinguishes them.
    // Muse Glimmer 1.5's NVFP4 directory is the exception: a zero-copy GGUF
    // view over its shards serves it through the shared gemma4 / muse arm.
    let muse_dir = arch == "muse-glimmer" && path.is_dir();
    if path.is_dir() && !muse_dir {
        if device != "cuda" {
            return Err(format!("{arch} needs cuda (got {device:?})"));
        }
        let exec = make_exec(pack)?;
        // Only nemotron and Ripple consume a sideloaded drafter in this lane;
        // granite has none and qwen4exp's head ships in its own shards.
        // Refuse one rather than serve as if it were attached.
        if mtp.is_some() && !matches!(arch, "nemotron" | "ripple") {
            return Err(format!(
                "{arch}: the safetensors lane takes no sideloaded drafter (--mtp / `mtp`)"
            ));
        }
        return match arch {
            "nemotron" => {
                let mut model =
                    paddock_engine::gpu_model::nemotron::GpuNemotron::load_dir(exec, path, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                // the official DFlash drafter is a safetensors DIR (never a
                // GGUF); lib.rs leaves `mtp` None when spec is off
                if let Some(mp) = mtp {
                    model.attach_dflash(mp).map_err(|e| e.to_string())?;
                }
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "kolibri1" => {
                let mut model = paddock_engine::gpu_model::laguna::GpuLaguna::load_kolibri_nvfp4(
                    exec, path, max_ctx,
                )
                .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "ripple" => {
                let mut model = paddock_engine::gpu_model::laguna::GpuLaguna::load_ripple_nvfp4(
                    exec, path, max_ctx,
                )
                .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                // the official DFlash2 drafter (a safetensors DIR), on the
                // same `mtp` drafter-sideload key; lib.rs leaves it None
                // when spec is off
                if let Some(dp) = mtp {
                    model.attach_dflash2(dp).map_err(|e| e.to_string())?;
                }
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "mistral5" => {
                // 2048-row passes: the routed experts' planes stream once a
                // pass, so wider passes amortize them over more rows
                let model = paddock_engine::gpu_model::mistral5::GpuMistral5::load(
                    exec, path, max_ctx, 2048,
                )
                .map_err(|e| e.to_string())?;
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "inkling2" => {
                // fp8 e4m3 K / V unless the config asks for f16
                let mut kv = paddock_engine::gpu::KvDtype::Fp8E4m3;
                apply_kv_dtype(|d| kv = d);
                // 4096-row prompt chunks: the experts stream a visit's 573 MB
                // of planes once a chunk, so twice the rows halve that a token
                // (GB10, 22.5K prompt: 7.26 -> 6.93 s) for 1.4 GiB more of
                // rings and scratch at 32K x 4
                let model = paddock_engine::gpu_model::inkling2::GpuInkling2::load(
                    exec, path, max_ctx, 4096, kv as u32,
                )
                .map_err(|e| e.to_string())?;
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "nemotron-parse" => {
                // f16 KV is the class the F64 gate passed; fp8 is not
                // measured on this lane yet, so a KV8 config serves f16 and
                // says so rather than running an unvalidated class
                let mut kv = paddock_engine::gpu::KvDtype::Fp16;
                apply_kv_dtype(|d| kv = d);
                if !matches!(kv, paddock_engine::gpu::KvDtype::Fp16) {
                    tracing::warn!(
                        "nemotron-parse: KV {kv:?} requested - serving f16 KV, the class its \
                         oracle gate passed"
                    );
                    kv = paddock_engine::gpu::KvDtype::Fp16;
                }
                let model = paddock_engine::gpu_model::nemotron_parse::GpuNemotronParse::load_dir(
                    exec, path, max_ctx, kv,
                )
                .map_err(|e| e.to_string())?;
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "granite" => {
                let mut model =
                    paddock_engine::gpu_model::granite::GpuGranite::load_dir(exec, path, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            "qwen4exp" => {
                let mut model = paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu::load_with_slots(
                    &exec,
                    path,
                    max_ctx,
                    max_batch.max(1),
                )
                .map_err(|e| e.to_string())?;
                // The head this checkpoint ships (`mtp.*`). The GGUF lane needs
                // `--mtp` because the UD export strips the block; here the
                // weights are in the shards and an operator should not have to
                // know that. Declining is not fatal - a checkpoint without the
                // block, or a pack missing the chain's entries, still serves,
                // just without speculation - but it is said out loud, because
                // a drafter that is present and unused looks exactly like one
                // that is working badly.
                // Qwen4's checkpoints attach it by default: the verify is the
                // decode tick (the exact band + the bf16 row twins) and on the
                // FP8 release the head accepts ~80% (c1 35 -> 43 tok/s).
                // Elsewhere opt-in (PADDOCK_Q4X_INFILE_MTP=1; `=0` turns it off
                // everywhere): its drafts were noise on NVIDIA's Flash-Next
                // NVFP4 export (2026-09-19: 128 drafted, 0 accepted) because
                // the head's FP8 experts rode a Q8_0 seat whose int8 scratch
                // was a 1-element stub on that lane - sized off the seats now,
                // not re-measured there.
                let infile = std::env::var("PADDOCK_Q4X_INFILE_MTP").ok();
                let want_head = match infile.as_deref() {
                    Some("0") => false,
                    Some(_) => true,
                    None => model.config().qwen4,
                };
                if model.has_in_file_mtp() && want_head {
                    match model.attach_mtp_in_file() {
                        Ok(()) => {}
                        Err(e) => eprintln!(
                            "[q4x-mtp] in-file head NOT attached ({e}) - serving without \
                             speculation"
                        ),
                    }
                }
                // the picture tower: Qwen4's FP8 release keeps `model.visual.*`
                // in BF16, bit for bit the mmproj companion's tensors - a
                // configured mmproj wins, else the checkpoint's own loads
                // unless `vision = false`
                if let Some(mp) = mmproj {
                    let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                    model.attach_vision(&mmap).map_err(|e| e.to_string())?;
                } else if model.config().qwen4
                    && qwen4_checkpoint_tower(path)
                    && std::env::var_os("PADDOCK_NO_VISION").is_none()
                {
                    model.attach_vision_hf(path).map_err(|e| e.to_string())?;
                }
                model.settle_host_mapping();
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            other => Err(format!("{other}: no safetensors-primary lane")),
        };
    }
    let map = if muse_dir {
        paddock_models::muse_view::open_nvfp4(path).map_err(|e| e.to_string())?
    } else {
        MappedGguf::open(path).map_err(|e| e.to_string())?
    };
    match arch {
        "gpt-oss" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::gpt_oss::GpuGptOss::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                Ok(Box::new(model))
            }
            other => Err(format!("gpt-oss needs cuda (got {other:?})")),
        },
        // Mistral 5 Nano off a GGUF export (unsloth's UD-Q4_K_XL: the
        // release's MXFP4 experts, Q8_0 dense planes), its MTP file and
        // mmproj sideloaded
        "mistral5" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                drop(map);
                let model = paddock_engine::gpu_model::mistral5::GpuMistral5::load_gguf(
                    exec, path, mtp, mmproj, max_ctx, 2048,
                )
                .map_err(|e| e.to_string())?;
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            other => Err(format!("mistral5 needs cuda (got {other:?})")),
        },
        // Inkling 2 Mini off a GGUF export (unsloth's mainline-layout UD
        // files): the release's NVFP4 experts repacked to its own layout, the
        // Q8_0 dense planes and expert layers on their 8-bit classes, the
        // mmproj's picture tower, the release's DSpark drafter sideloaded.
        "inkling2" => {
            match device {
                "cuda" => {
                    // the release's DSpark drafter, sideloaded on the `mtp` key:
                    // its directory (or the mtp.safetensors in it). Anything else
                    // (a drafter discovered beside the export, e.g. a GGUF one)
                    // is not a drafter this lane reads: say so, serve plain.
                    let draft = mtp.and_then(|m| {
                    let dir = if m.is_dir() { m } else { m.parent().unwrap_or(m) };
                    if dir.join("mtp.safetensors").is_file() {
                        Some(dir)
                    } else {
                        tracing::warn!(
                            mtp = %m.display(),
                            "inkling2 GGUF lane: the drafter it reads is the release's DSpark \
                             (a directory holding mtp.safetensors) - serving without speculation"
                        );
                        None
                    }
                });
                    let exec = make_exec(pack)?;
                    drop(map);
                    let mut kv = paddock_engine::gpu::KvDtype::Fp8E4m3;
                    apply_kv_dtype(|d| kv = d);
                    let model = paddock_engine::gpu_model::inkling2::GpuInkling2::load_gguf(
                        exec, path, mmproj, draft, max_ctx, 4096, kv as u32,
                    )
                    .map_err(|e| e.to_string())?;
                    Ok(Box::new(model) as Box<dyn Generator>)
                }
                other => Err(format!("inkling2 needs cuda (got {other:?})")),
            }
        }
        // Qwen3.8-Flash-Next off a llama.cpp GGUF (the Unsloth UD exports):
        // the consumer-card lane - k-quant dense planes, k-quant / i-quant
        // expert seats, host-mapped under [moe_offload] with the VRAM slot
        // cache seated from whatever the load left free, the PLE table read
        // out of the mmap. The safetensors NVFP4 lane above is untouched.
        "qwen4exp" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                drop(map);
                let mut model =
                    paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu::load_gguf_with_slots(
                        &exec,
                        path,
                        max_ctx,
                        max_batch.max(1),
                    )
                    .map_err(|e| e.to_string())?;
                // The MTP head: a separate GGUF for Flash-Next (blk.48 +
                // nextn, unsloth's mtp-*-shared-Q8_0.gguf), inside the quant
                // itself for Qwen4 (its last block) - the same loader reads
                // either. Attached before the expert cache so its planes are
                // out of the headroom that cache sizes from.
                if let Some(mp) = mtp {
                    model.attach_mtp(mp).map_err(|e| e.to_string())?;
                } else if model.has_in_file_mtp() {
                    model.attach_mtp(path).map_err(|e| e.to_string())?;
                }
                // Qwen4's tower (the Qwen3.5 geometry), ahead of the cache too
                if let Some(mp) = mmproj {
                    let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                    model.attach_vision(&mmap).map_err(|e| e.to_string())?;
                }
                let host = model.expert_host_bytes();
                if host > 0 {
                    let headroom = exec.vram_headroom().unwrap_or(0);
                    let budget = headroom.saturating_sub(512 << 20);
                    let seated = model.enable_moe_cache(budget).map_err(|e| e.to_string())?;
                    eprintln!(
                        "[q4x-moe] {:.1} GiB of experts host-mapped; slot cache on {seated} layers from {:.2} GiB headroom",
                        host as f64 / (1u64 << 30) as f64,
                        headroom as f64 / (1u64 << 30) as f64
                    );
                }
                model.settle_host_mapping();
                Ok(Box::new(model) as Box<dyn Generator>)
            }
            other => Err(format!("qwen4exp needs cuda (got {other:?})")),
        },
        // Both the dense (qwen35) and MoE (qwen35moe, e.g. Qwen3.6-35B-A3B-MTP)
        // families load through GpuQwen35 - it detects MoE from the expert_* GGUF
        // metadata, so the arch string only needs to route here.
        "qwen35" | "qwen35moe" => match device {
            "cuda" => {
                // SPEC-SERVE ELECTION: the projections REPLACE
                // (w8_min 0 / f8_dec_min 1) was priced on nospec rows only.
                // Spec verify rows (r = 8..64) are launch-bound and lose
                // measurably through the f8row wmma class, so a spec serve
                // restores the pre-REPLACE floors - the Q8 projection planes
                // stay resident (+7.67 GB) and the r<=64 band keeps its
                // faster class. Nospec serves keep the full REPLACE and its
                // VRAM win. Explicit user env always wins; the deeper fix is
                // a small-M f8 election the REPLACE default can keep, which
                // belongs in the kernel pack, not here.
                if mtp.is_some() {
                    for (k, v) in [
                        ("PADDOCK_QWEN35_W8_MIN", "64"),
                        ("PADDOCK_QWEN35_F8_DEC_MIN", "8"),
                    ] {
                        if std::env::var_os(k).is_none() {
                            // SAFETY: before model load and serving threads
                            unsafe { std::env::set_var(k, v) };
                        }
                    }
                    eprintln!(
                        "[spec-elect] qwen35 spec serve: pre-REPLACE \
projection floors restored (W8_MIN=64, F8_DEC_MIN=8) - planes resident"
                    );
                }
                let exec = make_exec(pack)?;
                let mut model = paddock_engine::gpu_model::qwen35::GpuQwen35::load_with(
                    exec, &map, max_ctx, fp8_native,
                )
                .map_err(|e| e.to_string())?;
                if let Some(mp) = mmproj {
                    let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                    model.attach_vision(&mmap).map_err(|e| e.to_string())?;
                }
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                // Drafter sideload dispatches on the companion's own arch,
                // exactly like the gemma4 arm: a "dflash" file attaches the
                // DFlash2 block-diffusion drafter (incoai/z-lab Qwen3.8),
                // anything else replays the in-file-MTP sideload path. The
                // in-file nextn head needs no companion and keeps working
                // when `mtp` is unset.
                if let Some(dp) = mtp {
                    let dmap = MappedGguf::open(dp).map_err(|e| e.to_string())?;
                    let darch = dmap
                        .gguf()
                        .metadata
                        .get("general.architecture")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned();
                    if darch == "dflash" {
                        drop(dmap);
                        model.attach_dflash(dp).map_err(|e| e.to_string())?;
                    } else {
                        return Err(format!(
                            "qwen35 drafter companion has arch {darch:?} - this family \
                             speculates from its in-file MTP head or a \"dflash\" drafter"
                        ));
                    }
                }
                Ok(Box::new(model))
            }
            other => Err(format!("qwen35 needs cuda (got {other:?})")),
        },
        // Gemma 4 (dense; 31B first). Correctness-milestone path: batch-1
        // decode + token-by-token prefill - serving lanes land with parity.
        // `muse-glimmer` (Meta Superintelligence Labs, Aug 2026) rides the same
        // family: it shares gemma4's sliding/full interleave, four-norm
        // sandwich, QK-norm and final logit softcap, and differs only in a
        // handful of file-derived constants plus an attention output gate.
        // GpuGemma4::load_with reads `general.architecture` and picks the
        // header key prefix and graph constants from it - see gemma4::Arch.
        // `diffusion-gemma` (DiffusionGemma 26B-A4B) is the same body again,
        // generating by block diffusion; the loader reads the arch and adds
        // its lane (gemma4::diffusion), the walk is gemma4's.
        "gemma4" | "muse-glimmer" | "diffusion-gemma" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                let mut model = paddock_engine::gpu_model::gemma4::GpuGemma4::load_with(
                    exec, &map, max_ctx, fp8_native,
                )
                .map_err(|e| e.to_string())?;
                // uniform with the other four families - gemma4
                // previously had no set_kv_dtype at all; the f16 direction
                // still also flows via the PADDOCK_G4_KV16 env (lib.rs), which
                // its alloc_kv keeps honoring
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                if let Some(mp) = mmproj {
                    let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                    model
                        .attach_vision_with(&mmap, max_image_tokens.map(|t| t as usize))
                        .map_err(|e| e.to_string())?;
                }
                // Two drafter classes share the `mtp` sideload key, and the
                // FILE says which: gemma-4 ships `gemma4-assistant` (an
                // EAGLE-class chained MTP head), muse-glimmer ships a
                // `dflash` block-diffusion drafter. Dispatch on the
                // checkpoint's own architecture rather than the target's, so
                // a mismatched pair fails at attach with a real message
                // instead of loading half a graph. A drafter DIRECTORY is Muse
                // Glimmer 1.5's assistant (DFlash-2 safetensors, read through
                // its view) - and so is a file inside one: the catalog names a
                // drafter by its first file.
                let dir = mtp.and_then(|p| {
                    if p.is_dir() {
                        Some(p)
                    } else {
                        p.parent()
                            .filter(|d| paddock_models::muse_view::is_dflash_dir(d))
                    }
                });
                if let Some(dp) = dir {
                    model.attach_dflash(dp).map_err(|e| e.to_string())?;
                } else if let Some(dp) = mtp {
                    let dmap = MappedGguf::open(dp).map_err(|e| e.to_string())?;
                    let darch = dmap
                        .gguf()
                        .metadata
                        .get("general.architecture")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_owned();
                    if darch == "dflash" {
                        drop(dmap);
                        model.attach_dflash(dp).map_err(|e| e.to_string())?;
                    } else {
                        model.attach_mtp(&dmap).map_err(|e| e.to_string())?;
                    }
                }
                Ok(Box::new(model))
            }
            other => Err(format!("gemma4 needs cuda (got {other:?})")),
        },
        // Laguna (poolside XS-2.1 first). Correctness-milestone path: batch-1
        // decode + token-by-token prefill via the serial loop - the batch
        // engine / paged-KV lanes land with parity, same as gemma4 did.
        // KV defaults f16 (greedy-exact); --kv-cache-dtype fp8_e4m3 is a
        // lossy opt-in (the DFlash drafter's own aux-feature KV is
        // independent and stays pinned to f16 regardless).
        "laguna" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::laguna::GpuLaguna::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                // DFlash drafter (BF16 safetensors, not a GGUF) rides the same
                // `mtp` drafter-sideload config key the other families use
                if let Some(dp) = mtp {
                    model.attach_dflash(dp).map_err(|e| e.to_string())?;
                }
                Ok(Box::new(model))
            }
            other => Err(format!("laguna needs cuda (got {other:?})")),
        },
        // Aleph Alpha's Kolibri 1 GGUF (`kolibri1`): the laguna body's Kolibri
        // flavor - NoPE full layers, sandwich norms, the sigmoid_logit_add
        // router (gpu_model/laguna). Text only; no drafter class ships for it.
        "kolibri1" => match device {
            "cuda" => {
                if mtp.is_some() {
                    return Err("kolibri1 has no drafter class to attach".into());
                }
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::laguna::GpuLaguna::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                Ok(Box::new(model))
            }
            other => Err(format!("kolibri1 GGUF needs cuda (got {other:?})")),
        },
        // Recursive's Flint GGUF (`flint`, the NVFP4 build): the laguna
        // body's Flint flavor - learned sinks, NoPE full layers, two dense
        // lead layers, W4A16 throughout (gpu_model/laguna). Text only; no
        // drafter ships for it.
        "flint" => match device {
            "cuda" => {
                if mtp.is_some() {
                    return Err("flint has no drafter class to attach".into());
                }
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::laguna::GpuLaguna::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                Ok(Box::new(model))
            }
            other => Err(format!("flint needs cuda (got {other:?})")),
        },
        // IBM Granite 4.1 (3b/8b/30b share the code - shapes come from the
        // file). Greedy-parity validated against llama.cpp on the identical
        // GGUF, and the full serving lane is in: paged KV, continuous
        // batching, chunked prefill, device sampling, captured decode graphs.
        // The GGUF second lane of the nemotron family - the
        // safetensors-primary NVFP4 arm forks pre-mmap above under arch
        // "nemotron"; this arm is what `general.architecture` in the unsloth
        // Q8_0 file actually says.
        "nemotron_h_moe" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::nemotron::GpuNemotron::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                if let Some(mp) = mtp {
                    model.attach_dflash(mp).map_err(|e| e.to_string())?;
                }
                Ok(Box::new(model))
            }
            other => Err(format!("nemotron needs cuda (got {other:?})")),
        },
        // Plain `llama` files (MiniCPM5-2B) are the granite graph with its
        // four scalars at identity - the loader reads the arch string and
        // applies the right rule, see gpu_model/granite/mod.rs.
        "granite" | "llama" => match device {
            "cuda" => {
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::granite::GpuGranite::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                // The `granite` arch serves two multimodal families off one
                // decoder, told apart by the companion file: granite-vision's
                // mmproj carries the ViT tower AND the eight DeepStack
                // projectors, granite-speech's carries the conformer + Q-Former
                // audio tower (`clip.has_audio_encoder`). Both attach calls
                // refuse the other's file and a mismatched text model, so a
                // wrong pair fails here rather than mid-prefill.
                if let Some(mp) = mmproj {
                    let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                    if mmproj_is_audio(mp) {
                        model.attach_audio(&mmap).map_err(|e| e.to_string())?;
                    } else {
                        model.attach_vision(&mmap).map_err(|e| e.to_string())?;
                    }
                }
                Ok(Box::new(model))
            }
            other => Err(format!("granite needs cuda (got {other:?})")),
        },
        // Qwen3-ASR: the llama.cpp conversion stamps arch `qwen3vl` (the
        // converter reuses that text class), with `rope.dimension_sections`
        // - but both references drive every mRoPE axis with the same
        // sequential position for text AND audio (vLLM qwen3_asr
        // get_mrope_input_positions: `arange(..).expand(3, -1)` on every
        // segment), and M-RoPE with equal axes is exactly plain 1D rope, so
        // the family decodes with plain NEOX rope. The audio tower is
        // required: bare qwen3vl (a vision checkpoint) has no family here.
        "qwen3vl" => match device {
            "cuda" => {
                let mp = mmproj.ok_or_else(|| {
                    "qwen3vl is served only as Qwen3-ASR - pass its audio mmproj \
                     (--mmproj mmproj-*.gguf)"
                        .to_string()
                })?;
                let exec = make_exec(pack)?;
                let mut model =
                    paddock_engine::gpu_model::qwen3_asr::GpuQwen3Asr::load(exec, &map, max_ctx)
                        .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                model.attach_audio(&mmap).map_err(|e| e.to_string())?;
                Ok(Box::new(model))
            }
            other => Err(format!("qwen3-asr needs cuda (got {other:?})")),
        },
        // DeepSeek-OCR family (`DeepSeek-OCR`, `DeepSeek-OCR-2`,
        // `baidu/Unlimited-OCR` - one decoder covers all three). The mmproj
        // is required: a document parser without its DeepEncoder tower can
        // only complete text, which is not a service anyone asked this model
        // for - and every prompt-mapping default assumes an image.
        // R-SWA means the fit estimate prices KV as prefill + 128 rows no
        // matter the output length; the batched lane is where that pinning,
        // the radix prefix and the tuned prefill ladder live.
        "deepseek2-ocr" => match device {
            "cuda" => {
                let mp = mmproj.ok_or_else(|| {
                    "deepseek2-ocr is a document parser - pass its vision mmproj \
                     (--mmproj mmproj-*.gguf)"
                        .to_string()
                })?;
                let exec = make_exec(pack)?;
                let mut model = paddock_engine::gpu_model::deepseek_ocr::GpuDeepseekOcr::load(
                    exec, &map, max_ctx,
                )
                .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                model.attach_vision(&mmap).map_err(|e| e.to_string())?;
                Ok(Box::new(model))
            }
            other => Err(format!("deepseek2-ocr needs cuda (got {other:?})")),
        },
        // PaddleOCR-VL 1.6 (`paddleocr`) - the Nordic/multilingual document
        // parser. The mmproj (NaViT tower + projector) is required for the
        // same reason deepseek2-ocr's is: text-only completion is not what
        // anyone deploys an OCR element recognizer for.
        "paddleocr" => match device {
            "cuda" => {
                let mp = mmproj.ok_or_else(|| {
                    "paddleocr is a document parser - pass its vision mmproj \
                     (--mmproj *mmproj*.gguf)"
                        .to_string()
                })?;
                let exec = make_exec(pack)?;
                let mut model = paddock_engine::gpu_model::paddleocr_vl::GpuPaddleOcrVl::load(
                    exec, &map, max_ctx,
                )
                .map_err(|e| e.to_string())?;
                apply_kv_dtype(|d| model.set_kv_dtype(d));
                let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
                model.attach_vision(&mmap).map_err(|e| e.to_string())?;
                Ok(Box::new(model))
            }
            other => Err(format!("paddleocr needs cuda (got {other:?})")),
        },
        other => Err(ServeError::UnsupportedArch(other.to_owned()).to_string()),
    }
}
