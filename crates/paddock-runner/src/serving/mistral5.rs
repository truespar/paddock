//! Serving a Mistral consolidated release: Mistral 5 Nano's load path (the
//! tekken tokenizer, the natively encoded v15 protocol, its reasoning ladder).

use std::path::Path;
use std::sync::Arc;

use paddock_tokenizer::GgufTokenizer;

use super::{AudioFrontend, ServeError, ServingModel, SpecReport, build_engine};

/// A stand-in for the chat template a Mistral consolidated release does not
/// ship: the routes require one, and `render_chat` encodes this family
/// natively before reading it.
const MISTRAL5_TEMPLATE: &str = "{#- Mistral 5: rendered natively (chat_template::mistral5) -#}";

/// Serve a Mistral consolidated release (`params.json`, `tekken.json`,
/// `consolidated-*.safetensors`) - Mistral 5 Nano on CUDA. The tokenizer is
/// the release's tekken, the prompt mistral_common's v15 protocol encoded
/// natively, the reasoning ladder the model settings' low / high / max.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_mistral5_dir(
    id: String,
    dir: &Path,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    vram_budget: Option<u64>,
) -> Result<ServingModel, ServeError> {
    if device != "cuda" {
        return Err(ServeError::Open(
            dir.to_path_buf(),
            "Mistral 5 serves on CUDA only".into(),
        ));
    }
    paddock_models::mistral5::Mistral5Config::read(dir)
        .map_err(|e| ServeError::Open(dir.to_path_buf(), e))?;
    let tokenizer =
        GgufTokenizer::from_tekken(dir).map_err(|e| ServeError::Tokenizer(e.to_string()))?;
    serve(
        id,
        dir,
        tokenizer,
        device,
        gpu,
        pack,
        max_ctx,
        max_batch,
        vram_budget,
        None,
        None,
    )
}

/// Serve a GGUF export of Mistral 5 Nano (llama.cpp's `nemochonk` graph,
/// unsloth's UD files): the tokenizer is the export's tekken vocabulary (the
/// release's pieces, so the release's ids), the protocol and reasoning ladder
/// the release's; the export's MTP file drafts, its mmproj reads pictures.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_mistral5_gguf(
    id: String,
    path: &Path,
    map: &paddock_models::mapped::MappedGguf,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    vram_budget: Option<u64>,
    mmproj: Option<&Path>,
    mtp: Option<&Path>,
) -> Result<ServingModel, ServeError> {
    if device != "cuda" {
        return Err(ServeError::Open(
            path.to_path_buf(),
            "Mistral 5 serves on CUDA only".into(),
        ));
    }
    paddock_models::mistral5::gguf_blocks(map.gguf())
        .map_err(|e| ServeError::Open(path.to_path_buf(), e))?;
    let tokenizer = GgufTokenizer::from_gguf_tekken(map.gguf())
        .map_err(|e| ServeError::Tokenizer(e.to_string()))?;
    serve(
        id,
        path,
        tokenizer,
        device,
        gpu,
        pack,
        max_ctx,
        max_batch,
        vram_budget,
        mmproj,
        mtp,
    )
}

/// The serving model over either source.
#[allow(clippy::too_many_arguments)]
fn serve(
    id: String,
    path: &Path,
    tokenizer: GgufTokenizer,
    device: &str,
    gpu: usize,
    pack: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
    vram_budget: Option<u64>,
    mmproj: Option<&Path>,
    mtp: Option<&Path>,
) -> Result<ServingModel, ServeError> {
    let stop_tokens = vec![paddock_models::mistral5::EOS];
    let levels: Vec<String> = crate::chat_template::mistral5::LEVELS
        .iter()
        .map(|l| (*l).to_owned())
        .collect();
    let reasoning = crate::reasoning::ReasoningCaps {
        kwarg: Some("reasoning_effort"),
        levels: levels.clone(),
        default_level: Some(crate::chat_template::mistral5::DEFAULT_LEVEL.to_owned()),
        accepted: levels,
        off: false,
        preserve: false,
        source: crate::reasoning::LadderSource::Card,
    };
    let tokenizer = Arc::new(tokenizer);
    let arch = "mistral5".to_owned();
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
        None,
        vram_budget,
        None,
        None,
        false,
    )?;
    // the picture tower loads when the release and the pack carry it; the
    // endpoint takes pictures exactly when the engine reports its budget
    let supports_vision = engine.vision_budget().is_some();
    Ok(ServingModel {
        vision_off: false,
        id,
        spec: SpecReport {
            // the MTP head drafts the spec rounds: the release's own, or the
            // export's MTP file
            heads: path.is_dir() || mtp.is_some(),
            drafter: None,
        },
        arch,
        published_sampling: None,
        engine,
        tokenizer,
        // the native encoder writes <s> itself
        bos: None,
        stop_tokens,
        chat_template: Some(MISTRAL5_TEMPLATE.to_owned()),
        task_tags: Default::default(),
        // system turns render in place, as the protocol has them
        late_system_native: true,
        qwen4_chat: false,
        mistral5_chat: true,
        tool_images: false,
        reasoning_close_nl: false,
        dialect: crate::parsers::Dialect::Mistral,
        reasoning,
        supports_vision,
        supports_audio: false,
        audio_frontend: AudioFrontend::None,
        // a picture is one `[IMG]` in the rendered prompt: the runner cuts
        // there, the engine expands it to the picture's run (served when the
        // engine reports a vision budget)
        image_pad_id: Some(paddock_models::mistral5::IMG),
        audio_pad_id: None,
        audio_inline_marker: None,
        content_tags: Vec::new(),
        audio_word_times: false,
        ocr: false,
        unlimited_ocr2: false,
        paddleocr: false,
        lightonocr: false,
        nemotron_parse: false,
        document_parser: false,
        layout: None,
        vocab_cache: std::sync::OnceLock::new(),
    })
}
