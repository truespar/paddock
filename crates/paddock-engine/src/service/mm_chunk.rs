//! The pieces of a multimodal prompt, as the serving layer hands them to the
//! engine: text, pictures, video frame pairs, audio, and the per-request
//! media directives a family may read.

use std::sync::Arc;

/// One piece of a multimodal prompt.
#[derive(Clone, Debug)]
pub enum MmChunk {
    Text(Vec<u32>),
    /// Interleaved 8-bit RGB, row-major, as decoded from the request image.
    Image {
        rgb: Vec<u8>,
        w: usize,
        h: usize,
    },
    /// Two consecutive sampled video frames (interleaved RGB8, the same
    /// size) - one temporal patch of a tower that embeds frame PAIRS (Muse
    /// Glimmer 1.5's Conv3d, kt = 2). The runner lays out everything around
    /// it (the video markers, the frame timestamps, the separators) as text;
    /// this contributes the pair's rows alone. Only a tower that ships both
    /// temporal slabs takes it; every other family refuses.
    ///
    /// `key` is the pair's store identity: the digest of its frames
    /// ([`video_pair_key`], made by the runner off the engine thread - the
    /// engine digests them itself when it is None), or for a STREAMED clip
    /// the identity of its source and place (an MP4 file's digest and the
    /// pair index). A streamed pair comes with no frames: `frames` empty,
    /// `key` set, `source` able to make them. Its rows resolve from the
    /// cached prefix or the picture store where those hold them, and only
    /// the pairs neither holds are taken from the source - decoded off the
    /// engine thread, in order, while the prompt waits its turn.
    VideoPair {
        frames: [Vec<u8>; 2],
        w: usize,
        h: usize,
        key: Option<[u8; 32]>,
        source: Option<PairRef>,
    },
    /// Mono 16 kHz f32 audio, decoded + resampled by the runner. `mel` is the
    /// clip's log-mel features when the runner already ran the host frontend
    /// (on its own thread pool, off the engine thread - the
    /// per-request mel used to serialize the batched engine's admission
    /// pipeline); None = the engine computes it (serial back-compat and any
    /// caller without the frontend). The tower always runs engine-side.
    Audio {
        samples: Vec<f32>,
        mel: Option<crate::audio::MelFeatures>,
    },
    /// Per-request media-processing directive - the class of knob vLLM
    /// carries as `mm_processor_kwargs` and SGLang as `images_config`.
    /// Contributes no rows itself. Today only the deepseek2-ocr family reads
    /// it (`Base` forces the single-image no-crop layout; multi-image is
    /// always base); every other family errors loudly rather than skipping a
    /// directive it does not understand.
    OcrCrop(OcrCropMode),
    /// Per-request smart-resize pixel budget - vLLM's
    /// `mm_processor_kwargs.{min,max}_pixels`, which the official paddleocr
    /// client sends per BLOCK CLASS (Spotting raises max to 1605632). The
    /// paddleocr family runs its own bit-exact HF-processor resize from the
    /// original pixels, so the caller's budget travels as a directive rather
    /// than a runner-side resample. A missing half keeps the family's own
    /// default (vLLM semantics). Contributes no rows; families that do not
    /// understand it error loudly (the OcrCrop precedent).
    VisionPixels {
        min_pixels: Option<u64>,
        max_pixels: Option<u64>,
    },
    /// Keep the recording for word timestamps (vLLM's `capture_ctc_timestamps`):
    /// the server aligns the transcript via `Engine::media_aligner` under `id`.
    /// No rows of its own; families without a timestamp head refuse it.
    CtcTimestamps {
        id: u64,
    },
}

/// Where a streamed clip's frame pairs come from: the runner's own decode of
/// the file, started when the engine first needs a pair and run off the
/// engine thread. The engine asks for the pairs it lacks in ascending order
/// and takes each once; the same source yields the same frames every time
/// (the pair's key stands for them).
pub trait PairSource: Send + Sync {
    /// Begin making the clip's pairs (idempotent; returns at once).
    fn start(&self);
    /// Take pair `index`'s two frames once made - None while still decoding.
    fn pair(&self, index: usize) -> Option<Result<[Vec<u8>; 2], String>>;
}

/// One pair of a [`PairSource`]'s clip.
#[derive(Clone)]
pub struct PairRef {
    pub source: Arc<dyn PairSource>,
    pub index: usize,
}

impl std::fmt::Debug for PairRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PairRef({})", self.index)
    }
}

/// A frame pair's store identity - what [`MmChunk::VideoPair::key`] carries
/// (blake3 over a domain tag, the size and both frames).
pub fn video_pair_key(a: &[u8], b: &[u8], w: usize, h: usize) -> [u8; 32] {
    crate::gpu_model::picture_store::video_pair_key(a, b, w, h)
}

/// The deepseek2-ocr family's two image-serving geometries - the reference's
/// `crop_mode` flag, SGLang's per-request `images_config.image_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OcrCropMode {
    /// One padded 1024² global view plus up to `max_tiles` 640² crops
    /// (single image only - the family default there).
    Gundam,
    /// The no-crop layout: one padded 1024² view per image.
    Base,
}
