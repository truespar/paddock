//! Vision splice: interleaved text/image prefill (the exclusive multimodal
//! path - the engine drains all slots first, so this runs single-sequence
//! in slot 0 from position 0).
//!
//! Semantics mirror llama.cpp mtmd for gemma4v exactly:
//! - the template's per-image `<|image|>` placeholder becomes
//!   `<|image>` (begin) + the encoder's soft tokens + `<image|>` (end)
//! - image rows enter the residual stream UNSCALED (ggml only multiplies
//!   token lookups by √n_embd - `ubatch.token ? sqrtf(n_embd) : 1.0`)
//! - image rows decode NON-CAUSALLY within their span
//!   (`mtmd_decode_use_non_causal` = true for gemma4v): our attention
//!   kernels take positions only as CAUSAL BOUNDS (rope is a separate
//!   pass), so image rows carry an attention-bound override = the span's
//!   last position while keeping their true positions for rope + KV writes.

use std::sync::Arc;

use cudarc::driver::CudaSlice;

use crate::gpu::GpuError;
use crate::gpu_model::prefix_cache::{BLOCK_TOKENS, cut_outside_image_spans, image_key_row};
use crate::service::MmChunk;

use super::{Arch, GpuGemma4};

/// This module serves two families and they do not share a vision tower.
/// gemma-4's is a 27-layer SigLIP (RMS norms, GEGLU, NEOX rope, 3×3 avg-pool);
/// muse-glimmer's is a 50-layer Perception Encoder (LayerNorms with bias, an
/// erf-GELU MLP, NORM rope, 32×32 window attention, channel-outer pixel
/// shuffle). They share exactly one thing - the output shape, `[n, llm_embd]`
/// rows to splice - and that is where this enum joins them.
///
/// EXHAUSTIVE on PURPOSE - no `_` arm (see [`Arch`]). A third architecture in
/// this module must not compile until someone has opened its clip graph and
/// decided which tower it gets; falling through to gemma4's would produce
/// plausible features from the wrong encoder.
/// Boxed: the two towers differ ~2x in inline size and this enum lives in the
/// model struct, so the smaller arm would carry the larger one's footprint.
pub(crate) enum VisionTower {
    Gemma4(Box<super::vision::VisionModel>),
    Muse(Box<super::muse_vision::VisionModel>),
    /// Gemma 4 12B: no tower at all - the encoder-free picture and audio
    /// embedders of a `gemma4uv` + `gemma4ua` mmproj (see `unified`)
    Unified(Box<super::unified::UnifiedEmbedder>),
}

impl VisionTower {
    /// The projector's output width, which must equal the LLM's residual width.
    pub(crate) fn llm_embd(&self) -> usize {
        match self {
            VisionTower::Gemma4(v) => v.llm_embd(),
            VisionTower::Muse(v) => v.llm_embd(),
            VisionTower::Unified(v) => v.llm_embd(),
        }
    }

    pub(crate) fn budget(&self) -> crate::generator::VisionBudget {
        match self {
            VisionTower::Gemma4(v) => v.budget(),
            VisionTower::Muse(v) => v.budget(),
            VisionTower::Unified(v) => v.budget(),
        }
    }

    /// Device bytes the tower's own weight planes hold.
    pub(crate) fn weight_bytes(&self) -> usize {
        match self {
            VisionTower::Gemma4(v) => v.weight_bytes(),
            VisionTower::Muse(v) => v.weight_bytes(),
            VisionTower::Unified(v) => v.weight_bytes(),
        }
    }

    /// Soft tokens a `w`x`h` picture will encode to, without encoding it.
    pub(crate) fn tokens_for(&self, w: usize, h: usize) -> usize {
        match self {
            VisionTower::Gemma4(v) => v.tokens_for(w, h),
            VisionTower::Muse(v) => v.tokens_for(w, h),
            VisionTower::Unified(v) => v.tokens_for(w, h),
        }
    }

    /// Preprocess + encode one RGB8 image -> (device rows, row count).
    /// Preprocessing is part of the tower, not of the caller: the two disagree
    /// on the resize filter (bilinear vs LANCZOS), on whether the image is
    /// letterboxed or stretched, and on the grid the patches come out in.
    fn encode_rgb(&self, rgb: &[u8], w: usize, h: usize) -> Result<EncodedImage, GpuError> {
        match self {
            VisionTower::Gemma4(v) => {
                let (resized, tw, th) = v.resize_rgb(rgb, w, h);
                let o = v.encode_resized(super::vision::Resized::Host(&resized), tw, th)?;
                Ok(EncodedImage {
                    embd: o.embd,
                    n_tokens: o.n_tokens,
                    ready: None,
                })
            }
            VisionTower::Muse(v) => {
                let (patches, gw, gh) = v.preprocess_rgb(rgb, w, h);
                let o = v.encode(&patches, gw, gh)?;
                Ok(EncodedImage {
                    embd: o.embd,
                    n_tokens: o.n_tokens,
                    ready: None,
                })
            }
            VisionTower::Unified(v) => {
                let (embd, n_tokens) = v.encode_picture(rgb, w, h)?;
                Ok(EncodedImage {
                    embd,
                    n_tokens,
                    ready: None,
                })
            }
        }
    }

    /// The muse tower when it embeds video frame pairs (1.5).
    fn video(&self) -> Option<&super::muse_vision::VisionModel> {
        match self {
            VisionTower::Muse(v) if v.has_video() => Some(v),
            VisionTower::Gemma4(_) | VisionTower::Muse(_) | VisionTower::Unified(_) => None,
        }
    }

    /// Soft tokens one pair of `w`x`h` frames encodes to, when this tower
    /// takes video.
    pub(crate) fn video_pair_tokens(&self, w: usize, h: usize) -> Option<usize> {
        self.video().map(|v| v.video_tokens_for(w, h))
    }

    pub(crate) fn video_budget(&self) -> Option<crate::generator::VideoBudget> {
        self.video().and_then(|v| v.video_budget())
    }

    /// Pairs of `w`x`h` frames one tower batch takes: up to [`VIDEO_UNIT_ROWS`]
    /// tower rows (two pairs at the 256-token pair cap), never past the
    /// largest picture's, the pass the plan reserves for.
    fn video_batch(&self, w: usize, h: usize) -> usize {
        self.video().map_or(1, |v| {
            (v.max_tower_rows().min(VIDEO_UNIT_ROWS) / v.video_pair_rows(w, h).max(1)).max(1)
        })
    }

    /// Frame pairs of one size through the tower as one batch: one output per
    /// pair, in order. The frames are preprocessed on scoped threads - two
    /// LANCZOS resizes a pair is host work the batch would otherwise wait on
    /// serially.
    fn encode_video_pairs(
        &self,
        pairs: &[(&[u8], &[u8])],
        w: usize,
        h: usize,
    ) -> Result<Vec<EncodedImage>, GpuError> {
        let v = self
            .video()
            .ok_or_else(|| GpuError::Driver("this tower takes no video".into()))?;
        let pre: Vec<(Vec<f32>, usize, usize)> = std::thread::scope(|s| {
            let hs: Vec<_> = pairs
                .iter()
                .map(|&(a, b)| s.spawn(move || v.preprocess_video_pair(a, b, w, h)))
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("frame preprocessing panicked"))
                .collect()
        });
        let (gw, gh) = (pre[0].1, pre[0].2);
        let patches: Vec<f32> = pre.into_iter().flat_map(|(p, _, _)| p).collect();
        Ok(v.encode_video_pairs(&patches, gw, gh, pairs.len())?
            .into_iter()
            .map(|o| EncodedImage {
                embd: o.embd,
                n_tokens: o.n_tokens,
                ready: None,
            })
            .collect())
    }

    /// The executor a side-stream tower runs on (the muse tower's own, a
    /// least-priority sibling of the model's), or None for a tower on the
    /// compute stream.
    pub(crate) fn side_exec(&self) -> Option<&std::sync::Arc<crate::gpu::GpuExecutor>> {
        match self {
            VisionTower::Muse(v) if v.side_stream => Some(v.exec()),
            VisionTower::Gemma4(_) | VisionTower::Muse(_) | VisionTower::Unified(_) => None,
        }
    }

    /// The unified embedder's audio half, when this tower is one and serves
    /// audio.
    fn audio(&self) -> Option<&super::unified::UnifiedEmbedder> {
        match self {
            VisionTower::Unified(v) if v.has_audio() => Some(v),
            VisionTower::Gemma4(_) | VisionTower::Muse(_) | VisionTower::Unified(_) => None,
        }
    }
}

/// Tower rows a video unit encodes at most. A unit is what live streams wait
/// on between their tokens while a clip encodes, and past ~8K rows the
/// tower's GEMMs are already saturated: four 1080p pairs a unit run 0.318 s a
/// pair, two 0.329 s, one 0.354 s - two pairs keep 97% of the throughput at
/// half the four-pair unit's ~1.3 s stall.
const VIDEO_UNIT_ROWS: usize = 8192;

/// One tower's output rows, whichever tower produced them - the only shape the
/// splice below cares about. `ready` is set when a side-stream tower wrote
/// them: the compute stream must not read them before it fires.
pub(crate) struct EncodedImage {
    pub embd: CudaSlice<f32>,
    pub n_tokens: usize,
    pub ready: Option<std::sync::Arc<cudarc::driver::CudaEvent>>,
}

/// One prefill row of the interleaved stream.
enum Row {
    Token(u32),
    /// (image index, row within that image's encoded embeddings)
    Image(usize, usize),
    /// a clip frame - causal, encoded per pass from the clip's row span
    Audio,
}

/// One picture prompt's prefill, planned by [`GpuGemma4::mm_job_begin`] and
/// resumable between units ([`GpuGemma4::mm_job_unit`]): the stepped lane
/// holds these between scheduler ticks.
pub(crate) struct MmJob {
    pub(crate) slot: usize,
    /// the request's own chunks, moved in - the pictures and clips are read
    /// from here when their pass comes up
    chunks: Vec<MmChunk>,
    /// chunk index of picture k / clip k
    img_chunk: Vec<usize>,
    /// picture k's store key
    pic_keys: Vec<crate::gpu_model::picture_store::PictureKey>,
    clip_chunk: Vec<usize>,
    /// soft tokens of picture k
    n_tok: Vec<usize>,
    rows: Vec<Row>,
    keys: Vec<u32>,
    img_spans: Vec<(usize, usize)>,
    clip_spans: Vec<(usize, usize)>,
    /// the absolute position of picture k's last soft token
    span_end: Vec<usize>,
    /// the arch's pictures attend through their span (`picture_bidirectional`)
    bidir: bool,
    cut: Option<usize>,
    /// (end row, a checkpoint lands here) for every pass still to run
    passes: std::collections::VecDeque<(usize, bool)>,
    /// rows [0, base) are in the slot's KV
    base: usize,
    /// the current pass's pictures, once its tower unit ran
    pictures: Option<Vec<Option<std::sync::Arc<EncodedImage>>>>,
    /// the current pass's pictures encoded so far, while its tower work
    /// spans several units (held, so the store cannot evict them meanwhile)
    pending: Option<Vec<Option<std::sync::Arc<EncodedImage>>>>,
    /// a streamed clip's frames (picture k), made by its source for a pair
    /// neither the prefix nor the store holds - until encoded
    remade: std::collections::HashMap<usize, [Vec<u8>; 2]>,
}

impl MmJob {
    /// The last unit was a tower call: the current pass's pictures are
    /// encoded and the pass itself is still to run.
    pub(crate) fn towered(&self) -> bool {
        self.pictures.is_some()
    }
}

/// FNV-1a over the raw image bytes (dims folded in by the caller).
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl GpuGemma4 {
    pub fn attach_vision(
        &mut self,
        map: &paddock_models::mapped::MappedGguf,
    ) -> Result<(), GpuError> {
        self.attach_vision_with(map, None)
    }

    /// Soft-token rows of the largest picture the attached tower emits.
    pub(crate) fn max_picture_rows(&self) -> usize {
        self.vision
            .as_ref()
            .map_or(0, |v| v.budget().max_tokens as usize)
    }

    /// How far one picture longer than an SWA sub-span `span` runs past it:
    /// the ring's picture allowance. The sub-span cutter never splits a
    /// picture, so anything longer than a span is a sub-span on its own -
    /// 0 for gemma4's 280-token pictures, a whole extra span for muse's 4096.
    pub(crate) fn picture_overshoot(&self, span: usize) -> usize {
        self.max_picture_rows().saturating_sub(span)
    }

    /// The narrowest prefill pass: one serving tick, and never less than one
    /// whole picture (its rows prefill together).
    pub(crate) fn pass_floor(&self) -> usize {
        super::forward::pf_rows_floor().max(self.max_picture_rows().next_multiple_of(128))
    }

    /// `attach_vision` plus the endpoint's resolved options. `max_image_tokens`
    /// is the per-image soft-token ceiling from `servers/<port>.toml`; None
    /// keeps the checkpoint's published budget. Only the gemma4 tower reads
    /// it - muse-glimmer sizes from its own grid - and the runner says so
    /// rather than letting the field look effective when it is not.
    pub fn attach_vision_with(
        &mut self,
        map: &paddock_models::mapped::MappedGguf,
        max_image_tokens: Option<usize>,
    ) -> Result<(), GpuError> {
        self.attach_media(map, max_image_tokens, true)
    }

    /// [`Self::attach_vision_with`], and whether a unified mmproj's audio
    /// half is served (`false` = the endpoint's `audio = false`; every other
    /// mmproj carries no audio and ignores it).
    pub fn attach_media(
        &mut self,
        map: &paddock_models::mapped::MappedGguf,
        max_image_tokens: Option<usize>,
        audio: bool,
    ) -> Result<(), GpuError> {
        // one picture prefills in one pass, and no pass is wider than PF_ROWS
        let max_image_tokens = max_image_tokens.map(|t| t.min(super::forward::PF_ROWS));
        // The tower is elected by the TEXT model's arch, not by the mmproj's
        // projector string: they must agree, and the text side is what already
        // decided every other constant. The one exception is inside gemma4:
        // the 12B's text file is plain gemma4 and only its mmproj says it is
        // the encoder-free (`gemma4uv`) checkpoint.
        let vm = match self.hp.arch {
            Arch::Gemma4 if super::unified::is_unified(map) => {
                let u = super::unified::UnifiedEmbedder::load(
                    self.exec.clone(),
                    map,
                    max_image_tokens,
                    audio,
                )?;
                if u.has_audio() && (self.aud_beg_id.is_none() || self.aud_end_id.is_none()) {
                    return Err(GpuError::Driver(
                        "vocab lacks the <|audio>/<audio|> markers - not the 12B's text file"
                            .into(),
                    ));
                }
                VisionTower::Unified(Box::new(u))
            }
            // DiffusionGemma's config carries Gemma 4's vision config verbatim
            // (27 layers, 1152 wide, 280 tokens); its processor is
            // Gemma4Processor. No mmproj ships for it yet, but the tower
            // class is the same one.
            Arch::Gemma4 | Arch::DiffusionGemma => VisionTower::Gemma4(Box::new(
                super::vision::VisionModel::load(self.exec.clone(), map, max_image_tokens)?,
            )),
            // muse's tower encodes on a least-priority sibling stream, beside
            // the decode ticks instead of in place of them (its units are
            // the heaviest of any family: whole 4096-token pictures, video
            // pairs by the hundred)
            Arch::MuseGlimmer => {
                let side = paddock_models::dev_var_os!("PADDOCK_MUSE_TOWER_MAIN").is_none();
                let exec = if side {
                    Arc::new(self.exec.sibling()?)
                } else {
                    self.exec.clone()
                };
                let mut v = super::muse_vision::VisionModel::load(exec, map)?;
                v.side_stream = side;
                VisionTower::Muse(Box::new(v))
            }
        };
        if vm.llm_embd() != self.hp.n_embd {
            return Err(GpuError::Driver(format!(
                "mmproj projects to {} but the model embd is {}",
                vm.llm_embd(),
                self.hp.n_embd
            )));
        }
        if self.img_beg_id.is_none() || self.img_end_id.is_none() {
            let (b, e) = super::image_markers(self.hp.arch);
            return Err(GpuError::Driver(format!(
                "vocab lacks the {b}/{e} markers - not a {} vision model",
                self.hp.arch.key()
            )));
        }
        // The tower is WEIGHTS, and it loads after the loader snapshotted the
        // weights line - so without this its ~1 GiB was reported as
        // `scratch_mem` (model_mem - weights - kv, a derived remainder), which
        // is how a gemma4 memory ledger came to show "7.33 GiB of scratch" and
        // read as impossible. Same correction the DFlash drafter makes.
        self.weights_bytes = Some(self.weights_bytes.unwrap_or(0) + vm.weight_bytes() as u64);
        self.vision = Some(vm);
        Ok(())
    }

    /// The prefix radix's identity of one picture (its image-row keys): the
    /// first 8 bytes of the picture store's 256-bit digest of the same bytes
    /// and dims, so one pass over the picture serves both - and the two can
    /// only disagree on a 64-bit collision.
    fn picture_hash(key: &crate::gpu_model::picture_store::PictureKey) -> u64 {
        u64::from_le_bytes(key[..8].try_into().expect("a 32-byte digest"))
    }

    /// Borrow the encoded picture, from the picture store when its bytes were
    /// encoded before and through the tower otherwise. The store is the only
    /// owner - a hit used to allocate and copy the rows, and a miss kept a
    /// second copy for the cache, whose 16 entries were bounded by count (a
    /// muse picture is 109 MB) and kept each picture's raw RGB for an exact
    /// compare.
    fn encode_picture(
        &mut self,
        key: crate::gpu_model::picture_store::PictureKey,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<std::sync::Arc<EncodedImage>, GpuError> {
        if let Some(p) = self.pictures.get(&key) {
            return Ok(p);
        }
        let vision = self
            .vision
            .as_ref()
            .ok_or_else(|| GpuError::Driver("no mmproj attached".into()))?;
        let out = vision.encode_rgb(rgb, w, h)?;
        let out = self
            .adopt(vec![out])?
            .pop()
            .expect("one picture in, one out");
        let bytes = (out.embd.len() * std::mem::size_of::<f32>()) as u64;
        Ok(self.pictures.insert(key, out, bytes))
    }

    /// A side-stream tower's rows, handed to the compute stream: copied into
    /// buffers allocated there - the tower stream waiting for that
    /// allocation - so every reader and the eventual free stay in the
    /// compute stream's order, with the event that marks them written. The
    /// tower's own buffers are freed in its stream's order, after the copies.
    /// A tower on the compute stream hands its rows over as they are.
    fn adopt(&self, outs: Vec<EncodedImage>) -> Result<Vec<EncodedImage>, GpuError> {
        let Some(t) = self.vision.as_ref().and_then(VisionTower::side_exec) else {
            return Ok(outs);
        };
        let mut bufs = Vec::with_capacity(outs.len());
        for o in &outs {
            bufs.push(self.exec.alloc(o.embd.len())?);
        }
        let allocated = self.exec.record_event()?;
        t.wait_event(&allocated)?;
        for (o, b) in outs.iter().zip(bufs.iter_mut()) {
            t.copy_region(&o.embd, 0, b, 0, o.embd.len())?;
        }
        let ready = std::sync::Arc::new(t.record_event()?);
        Ok(outs
            .into_iter()
            .zip(bufs)
            .map(|(o, embd)| EncodedImage {
                embd,
                n_tokens: o.n_tokens,
                ready: Some(ready.clone()),
            })
            .collect())
    }

    /// The job's next pass can run without waiting: every picture it splices
    /// is written (a side-stream tower's event has fired).
    pub(crate) fn mm_job_ready(&self, job: &MmJob) -> bool {
        // no pictures after a tower unit = a streamed clip's frames still
        // decoding
        job.pictures.as_ref().is_some_and(|ps| {
            ps.iter()
                .flatten()
                .all(|p| p.ready.as_ref().is_none_or(|e| self.exec.event_done(e)))
        })
    }

    /// The plan's charges for image input, which allocates on demand and so
    /// was never in it: one tower pass at the largest picture the tower emits,
    /// MEASURED by a profile run at load (a blank max-size picture through
    /// the tower, its pool high-water read - ~0.2 GB on gemma4's 280-token
    /// grid, ~2 GB on muse's 4096), and the picture store's byte budget at the
    /// widest pass the ladder can elect.
    pub(crate) fn vision_reserves(&self) -> Result<Vec<crate::kv_plan::Reserve>, GpuError> {
        let Some(v) = self.vision.as_ref() else {
            return Ok(Vec::new());
        };
        let side = ((v.budget().max_pixels as f64).sqrt() as usize).max(1);
        let blank = vec![0u8; side * side * 3];
        // a side-stream tower runs (and synchronizes) on its own executor
        let (_, tower) = v
            .side_exec()
            .unwrap_or(&self.exec)
            .pool_peak_during(|| v.encode_rgb(&blank, side, side))?;
        let widest = super::forward::pf_rows(self.max_ctx).max(self.pass_floor());
        Ok(vec![
            crate::kv_plan::Reserve::new("vision tower pass", tower),
            crate::kv_plan::Reserve::new("picture store", self.picture_budget_bytes(widest)),
        ])
    }

    /// What the picture store may hold: two prefill passes of picture rows -
    /// the one in flight and one for reuse (a repeated conversation prefix is
    /// the radix KV cache's job, not this one's).
    pub(crate) fn picture_budget_bytes(&self, pass_rows: usize) -> u64 {
        (2 * pass_rows * self.hp.n_embd * std::mem::size_of::<f32>()) as u64
    }

    /// Exclusive multimodal prefill: encode every image, splice
    /// begin + soft tokens + end around each, prefill the whole stream from
    /// position 0 (slot 0), return the last row's logits and the ROW COUNT.
    ///
    /// The row count goes back to the caller rather than staying an internal
    /// cursor because the serial engine reports usage from it - text tokens
    /// alone under-count an image prompt by an order of magnitude.
    pub(crate) fn multimodal_prefill(
        &mut self,
        chunks: &[MmChunk],
    ) -> Result<(Vec<f32>, usize), GpuError> {
        let (logits, rows) = self.multimodal_prefill_slot(0, chunks)?;
        self.pos = rows;
        Ok((logits, rows))
    }

    /// The mm prefill against batch slot `slot` (S8 shape, qwen35 parity).
    /// Returns the last row's logits and the total row count - image rows
    /// included, so it differs from the prompt's token count and the service
    /// must use it as the slot's KV position.
    ///
    /// PREFIX CACHING APPLIES here, keyed on content rather than on
    /// row tokens: every image row carries the same placeholder, so a radix
    /// keyed on the row stream would serve one picture's KV for another. Text
    /// rows key as themselves and image rows key off the picture's content hash
    /// - see [`crate::gpu_model::prefix_cache::image_key_row`]. That is what
    ///   makes the document workload work: same page, many questions, and every
    ///   turn after the first resumes past the whole picture rather than
    ///   re-prefilling its soft tokens.
    ///
    /// gemma4v is the awkward one, and the reason granite went first. Its image
    /// rows decode NON-CAUSALLY: each attends to its span's last position, so a
    /// resume landing strictly inside a picture would re-prefill rows whose
    /// attention bound points at keys the adopted blocks already hold under a
    /// different write order. Rather than reason about whether that is benign,
    /// no CHECKPOINT is ever attached inside an image span - and since a resume
    /// position is exactly a checkpoint position, mid-span resumes cannot occur
    /// at all. See [`Self::mm_prefix_cut`].
    pub(crate) fn multimodal_prefill_slot(
        &mut self,
        slot: usize,
        chunks: &[MmChunk],
    ) -> Result<(Vec<f32>, usize), GpuError> {
        // the stepped lane's pass plan, so a prompt prefills the same rows
        // in the same passes whichever path admitted it
        let rows = self.mm_step_rows();
        let mut job = self.mm_job_begin(slot, chunks.to_vec(), rows)?;
        loop {
            if let Some(done) = self.mm_job_unit(&mut job)? {
                return Ok(done);
            }
        }
    }

    /// Plan one picture prompt on `slot`: the row layout, the prefix resume
    /// (which adopts the cached pages), the slot's pages for the whole
    /// prompt and the passes - at most `pass_rows` apart and never inside a
    /// picture. Nothing is prefilled yet; [`Self::mm_job_unit`] runs it a
    /// unit at a time. The blocking entry and the stepped lane (`mm_steps`)
    /// both go through here, so the two cannot drift.
    pub(crate) fn mm_job_begin(
        &mut self,
        slot: usize,
        chunks: Vec<MmChunk>,
        pass_rows: usize,
    ) -> Result<MmJob, GpuError> {
        if self.vision.is_none() {
            return Err(GpuError::Driver("no mmproj attached".into()));
        }
        assert!(
            slot < self.n_slots.max(1),
            "slot {slot} >= enabled {}",
            self.n_slots
        );
        let (beg, end) = (
            self.img_beg_id.expect("markers checked at vision attach"),
            self.img_end_id.expect("markers checked at vision attach"),
        );

        // pass 1: each picture's radix identity and soft-token count - from
        // the resize alone, so the whole layout is known before any picture
        // is encoded (each is encoded when the pass that splices it comes up)
        let mut img_chunk: Vec<usize> = Vec::new();
        let mut n_tok: Vec<usize> = Vec::new();
        let mut hashes: Vec<u64> = Vec::new();
        // each picture's store key, digested once here
        let mut pic_keys: Vec<crate::gpu_model::picture_store::PictureKey> = Vec::new();
        // clips (the 12B's audio): samples, frames, and a content hash for
        // the radix keys - frames are encoded per pass, a clip never whole
        let mut clip_chunk: Vec<usize> = Vec::new();
        let mut clip_rows: Vec<usize> = Vec::new();
        let mut clip_hashes: Vec<u64> = Vec::new();
        {
            let vision = self
                .vision
                .as_ref()
                .ok_or_else(|| GpuError::Driver("no mmproj attached".into()))?;
            for (ci, ch) in chunks.iter().enumerate() {
                match ch {
                    MmChunk::Image { rgb, w, h } => {
                        img_chunk.push(ci);
                        n_tok.push(vision.tokens_for(*w, *h));
                        let key = crate::gpu_model::picture_store::picture_key(rgb, *w, *h);
                        hashes.push(Self::picture_hash(&key));
                        pic_keys.push(key);
                    }
                    // a frame pair is a picture without the picture markers:
                    // the runner lays out the video markers and timestamps
                    // around it as text
                    MmChunk::VideoPair {
                        frames,
                        w,
                        h,
                        key,
                        source,
                    } => {
                        let n = vision.video_pair_tokens(*w, *h).ok_or_else(|| {
                            GpuError::Driver(
                                "this endpoint takes no video (Muse Glimmer 1.5's tower embeds \
                                 frame pairs)"
                                    .into(),
                            )
                        })?;
                        // a streamed pair comes keyed, without its frames,
                        // with a source that makes them when a pass needs them
                        let streamed = frames.iter().all(|f| f.is_empty());
                        if streamed && (key.is_none() || source.is_none()) {
                            return Err(GpuError::Driver(
                                "a video frame pair without frames needs its key and source".into(),
                            ));
                        }
                        if !streamed && frames.iter().any(|f| f.len() != w * h * 3) {
                            return Err(GpuError::Driver(format!(
                                "a video frame pair is not two {w}x{h} RGB frames"
                            )));
                        }
                        img_chunk.push(ci);
                        n_tok.push(n);
                        let key = key.unwrap_or_else(|| {
                            crate::gpu_model::picture_store::video_pair_key(
                                &frames[0], &frames[1], *w, *h,
                            )
                        });
                        hashes.push(Self::picture_hash(&key));
                        pic_keys.push(key);
                    }
                    MmChunk::Audio { samples, .. } => {
                        if vision.audio().is_none() {
                            return Err(GpuError::Driver(
                                "this endpoint serves no audio input (the 12B's unified \
                                 mmproj, audio on, is the only gemma4 that takes clips)"
                                    .into(),
                            ));
                        }
                        let n = super::unified::UnifiedEmbedder::audio_rows(samples.len());
                        if n == 0 {
                            return Err(GpuError::Driver("an empty audio clip".into()));
                        }
                        clip_chunk.push(ci);
                        clip_rows.push(n);
                        // the f32 bits, salted so a clip never keys like a picture
                        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
                        clip_hashes.push(hash_bytes(&bytes) ^ 0xa0d1_0c11_95a3_5eed);
                    }
                    _ => {}
                }
            }
        }
        // pass 2: the interleaved row stream, and the radix key vector beside
        // it - one key per row, image rows keyed on content (see the doc above)
        let mut rows: Vec<Row> = Vec::new();
        let mut keys: Vec<u32> = Vec::new();
        // soft-token row range of each picture, for the mid-span guard
        let mut img_spans: Vec<(usize, usize)> = Vec::new();
        let mut img_k = 0usize;
        // clip frame row ranges (causal: they never bound a pass or a cut)
        let mut clip_spans: Vec<(usize, usize)> = Vec::new();
        for ch in &chunks {
            match ch {
                MmChunk::Text(ids) => {
                    rows.extend(ids.iter().map(|&t| Row::Token(t)));
                    keys.extend_from_slice(ids);
                }
                MmChunk::Image { .. } => {
                    rows.push(Row::Token(beg));
                    keys.push(beg);
                    let first = rows.len();
                    let n = n_tok[img_k];
                    rows.extend((0..n).map(|r| Row::Image(img_k, r)));
                    keys.extend((0..n).map(|r| image_key_row(hashes[img_k], r)));
                    img_spans.push((first, first + n));
                    rows.push(Row::Token(end));
                    keys.push(end);
                    img_k += 1;
                }
                MmChunk::VideoPair { .. } => {
                    let first = rows.len();
                    let n = n_tok[img_k];
                    rows.extend((0..n).map(|r| Row::Image(img_k, r)));
                    keys.extend((0..n).map(|r| image_key_row(hashes[img_k], r)));
                    img_spans.push((first, first + n));
                    img_k += 1;
                }
                MmChunk::Audio { .. } => {
                    let k = clip_spans.len();
                    let (b, e) = (
                        self.aud_beg_id.expect("markers checked at audio attach"),
                        self.aud_end_id.expect("markers checked at audio attach"),
                    );
                    rows.push(Row::Token(b));
                    keys.push(b);
                    let first = rows.len();
                    let n = clip_rows[k];
                    rows.extend((0..n).map(|_| Row::Audio));
                    keys.extend((0..n).map(|r| image_key_row(clip_hashes[k], r)));
                    clip_spans.push((first, first + n));
                    rows.push(Row::Token(e));
                    keys.push(e);
                }
                MmChunk::OcrCrop(_) => {
                    return Err(GpuError::Driver(
                        "OCR crop directive on gemma4 - routing bug".into(),
                    ));
                }
                MmChunk::CtcTimestamps { .. } => {
                    return Err(GpuError::Driver(
                        "CTC timestamp directive on gemma4 - routing bug".into(),
                    ));
                }
                MmChunk::VisionPixels { .. } => {
                    return Err(GpuError::Driver(
                        "pixel-budget directive on gemma4 - routing bug".into(),
                    ));
                }
            }
        }
        debug_assert_eq!(rows.len(), keys.len(), "one radix key per prefill row");
        if rows.is_empty() {
            return Err(GpuError::Driver("empty multimodal prompt".into()));
        }
        if rows.len() > self.max_ctx {
            return Err(GpuError::Driver(format!(
                "multimodal prompt is {} rows but max_ctx is {}",
                rows.len(),
                self.max_ctx
            )));
        }

        // image spans (for the non-causal attention-bound override):
        // span_end[i] = the absolute position of image i's last soft token
        let mut span_end = vec![0usize; n_tok.len()];
        for (pos, row) in rows.iter().enumerate() {
            if let Row::Image(i, _) = row {
                span_end[*i] = pos;
            }
        }

        // Same admission shape as the text path (batch.rs): clear, try to
        // resume, then grow the table to cover the whole prompt. `start` is a
        // block-aligned row count already resident in KV - 0 on a cold prompt.
        self.gpool_clear_slot(slot);
        // `keys` are cache keys (image spans hash into them), not token ids,
        // so the DFlash coverage trim `prefix_resume` runs would compare two
        // different id spaces: the slot's coverage goes first. A checkpoint
        // cut from these same keys still restores the drafter's window in
        // the resume (its digest is over the keys).
        self.dflash_clear_slot(slot);
        let start = self.prefix_resume(slot, &keys)?;
        self.ensure_global_rows(&[slot as u32], &[(rows.len() - 1) as u32])?;
        // A bidirectional picture (gemma4v) constrains everything below to
        // whole pictures; a causal one (muse-glimmer) is rows like any other.
        let bidir = self.hp.picture_bidirectional();
        let (cut, head) = if bidir {
            (self.mm_prefix_cut(rows.len(), start, &img_spans), None)
        } else {
            // causal pictures also checkpoint where the last picture ends -
            // the same picture asked about again resumes past it rather than
            // only at this prompt's own end, which a new question never
            // matches. A few of the picture's last rows may fall after the
            // boundary; the resume re-splices them from the picture store.
            let end_cut = img_spans
                .last()
                .map(|&(_, e)| e / BLOCK_TOKENS * BLOCK_TOKENS)
                .filter(|&c| c > start && c >= BLOCK_TOKENS && c < rows.len());
            let cut = self.prefix_cut(rows.len(), start);
            (
                cut,
                end_cut.filter(|&c| self.prefix.is_some() && Some(c) != cut),
            )
        };
        // resume: rows [0, start) are already in KV, so the tail starts there
        // and `base` stays ABSOLUTE - positions, rope and the non-causal
        // attention bounds are all indexed off the full prompt, not the tail.
        // Passes end at most `pass_rows` apart, on the head checkpoint, and -
        // for a bidirectional picture - NEVER inside one: its rows attend to
        // its last row, so a pass that ended mid-picture had its first rows
        // reading KV rows the next pass had not written yet - whatever the
        // slot held before (found with two different prior prompts: the
        // straddling prefill's logits moved by up to 3.2). The pass floor
        // keeps one whole picture inside a pass.
        let passes = crate::gpu_model::prefix_cache::mm_pass_ends(
            start,
            rows.len(),
            head.as_slice(),
            if bidir { &img_spans } else { &[] },
            pass_rows.min(self.pf_rows),
        )
        .into_iter()
        .collect();
        Ok(MmJob {
            slot,
            chunks,
            img_chunk,
            pic_keys,
            clip_chunk,
            n_tok,
            rows,
            keys,
            img_spans,
            clip_spans,
            span_end,
            bidir,
            cut,
            passes,
            base: start,
            pictures: None,
            pending: None,
            remade: std::collections::HashMap::new(),
        })
    }

    /// One unit of a planned picture prompt: the next pass's pictures (a
    /// tower call), or the pass itself. A pass whose pictures all come from
    /// the picture store runs in the same unit. Returns the last row's
    /// logits and the prompt's row count once the last pass has run.
    pub(crate) fn mm_job_unit(
        &mut self,
        job: &mut MmJob,
    ) -> Result<Option<(Vec<f32>, usize)>, GpuError> {
        if job.pictures.is_none() && self.mm_job_tower(job)? {
            return Ok(None);
        }
        if job.pictures.is_none() {
            // a streamed clip's frames are decoding off this thread
            std::thread::sleep(std::time::Duration::from_millis(1));
            return Ok(None);
        }
        let mut done = self.mm_jobs_pass(&mut [job])?;
        Ok(done.pop().flatten())
    }

    /// The pictures the job's next pass splices - every one it overlaps (a
    /// whole one, or, for causal pictures, the rest of one a resume landed
    /// inside) - encoded, or borrowed from the picture store, and held until
    /// the pass ends; a prompt's pictures are never all held at once. True
    /// when a tower actually ran (a store miss): the expensive unit, which
    /// ends a scheduler step.
    ///
    /// One tower call a unit: a picture, or a batch of video frame pairs
    /// (consecutive misses of one size, up to the largest picture's tower
    /// rows). A pass that needs more - a video pass holds several pairs -
    /// keeps what it has in `pending` and finishes in later units, so no
    /// single unit stalls the scheduler for more than one tower call.
    pub(crate) fn mm_job_tower(&mut self, job: &mut MmJob) -> Result<bool, GpuError> {
        let base = job.base;
        let (end, _) = *job
            .passes
            .front()
            .ok_or_else(|| GpuError::Driver("a finished picture prompt stepped again".into()))?;
        let mut pictures = job
            .pending
            .take()
            .unwrap_or_else(|| vec![None; job.n_tok.len()]);
        let mut towered = false;
        let mut more = false;
        // the batch: (picture index) of consecutive same-size pair misses
        let mut batch: Vec<usize> = Vec::new();
        let mut batch_dims = (0usize, 0usize);
        let mut batch_cap = 0usize;
        for (k, &(s0, e0)) in job.img_spans.iter().enumerate() {
            if s0 >= end || e0 <= base || pictures[k].is_some() {
                continue;
            }
            let key = job.pic_keys[k];
            if let Some(p) = self.pictures.get(&key) {
                pictures[k] = Some(p);
                continue;
            }
            match &job.chunks[job.img_chunk[k]] {
                MmChunk::Image { rgb, w, h } => {
                    if towered || !batch.is_empty() {
                        more = true;
                        continue;
                    }
                    towered = true;
                    let p = self.encode_picture(key, rgb, *w, *h)?;
                    pictures[k] = Some(p);
                }
                MmChunk::VideoPair {
                    w,
                    h,
                    frames,
                    source,
                    ..
                } => {
                    if towered {
                        more = true;
                        continue;
                    }
                    // a streamed pair the store does not hold: its frames
                    // from the clip's source, which decodes off this thread
                    // - the prompt waits its turn meanwhile (not ready)
                    if frames[0].is_empty() && !job.remade.contains_key(&k) {
                        let r = source.as_ref().expect("checked when the job began");
                        match r.source.pair(r.index) {
                            Some(Ok(f)) => {
                                if f.iter().any(|x| x.len() != w * h * 3) {
                                    return Err(GpuError::Driver(format!(
                                        "a streamed video pair is not two {w}x{h} RGB frames"
                                    )));
                                }
                                job.remade.insert(k, f);
                            }
                            Some(Err(e)) => return Err(GpuError::Driver(e)),
                            None => {
                                r.source.start();
                                more = true;
                                continue;
                            }
                        }
                    }
                    if batch.is_empty() {
                        batch_dims = (*w, *h);
                        batch_cap = self.vision.as_ref().map_or(1, |v| v.video_batch(*w, *h));
                    }
                    if batch_dims == (*w, *h) && batch.len() < batch_cap {
                        batch.push(k);
                    } else {
                        more = true;
                    }
                }
                _ => unreachable!("img_chunk indexes pictures and frame pairs"),
            }
        }
        if !batch.is_empty() {
            towered = true;
            let (w, h) = batch_dims;
            let vision = self
                .vision
                .as_ref()
                .ok_or_else(|| GpuError::Driver("no mmproj attached".into()))?;
            let pairs: Vec<(&[u8], &[u8])> = batch
                .iter()
                .map(|&k| match &job.chunks[job.img_chunk[k]] {
                    MmChunk::VideoPair { frames, .. } => {
                        let f = job.remade.get(&k).unwrap_or(frames);
                        (&f[0][..], &f[1][..])
                    }
                    _ => unreachable!("the batch holds frame pairs"),
                })
                .collect();
            let outs = vision.encode_video_pairs(&pairs, w, h)?;
            for k in &batch {
                job.remade.remove(k);
            }
            let outs = self.adopt(outs)?;
            for (&k, o) in batch.iter().zip(outs) {
                let bytes = (o.embd.len() * std::mem::size_of::<f32>()) as u64;
                pictures[k] = Some(self.pictures.insert(job.pic_keys[k], o, bytes));
            }
        }
        for (k, p) in pictures.iter().enumerate() {
            if let Some(p) = p
                && p.n_tokens != job.n_tok[k]
            {
                return Err(GpuError::Driver(format!(
                    "picture {k} encoded to {} soft tokens where its resize planned {} - \
                     the layout would splice it wrong",
                    p.n_tokens, job.n_tok[k]
                )));
            }
        }
        if more {
            // (towered false: only a streamed clip's frames still decoding
            // held the pass back - the job is not ready until they are)
            job.pending = Some(pictures);
            return Ok(towered);
        }
        job.pictures = Some(pictures);
        Ok(towered)
    }

    /// Rows of the job's next pass.
    pub(crate) fn mm_job_next_rows(job: &MmJob) -> usize {
        job.passes.front().map_or(0, |&(end, _)| end - job.base)
    }

    /// The next pass of every job given, as ONE prefill pass: each job's rows
    /// are a run on its own slot (per-row slots, positions and attention
    /// bounds), so several prompts' tails - resumed past their pictures -
    /// share one walk of the weights. Every job's pictures must be encoded
    /// (`mm_job_tower`). Per job: `Some((logits, rows))` once its last pass
    /// has run. Every pass restages its inputs: the scheduler's ticks
    /// between units use the same scratch.
    pub(crate) fn mm_jobs_pass(
        &mut self,
        jobs: &mut [&mut MmJob],
    ) -> Result<Vec<Option<(Vec<f32>, usize)>>, GpuError> {
        let n_embd = self.hp.n_embd;
        // (job, row offset in the pass, rows)
        let mut segs: Vec<(usize, usize, usize)> = Vec::with_capacity(jobs.len());
        let mut r = 0usize;
        for (ji, job) in jobs.iter().enumerate() {
            let n = Self::mm_job_next_rows(job);
            segs.push((ji, r, n));
            r += n;
        }
        if r == 0 || r > self.pf_rows {
            return Err(GpuError::Driver(format!(
                "a picture pass of {r} rows (prefill scratch {})",
                self.pf_rows
            )));
        }
        let mut slots_v: Vec<u32> = Vec::with_capacity(r);
        let mut positions: Vec<u32> = Vec::with_capacity(r);
        let mut attn_pos: Vec<u32> = Vec::with_capacity(r);
        for (job, &(_, _, n)) in jobs.iter().zip(&segs) {
            let base = job.base;
            // attention bounds: image rows see through their whole span
            // where the arch's pictures are bidirectional, and are causal
            // rows otherwise
            for (i, row) in job.rows[base..base + n].iter().enumerate() {
                slots_v.push(job.slot as u32);
                positions.push((base + i) as u32);
                attn_pos.push(match row {
                    Row::Image(img, _) if job.bidir => job.span_end[*img].max(base + i) as u32,
                    Row::Token(_) | Row::Audio | Row::Image(..) => (base + i) as u32,
                });
            }
        }
        {
            let sc = &mut self.scratch;
            let e = |e: cudarc::driver::DriverError| GpuError::Driver(e.to_string());
            self.exec
                .stream
                .memcpy_htod(&slots_v, &mut sc.pf_slots)
                .map_err(e)?;
            self.exec
                .stream
                .memcpy_htod(&positions, &mut sc.pf_pos)
                .map_err(e)?;
            self.exec
                .stream
                .memcpy_htod(&attn_pos, &mut sc.pf_attn_pos)
                .map_err(e)?;
            // token rows stage in pf_tmp (zeroed -> image slots stay 0),
            // one √embd scale covers them, then image rows overwrite
            self.exec.stream.memset_zeros(&mut sc.pf_tmp).map_err(e)?;
        }
        for (job, &(_, o, n)) in jobs.iter().zip(&segs) {
            for (i, row) in job.rows[job.base..job.base + n].iter().enumerate() {
                if let Row::Token(t) = row {
                    let sc = &mut self.scratch;
                    super::EmbdTable::of(&self.token_embd, &self.embd_nvf4, &self.head).row(
                        &self.exec,
                        *t,
                        &mut sc.embd_id,
                        &mut sc.pf_row,
                        n_embd,
                    )?;
                    self.exec.copy_region(
                        &sc.pf_row,
                        0,
                        &mut sc.pf_tmp,
                        (o + i) * n_embd,
                        n_embd,
                    )?;
                }
            }
        }
        {
            let sc = &mut self.scratch;
            self.exec
                .stream
                .memset_zeros(&mut sc.pf_x)
                .map_err(|e| GpuError::Driver(e.to_string()))?;
            self.exec
                .scale_add(&mut sc.pf_x, &sc.pf_tmp, self.hp.embd_scale(), r * n_embd)?;
        }
        for (job, &(_, o, n)) in jobs.iter().zip(&segs) {
            let pictures = job
                .pictures
                .as_ref()
                .expect("a pass's pictures are encoded before it runs");
            // a side-stream tower's rows: the compute stream waits for them
            // (already fired on the stepped lane, which asks first)
            for p in pictures.iter().flatten() {
                if let Some(e) = &p.ready {
                    self.exec.wait_event(e)?;
                }
            }
            for (i, row) in job.rows[job.base..job.base + n].iter().enumerate() {
                if let Row::Image(img, ir) = row {
                    let src = &pictures[*img]
                        .as_ref()
                        .expect("a pass's pictures are encoded before it runs")
                        .embd;
                    let sc = &mut self.scratch;
                    self.exec.copy_region(
                        src,
                        ir * n_embd,
                        &mut sc.pf_x,
                        (o + i) * n_embd,
                        n_embd,
                    )?;
                }
            }
            // the pass's clip frames, encoded now: a clip's rows are one
            // contiguous run, so each overlap is a single encode + copy
            let (base, end) = (job.base, job.base + n);
            if let Some(au) = self.vision.as_ref().and_then(|v| v.audio()) {
                for (k, &(s0, e0)) in job.clip_spans.iter().enumerate() {
                    let (lo, hi) = (s0.max(base), e0.min(end));
                    if lo >= hi {
                        continue;
                    }
                    let MmChunk::Audio { samples, .. } = &job.chunks[job.clip_chunk[k]] else {
                        unreachable!("clip_chunk indexes clips");
                    };
                    let src = au.encode_audio(samples, lo - s0, hi - s0)?;
                    let sc = &mut self.scratch;
                    self.exec.copy_region(
                        &src,
                        0,
                        &mut sc.pf_x,
                        (o + lo - base) * n_embd,
                        (hi - lo) * n_embd,
                    )?;
                }
            }
        }
        // After the image splice, deliberately: the reference norms
        // `inpL` once, and mtmd has already substituted the projected
        // image rows into it by then - so image rows get normalized too.
        // (The sqrt scale above is text-only for the opposite reason: the
        // projector's output is not a raw embedding lookup.) No-op on
        // gemma4.
        {
            let sc = &mut self.scratch;
            super::GpuGemma4::embd_preamble(
                &self.exec,
                &self.hp,
                self.embd_ones.as_ref(),
                &mut sc.pf_x,
                r,
            )?;
        }
        // image-aware SWA sub-spans, per job: cut every `swa_span` rows,
        // never inside a bidirectional picture - an end that lands in one
        // walks back to its start, so a sub-span is at most `swa_span` rows
        // or one whole longer picture, which is exactly what the ring was
        // sized for (`swa_overshoot`). Extending PAST the picture instead
        // (the old cutter) grew a sub-span by up to a whole picture, and
        // anything over a 288-row allowance - muse's 4096-token pictures, a
        // raised gemma4 cap - wrapped the ring onto keys the window still
        // needed. A causal picture constrains nothing here.
        let mut runs: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (job, &(_, o, n)) in jobs.iter().zip(&segs) {
            let (base, end) = (job.base, job.base + n);
            runs.push((o, n));
            let in_chunk: Vec<(usize, usize)> = job
                .img_spans
                .iter()
                .filter(|&&(s0, e0)| job.bidir && s0 >= base && e0 <= end)
                .map(|&(s0, e0)| (s0 - base, e0 - base))
                .collect();
            let mut a = 0usize;
            for (e, _) in
                crate::gpu_model::prefix_cache::mm_pass_ends(0, n, &[], &in_chunk, self.swa_span)
            {
                if self.paging.is_some() && e - a > self.swa_span + self.swa_overshoot {
                    return Err(GpuError::Driver(format!(
                        "a {}-row picture outgrows the SWA ring's {} + {} rows (the tower \
                         was attached after the ring was sized) - refusing rather than \
                         wrap the ring onto keys the window still reads",
                        e - a,
                        self.swa_span,
                        self.swa_overshoot
                    )));
                }
                spans.push((o + a, e - a));
                a = e;
            }
        }
        self.prefill_layers(r, &runs, &spans, 0)?;
        // DFlash: the walk tapped these rows (every pass does) - fuse and
        // ring-append them before the next pass overwrites the taps, so the
        // drafter is warm the moment a picture prompt finishes. A row's
        // coverage token is its radix key (a picture row's, its picture's).
        if self.dflash_armed() {
            let toks: Vec<u32> = jobs
                .iter()
                .zip(&segs)
                .flat_map(|(job, &(_, _, n))| job.keys[job.base..job.base + n].iter().copied())
                .collect();
            self.dflash_append_features(&toks, &positions, &slots_v, None)?;
        }

        let mut out = Vec::with_capacity(jobs.len());
        let mut handed = 0usize;
        for (job, &(_, o, n)) in jobs.iter_mut().zip(&segs) {
            job.pictures = None;
            let (end, ckpt_here) = job.passes.pop_front().expect("a pass was planned");
            job.base = end;
            let slot = job.slot;
            if !job.passes.is_empty() {
                // the head checkpoint lands now, while the window ending at
                // it is still in the slot's ring - a later pass would
                // overwrite it
                if ckpt_here {
                    self.prefix_insert(slot, &job.keys[..end], Some(end))?;
                }
                out.push(None);
                continue;
            }
            let logits = self.logits_from_pf_row(o + n - 1)?;
            // Hand the MTP drafter its h for the first decode round. The
            // layer walk wiped the row map (it never records rows), so every
            // picture or clip prompt used to decode its first round with no
            // drafts at all - on a 25-token answer one round in ten.
            // `normed` now holds this prompt's last row's post-output-norm
            // hidden (the head's input, the drafter's h); pf_normed row
            // `handed` takes it, and the map points there at the row's KV
            // position. Any tick before the round overwrites pf_normed and
            // rewrites the whole map, so a stale row is never read.
            let n_rows = job.rows.len();
            if self.mtp.is_some() {
                let sc = &mut self.scratch;
                self.exec
                    .copy_region(&sc.normed, 0, &mut sc.pf_normed, handed * n_embd, n_embd)?;
                if let Some(e) = self.spec_rows.get_mut(slot) {
                    *e = Some(((n_rows - 1) as u32, handed as u32));
                }
                handed += 1;
            }
            self.prefix_insert(slot, &job.keys, job.cut)?;
            out.push(Some((logits, n_rows)));
        }
        Ok(out)
    }

    /// The checkpoint cut for a multimodal prompt: [`Self::prefix_cut`]'s
    /// answer, walked back to a page boundary that is not strictly inside an
    /// image span.
    ///
    /// [`cut_outside_image_spans`] is what keeps gemma4v's non-causal image
    /// rows safe, and qwen35 shares it - the rule and its tests live in
    /// `gpu_model/prefix_cache.rs` so the two families cannot drift on it.
    fn mm_prefix_cut(
        &self,
        n_rows: usize,
        start: usize,
        img_spans: &[(usize, usize)],
    ) -> Option<usize> {
        let cut = cut_outside_image_spans(self.prefix_cut(n_rows, start)?, img_spans);
        (cut > start && cut >= BLOCK_TOKENS).then_some(cut)
    }
}
