//! Pictures in a Qwen4 prompt on Metal - the same contract as CUDA's
//! gpu_model/qwen4exp/forward/multimodal.rs:
//! - the tower is the checkpoint's own (`model.vision_tower.*`, the Qwen3-VL
//!   ViT without DeepStack), run on qwen35's MLX tower graph;
//! - a picture's rows carry the tower output, spliced into the walk's
//!   embedding gather BEFORE the four hyper-connection streams are broadcast
//!   from it, while the token stream keeps `<|image_pad|>` on those rows for
//!   the PLE n-gram hash;
//! - rope: text rows turn by a running cursor on every axis; a picture's rows
//!   share t = the cursor and take h / w over its merged grid, then the
//!   cursor moves on by max(nx, ny). Past the prompt a row turns by its KV
//!   position plus the (negative) delta. The QSA indexer turns a pooled block
//!   by its first row's position, which may be a picture row: qsa's rope
//!   buffer carries both (q4b_position);
//! - prefix reuse keys picture rows by content (BLAKE3 of the pixels and the
//!   row), never by the placeholder every picture shares; encoded pictures
//!   are also kept, so one resent under another prefix skips the tower.
use super::*;
use crate::qwen35::vision::{Job, Output, Vision};
use paddock_engine::{
    generator::{GenError, MmAdmit},
    service::MmChunk,
};
use std::sync::Arc;

/// `<|image_pad|>`: the token every picture row carries (config.json's
/// image_token_id, checked when the tower loads).
pub(super) const IMAGE_PAD: u32 = 248056;
/// One encoder job's patch rows (the tower's own bound).
const WAVE_PATCHES: usize = 65_536;
/// Encoded pictures kept for reuse: entries and bytes (pixels + rows).
const CACHE_ENTRIES: usize = 16;
const CACHE_BYTES: usize = 256 << 20;

/// Most tower work a cold burst waits through (FlashNext::hold_burst).
const HOLD_PATCHES: usize = 4 * 16384;

/// schedule::grants' rule for a balanced cold wave: every prompt at least
/// 256 rows, the largest at most twice the smallest.
fn similar_wave(rows: impl Iterator<Item = usize>) -> bool {
    let (low, high) = rows.fold((usize::MAX, 0), |(l, h), n| (l.min(n), h.max(n)));
    low >= 256 && high <= low.saturating_mul(2)
}

fn err(s: impl Into<String>) -> MetalError {
    MetalError::Model(s.into())
}

/// BLAKE3 over the dimensions and pixels: a picture's identity
/// (gpu_model::picture_store::picture_key).
fn picture_key(rgb: &[u8], w: usize, h: usize) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(w as u64).to_le_bytes());
    hasher.update(&(h as u64).to_le_bytes());
    hasher.update(rgb);
    *hasher.finalize().as_bytes()
}

/// A picture row's prefix-cache key: high bit set, which no token id has
/// (gpu_model::prefix_cache::image_key_row, so both backends agree).
fn image_key_row(h: u64, j: usize) -> u32 {
    let mixed = h
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add((j as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    0x8000_0000 | ((mixed ^ (mixed >> 32)) as u32 & 0x7fff_ffff)
}

pub(super) struct Picture {
    key: [u8; 32],
    rgb: Arc<[u8]>,
    w: usize,
    h: usize,
    /// First prompt row.
    offset: usize,
    nx: usize,
    ny: usize,
}

/// A picture prompt laid out on rows.
pub(super) struct Layout {
    /// The rows' tokens: `<|image_pad|>` on picture rows.
    ids: Vec<u32>,
    /// The prefix cache's identity of every row.
    keys: Vec<u32>,
    /// (t, h, w) of every row.
    rope: Vec<[u32; 3]>,
    pictures: Vec<Picture>,
}

/// What a slot keeps of its picture prompt.
#[derive(Default)]
pub(super) struct SlotMm {
    rope: Vec<[u32; 3]>,
    /// Past the prompt: rope position = KV position + delta.
    delta: i64,
    /// End of the last picture: from here on rows turn by position + delta.
    tail: usize,
    /// (first row, rows) of every picture, until the prompt is through.
    images: Vec<(usize, Output)>,
}

impl SlotMm {
    fn rope_at(&self, pos: usize) -> [u32; 3] {
        self.rope
            .get(pos)
            .copied()
            .unwrap_or([(pos as i64 + self.delta).max(0) as u32; 3])
    }
}

/// One admitted request waiting on the tower.
pub(super) struct Encoding {
    slot: usize,
    layout: Layout,
    outputs: Vec<Option<Output>>,
    started: bool,
    /// The running job and the pictures it encodes.
    job: Option<(Job, Vec<usize>)>,
}

/// An encoded request held back so a cold burst prefills as one wave.
pub(super) struct Ready {
    slot: usize,
    layout: Layout,
    images: Vec<(usize, Output)>,
}

pub(super) struct CachedImage {
    key: [u8; 32],
    output: Output,
    bytes: usize,
    touched: u64,
}

#[derive(Default)]
pub(super) struct Pictures {
    pub(super) vision: Option<Vision>,
    pub(super) encoding: VecDeque<Encoding>,
    /// Encoded, not yet queued: see FlashNext::hold_burst.
    pub(super) ready: Vec<Ready>,
    cache: Vec<CachedImage>,
    clock: u64,
}

impl FlashNext {
    /// Attach the checkpoint's vision tower (`path` is the MLX checkpoint
    /// directory). Once, before any prompt; its weights join the model's.
    pub fn attach_vision(&mut self, path: &Path) -> Result<()> {
        self.healthy()?;
        if !self.is_mlx() {
            return Err(err(
                "Flash Next pictures need the MLX checkpoint and its own tower",
            ));
        }
        if self.pictures.vision.is_some()
            || !self.pending.is_empty()
            || self.slots.iter().any(|s| s.length > 0)
        {
            return Err(err("attach the Qwen4 vision tower once, before prefill"));
        }
        let before = self.device.allocated_bytes();
        let vision = Vision::load_qwen4_mlx(&self.device, path, self.device.qwen_geometry().width)?;
        let tower = self.device.allocated_bytes() - before;
        self.weight_bytes += tower;
        self.pictures.vision = Some(vision);
        tracing::info!(
            tower_bytes = tower,
            device_bytes = self.device.allocated_bytes(),
            "Metal Qwen4 vision tower attached"
        );
        Ok(())
    }

    pub(super) fn vision(&self) -> Option<&Vision> {
        self.pictures.vision.as_ref()
    }

    fn layout(&self, chunks: Vec<MmChunk>) -> Result<Layout> {
        let vision = self
            .vision()
            .ok_or_else(|| err("this Qwen4 model was loaded without its vision tower"))?;
        let mut lay = Layout {
            ids: Vec::new(),
            keys: Vec::new(),
            rope: Vec::new(),
            pictures: Vec::new(),
        };
        let mut cursor = 0u32;
        for chunk in chunks {
            match chunk {
                MmChunk::Text(ids) => {
                    if ids.iter().any(|&t| t as usize >= VOCAB) {
                        return Err(err("invalid Qwen4 token id"));
                    }
                    for t in ids {
                        lay.ids.push(t);
                        lay.keys.push(t);
                        lay.rope.push([cursor; 3]);
                        cursor += 1;
                    }
                }
                MmChunk::Image { rgb, w, h } => {
                    if rgb.len() != w * h * 3 {
                        return Err(err("RGB byte count does not match dimensions"));
                    }
                    let (tw, th) = vision.dimensions(w, h)?;
                    let (nx, ny) = (tw / 32, th / 32);
                    let key = picture_key(&rgb, w, h);
                    let hash = u64::from_le_bytes(key[..8].try_into().expect("32-byte key"));
                    let offset = lay.ids.len();
                    for j in 0..nx * ny {
                        lay.ids.push(IMAGE_PAD);
                        lay.keys.push(image_key_row(hash, j));
                        lay.rope
                            .push([cursor, cursor + (j / nx) as u32, cursor + (j % nx) as u32]);
                    }
                    cursor += nx.max(ny) as u32;
                    lay.pictures.push(Picture {
                        key,
                        rgb: rgb.into(),
                        w,
                        h,
                        offset,
                        nx,
                        ny,
                    });
                }
                _ => {
                    return Err(err(
                        "Qwen4 on Metal takes text and pictures, not audio or directives",
                    ));
                }
            }
            if lay.ids.len() > self.context {
                return Err(err(format!(
                    "picture prompt exceeds context {} ({} rows)",
                    self.context,
                    lay.ids.len()
                )));
            }
        }
        if lay.pictures.is_empty() {
            return Err(err("multimodal prompt has no picture"));
        }
        Ok(lay)
    }

    pub(super) fn admit_pictures(
        &mut self,
        items: Vec<(usize, Vec<MmChunk>)>,
    ) -> Vec<(usize, MmAdmit)> {
        let mut verdicts = Vec::new();
        for (slot, chunks) in items {
            let busy = slot >= self.slots.len()
                || self.pending.iter().any(|p| p.slot == slot)
                || self.picture_slot(slot);
            let admitted = self.healthy().and_then(|()| {
                if busy {
                    Err(err(format!(
                        "invalid or already-admitted picture slot {slot}"
                    )))
                } else {
                    self.layout(chunks)
                }
            });
            match admitted {
                Ok(layout) => {
                    self.pictures.encoding.push_back(Encoding {
                        slot,
                        outputs: Vec::new(),
                        layout,
                        started: false,
                        job: None,
                    });
                    verdicts.push((slot, MmAdmit::Encoding));
                }
                Err(e) => verdicts.push((slot, MmAdmit::Failed(e.into()))),
            }
        }
        verdicts
    }

    pub(super) fn abort_pictures(&mut self, slot: usize) {
        self.pictures.encoding.retain(|e| e.slot != slot);
        self.pictures.ready.retain(|r| r.slot != slot);
    }

    /// The slot's request is still with the tower (encoding or held).
    pub(super) fn picture_slot(&self, slot: usize) -> bool {
        self.pictures.encoding.iter().any(|e| e.slot == slot)
            || self.pictures.ready.iter().any(|r| r.slot == slot)
    }

    pub(super) fn pictures_pending(&self) -> bool {
        !self.pictures.encoding.is_empty() || !self.pictures.ready.is_empty()
    }

    /// Nothing decodes or prefills: the tower has the GPU to itself.
    fn quiet(&self) -> bool {
        self.pending.is_empty() && self.slots.iter().all(|s| s.length == 0)
    }

    /// Hold encoded requests while more of the same cold burst still
    /// encode, so the burst prefills as one balanced wave
    /// (schedule::grants) and decodes as one batch. Released one by one,
    /// the first stream decoded alone beside every later encode and
    /// prefill: four 2048x2048 pictures stalled their streams ~0.3 s a
    /// token and finished 13.0 s in. Same similarity
    /// rule as the text wave (smallest >= 256 rows, largest <= 2x), and
    /// only while quiet: a live stream releases them at once. The burst's
    /// tower work is capped at HOLD_PATCHES (four 2048x2048 pictures, ~5 s
    /// of encoding): four detail-high 4096x4096 pictures take ~17 s each,
    /// and the first should not wait a minute for its peers.
    fn hold_burst(&self) -> bool {
        if self.pictures.encoding.is_empty() || !self.quiet() {
            return false;
        }
        let patches: usize = self
            .pictures
            .ready
            .iter()
            .map(|r| &r.layout)
            .chain(self.pictures.encoding.iter().map(|e| &e.layout))
            .flat_map(|l| &l.pictures)
            .map(|p| p.nx * p.ny * 4)
            .sum();
        patches <= HOLD_PATCHES
            && similar_wave(
                self.pictures
                    .ready
                    .iter()
                    .map(|r| r.layout.ids.len())
                    .chain(self.pictures.encoding.iter().map(|e| e.layout.ids.len())),
            )
    }

    fn copy_output(&self, image: &Output) -> Result<Output> {
        let embd = self.device.alloc(image.embd.len())?;
        let cmd = self.device.begin()?;
        cmd.dispatch(
            "spec_copy",
            &[&image.embd, &embd],
            &[0, 0, (embd.len() / 4) as u32],
            [(embd.len() / 4).div_ceil(256), 1, 1],
            256,
        );
        cmd.finish()?;
        Ok(Output {
            embd,
            nx: image.nx,
            ny: image.ny,
        })
    }

    fn cached(&mut self, key: &[u8; 32]) -> Result<Option<Output>> {
        let Some(at) = self.pictures.cache.iter().position(|c| &c.key == key) else {
            return Ok(None);
        };
        self.pictures.clock += 1;
        self.pictures.cache[at].touched = self.pictures.clock;
        self.copy_output(&self.pictures.cache[at].output).map(Some)
    }

    fn remember(&mut self, key: [u8; 32], output: &Output, pixels: usize) -> Result<()> {
        let bytes = output.embd.len() + pixels;
        if bytes > CACHE_BYTES || self.pictures.cache.iter().any(|c| c.key == key) {
            return Ok(());
        }
        // Bounded by entries and bytes: repeated uploads never eat the
        // decoder's unified-memory grant.
        while !self.pictures.cache.is_empty()
            && (self.pictures.cache.len() >= CACHE_ENTRIES
                || self.pictures.cache.iter().map(|c| c.bytes).sum::<usize>() + bytes > CACHE_BYTES)
        {
            let oldest = (0..self.pictures.cache.len())
                .min_by_key(|&i| self.pictures.cache[i].touched)
                .expect("nonempty");
            self.pictures.cache.swap_remove(oldest);
        }
        let output = self.copy_output(output)?;
        self.pictures.clock += 1;
        self.pictures.cache.push(CachedImage {
            key,
            output,
            bytes,
            touched: self.pictures.clock,
        });
        Ok(())
    }

    /// Advance the front request's tower work within one encoder quantum.
    /// True once all its pictures are encoded.
    fn encode_front(&mut self, e: &mut Encoding) -> Result<bool> {
        // Share the tick with the backbone's last pass (qwen35's grant): at
        // least one tower block always advances. With nothing else on the
        // GPU the slices only cost submits: a 2048x2048 picture took 20 of
        // them. Quiet, a slice is 512 ms (a new arrival waits at most that).
        let quantum = if self.quiet() {
            std::time::Duration::from_millis(512)
        } else {
            std::time::Duration::from_millis(128).min(
                std::time::Duration::from_millis(176)
                    .saturating_sub(std::time::Duration::from_secs_f64(self.last_gpu_seconds)),
            )
        };
        let started = std::time::Instant::now();
        if !e.started {
            e.started = true;
            for i in 0..e.layout.pictures.len() {
                let key = e.layout.pictures[i].key;
                // The same picture twice in one prompt is encoded once.
                let earlier = e.layout.pictures[..i].iter().position(|p| p.key == key);
                let output = match earlier {
                    Some(j) => e.outputs[j]
                        .as_ref()
                        .map(|o| self.copy_output(o))
                        .transpose()?,
                    None => self.cached(&key)?,
                };
                e.outputs.push(output);
            }
        }
        loop {
            if e.job.is_none() {
                let mut patches = 0;
                let mut take = Vec::new();
                for (i, p) in e.layout.pictures.iter().enumerate() {
                    if e.outputs[i].is_some()
                        || e.layout.pictures[..i].iter().any(|q| q.key == p.key)
                    {
                        continue;
                    }
                    if !take.is_empty() && patches + p.nx * p.ny * 4 > WAVE_PATCHES {
                        break;
                    }
                    patches += p.nx * p.ny * 4;
                    take.push(i);
                }
                if take.is_empty() {
                    break;
                }
                let images = take
                    .iter()
                    .map(|&i| {
                        let p = &e.layout.pictures[i];
                        (&*p.rgb, p.w, p.h)
                    })
                    .collect::<Vec<_>>();
                let job = self
                    .vision()
                    .expect("admitted with a tower")
                    .start(&self.device, &images)?;
                e.job = Some((job, take));
            }
            let (job, take) = e.job.as_mut().expect("job started");
            let done = self.pictures.vision.as_ref().expect("tower").step_budget(
                &self.device,
                job,
                quantum.saturating_sub(started.elapsed()),
            )?;
            let Some(outputs) = done else {
                if started.elapsed().saturating_add(job.block_cost) >= quantum {
                    return Ok(false);
                }
                continue;
            };
            tracing::info!(
                pictures = outputs.len(),
                gpu_ms = job.gpu_seconds * 1000.0,
                submits = job.submits,
                // Wave workspace, queued outputs and the picture cache are
                // all still live here: the catalog's workspace probe.
                device_bytes = self.device.allocated_bytes(),
                "Metal Qwen4 pictures encoded"
            );
            let take = std::mem::take(take);
            e.job = None;
            for (i, output) in take.into_iter().zip(outputs) {
                let p = &e.layout.pictures[i];
                let (key, pixels) = (p.key, p.rgb.len());
                self.remember(key, &output, pixels)?;
                e.outputs[i] = Some(output);
            }
            if started.elapsed() >= quantum {
                break;
            }
        }
        // Repeats inside the prompt share the first copy's rows.
        for i in 0..e.layout.pictures.len() {
            if e.outputs[i].is_none() {
                let key = e.layout.pictures[i].key;
                let Some(j) = e.layout.pictures[..i].iter().position(|p| p.key == key) else {
                    return Ok(false);
                };
                let Some(first) = &e.outputs[j] else {
                    return Ok(false);
                };
                e.outputs[i] = Some(self.copy_output(first)?);
            }
        }
        Ok(e.job.is_none() && e.outputs.iter().all(Option::is_some))
    }

    pub(super) fn step_pictures(&mut self) -> Vec<(usize, MmAdmit)> {
        let mut verdicts = Vec::new();
        let mut finished = false;
        if let Some(mut e) = self.pictures.encoding.pop_front() {
            match self.encode_front(&mut e) {
                Ok(false) => self.pictures.encoding.push_front(e),
                Err(error) => {
                    let error = match error {
                        MetalError::Memory(_) => GenError::OutOfMemory,
                        other => GenError::Backend(other.to_string()),
                    };
                    verdicts.push((e.slot, MmAdmit::Failed(error)));
                }
                Ok(true) => {
                    let images = e
                        .layout
                        .pictures
                        .iter()
                        .map(|p| p.offset)
                        .zip(e.outputs.into_iter().map(|o| o.expect("encoded")))
                        .collect::<Vec<_>>();
                    self.pictures.ready.push(Ready {
                        slot: e.slot,
                        layout: e.layout,
                        images,
                    });
                    finished = true;
                }
            }
        }
        // A quiet encode slice keeps the service from admitting peers that
        // land while it runs (four concurrent photos: the first finished
        // before the other three were queued). Hold a just-finished request
        // one round so latecomers join; alone, it goes out next round.
        let latecomers = finished && self.quiet();
        if !self.pictures.ready.is_empty() && !latecomers && !self.hold_burst() {
            // Queued in arrival order, all in this one round: the service
            // starts them together and the grants balance the wave.
            for r in std::mem::take(&mut self.pictures.ready) {
                let verdict = match self.prepare_pictures(r.slot, r.layout, r.images) {
                    Ok(()) => MmAdmit::Queued,
                    Err(error) => MmAdmit::Failed(error.into()),
                };
                verdicts.push((r.slot, verdict));
            }
        }
        verdicts
    }

    /// Queue an encoded picture prompt as an ordinary chunked prompt.
    fn prepare_pictures(
        &mut self,
        slot: usize,
        layout: Layout,
        images: Vec<(usize, Output)>,
    ) -> Result<()> {
        let Layout {
            ids, keys, rope, ..
        } = layout;
        let tail = images
            .iter()
            .map(|(first, o)| first + o.nx * o.ny)
            .max()
            .unwrap_or(0);
        let cursor = rope
            .last()
            .map_or(0, |r| r[0].max(r[1]).max(r[2]) as i64 + 1);
        let mm = SlotMm {
            delta: cursor - ids.len() as i64,
            tail,
            rope,
            images,
        };
        let reused = self.prepare_keyed(slot, &ids, &keys, Some(mm))?;
        self.pending.push_back(Pending {
            slot,
            tokens: ids,
            keys,
            offset: reused,
        });
        Ok(())
    }

    /// Point the slot's rope header at its prompt (qsa::Workspace::set_slot_rope).
    pub(super) fn set_slot_rope(&self, slot: usize) {
        match &self.slots[slot].mm {
            None => self.scratch.qsa.set_slot_rope(slot, 0, 0, [[0; 3]; 3]),
            Some(mm) => {
                let mut last = [[0; 3]; 3];
                for (i, r) in last.iter_mut().enumerate() {
                    if let Some(row) = (mm.tail + i).checked_sub(3) {
                        *r = mm.rope_at(row);
                    }
                }
                self.scratch
                    .qsa
                    .set_slot_rope(slot, mm.delta as i32, mm.tail, last);
            }
        }
    }

    /// Explicit rope positions for a pass holding rows before some slot's
    /// picture tail; None when every row follows from its slot header.
    pub(super) fn pass_rope(&self, rows: &[(usize, u32, u32)]) -> Option<Vec<[[u32; 3]; 2]>> {
        let needed = rows.iter().any(|&(slot, _, pos)| {
            self.slots[slot]
                .mm
                .as_ref()
                .is_some_and(|m| (pos as usize) < m.tail)
        });
        needed.then(|| {
            rows.iter()
                .map(|&(slot, _, pos)| {
                    let at = |p: usize| {
                        self.slots[slot]
                            .mm
                            .as_ref()
                            .map_or([p as u32; 3], |m| m.rope_at(p))
                    };
                    let pos = pos as usize;
                    [at(pos), pos.checked_sub(3).map_or([0; 3], at)]
                })
                .collect()
        })
    }

    /// Overwrite the gathered embeddings of this pass's picture rows with
    /// the tower's. Rows of a slot are contiguous with consecutive positions.
    pub(super) fn splice_pictures(
        &self,
        cmd: &crate::device::Commands<'_>,
        rows: &[(usize, u32, u32)],
    ) {
        let width = self.device.qwen_geometry().width;
        let mut first = 0;
        while first < rows.len() {
            let slot = rows[first].0;
            let end = rows[first..]
                .iter()
                .position(|r| r.0 != slot)
                .map_or(rows.len(), |i| first + i);
            if let Some(mm) = &self.slots[slot].mm {
                let (from, to) = (rows[first].2 as usize, rows[end - 1].2 as usize + 1);
                for (offset, image) in &mm.images {
                    let (a, b) = ((*offset).max(from), (offset + image.nx * image.ny).min(to));
                    if a >= b {
                        continue;
                    }
                    let count = (b - a) * width;
                    cmd.dispatch(
                        "spec_copy",
                        &[&image.embd, &self.scratch.x],
                        &[
                            ((a - offset) * width) as u32,
                            ((first + a - from) * width) as u32,
                            count as u32,
                        ],
                        [count.div_ceil(256), 1, 1],
                        256,
                    );
                }
            }
            first = end;
        }
    }

    /// A slot's prompt is through: its picture rows live in the KV now.
    pub(super) fn drop_pictures(&mut self, slot: usize) {
        if let Some(mm) = self.slots.get_mut(slot).and_then(|s| s.mm.as_mut()) {
            mm.images.clear();
        }
    }

    /// The blocking entry point: admit, encode and walk one picture prompt.
    pub(super) fn prefill_pictures(
        &mut self,
        slot: usize,
        chunks: &[MmChunk],
    ) -> std::result::Result<(Vec<f32>, usize), GenError> {
        use paddock_engine::generator::Generator;
        // Draining another caller's queued completion here would lose it.
        if !self.pending.is_empty() || !self.pictures.encoding.is_empty() {
            return Err(GenError::Backend(
                "blocking picture prefill requires an empty admission queue".into(),
            ));
        }
        for (_, verdict) in self.admit_pictures(vec![(slot, chunks.to_vec())]) {
            if let MmAdmit::Failed(e) = verdict {
                return Err(e);
            }
        }
        while !self.pictures.encoding.is_empty() {
            for (_, verdict) in self.step_pictures() {
                if let MmAdmit::Failed(e) = verdict {
                    return Err(e);
                }
            }
        }
        loop {
            let (_, done) = self.forward_mixed(&[], self.capacity)?;
            if let Some((_, logits, n)) = done.into_iter().find(|r| r.0 == slot) {
                return Ok((logits, n));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference parity probe: QWEN4_MLX_DIR = the MLX checkpoint,
    /// QWEN4_VISION_DUMP = a folder holding `image.rgb` (u32 w, u32 h, RGB)
    /// from the MLX-VLM reference script; writes `native.f32` beside it.
    #[test]
    fn qwen4_tower_dump_for_reference_parity() {
        let (Some(dir), Some(dump)) = (
            std::env::var_os("QWEN4_MLX_DIR"),
            std::env::var_os("QWEN4_VISION_DUMP"),
        ) else {
            return;
        };
        let dump = Path::new(&dump);
        let d = MetalDevice::new(Some(8 << 30)).unwrap();
        let v = Vision::load_qwen4_mlx(&d, Path::new(&dir), 2048).unwrap();
        let raw = std::fs::read(dump.join("image.rgb")).unwrap();
        let w = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let h = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let started = std::time::Instant::now();
        let mut job = v.start(&d, &[(&raw[8..], w, h)]).unwrap();
        let out = loop {
            if let Some(o) = v
                .step_budget(&d, &mut job, std::time::Duration::from_secs(60))
                .unwrap()
            {
                break o;
            }
        };
        eprintln!(
            "QWEN4_TOWER grid={}x{} rows={} wall_ms={:.1} gpu_ms={:.1}",
            out[0].nx,
            out[0].ny,
            out[0].nx * out[0].ny,
            started.elapsed().as_secs_f64() * 1e3,
            job.gpu_seconds * 1e3
        );
        let values = unsafe { out[0].embd.read_f32(0, out[0].embd.len() / 4) };
        std::fs::write(
            dump.join("native.f32"),
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    }

    #[test]
    fn a_burst_waits_only_for_peers_of_its_size() {
        // four 1280x960 photos, four 2048x2048 pictures: one wave each
        assert!(similar_wave([1244, 1244, 1244, 1244].into_iter()));
        assert!(similar_wave([4140, 4140, 2100].into_iter()));
        // a photo never waits behind a picture four times its size, and
        // short prompts keep FIFO like the text path
        assert!(!similar_wave([1244, 4140].into_iter()));
        assert!(!similar_wave([200, 300].into_iter()));
    }

    #[test]
    fn picture_rows_take_the_cuda_keys_and_never_a_token_id() {
        // gpu_model::prefix_cache::image_key_row, word for word.
        let k = image_key_row(0x0123_4567_89ab_cdef, 5);
        let mixed = 0x0123_4567_89ab_cdefu64
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(5u64.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        assert_eq!(
            k,
            0x8000_0000 | ((mixed ^ (mixed >> 32)) as u32 & 0x7fff_ffff)
        );
        assert!(k as usize >= VOCAB);
        assert_ne!(image_key_row(1, 0), image_key_row(1, 1));
        assert_ne!(picture_key(&[1, 2, 3], 1, 1), picture_key(&[1, 2, 4], 1, 1));
        assert_ne!(picture_key(&[0; 6], 2, 1), picture_key(&[0; 6], 1, 2));
    }

    #[test]
    fn rope_follows_the_cursor_and_the_delta_past_the_prompt() {
        // Two text rows, a 3x2 picture (cursor 2), two text rows after it.
        let mut rope = vec![[0; 3], [1; 3]];
        for j in 0..6u32 {
            rope.push([2, 2 + j / 3, 2 + j % 3]);
        }
        rope.extend([[5; 3], [6; 3]]);
        let mm = SlotMm {
            delta: 7 - 10,
            tail: 8,
            rope,
            images: Vec::new(),
        };
        assert_eq!(mm.rope_at(2), [2, 2, 2]);
        assert_eq!(mm.rope_at(7), [2, 3, 4]);
        assert_eq!(mm.rope_at(8), [5; 3], "cursor 2 + max(3, 2)");
        assert_eq!(mm.rope_at(10), [7; 3], "past the prompt: 10 - 3");
    }
}
