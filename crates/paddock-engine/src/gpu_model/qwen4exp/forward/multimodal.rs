//! Pictures in a Qwen4 prompt: the vision tower (the Qwen3.5 tower - same
//! geometry, the same `qwen3vl_merger` projector), each picture's rows
//! spliced in where its `<|image_pad|>` run stands, and M-RoPE per row.
//!
//! What a picture changes against a text prompt:
//! - its rows carry the tower's output instead of a token embedding, spliced
//!   into the walk's gather BEFORE the four hyper-connection streams are
//!   broadcast from it (transformers scatters `inputs_embeds` before the
//!   repeat); the MTP head's pass splices the same rows into its own gather;
//! - the token stream still carries `<|image_pad|>` at those rows, because
//!   the PLE n-gram hash reads ids (transformers' `ple_input_ids`, llama.cpp's
//!   `ple.image_token_id`);
//! - rope: text rows rotate by the running cursor on every axis; a picture's
//!   rows share t = the cursor and take h / w over its merged grid, then the
//!   cursor moves on by max(nx, ny) (Qwen's `get_rope_index`). Past the prompt
//!   a row rotates by its KV position plus the plan's (negative) delta;
//! - the QSA indexer rotates a pooled block by the position of the block's
//!   FIRST token (transformers keeps the group-start cos/sin), which for a
//!   picture row is three numbers, so the host stages that plane for every
//!   walk ([`rope_planes`]) instead of the pool kernel's scalar;
//! - image rows stay raster-causal in the language model (a plain causal
//!   mask), as transformers runs them.
//!
//! Prefix reuse keys a picture's rows by its content (BLAKE3 of the pixels,
//! the row offset - `prefix_cache::image_key_row`, a range no token id
//! reaches), not by the placeholder id every picture shares, so a resent
//! picture - a follow-up turn, an agent's next request - resumes from the
//! cache like text. Encoded pictures are kept in a store too: a picture sent
//! again under a different prefix skips the tower.

use std::sync::Arc;

use super::Qwen4ExpGpu;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::picture_store::picture_key;
use crate::gpu_model::prefix_cache::image_key_row;
use crate::gpu_model::qwen35::pictures::{Picture, encode_with_store};
use crate::gpu_model::qwen35::vision::VisionModel;
use crate::service::MmChunk;
use paddock_models::mapped::MappedGguf;

/// A picture prompt's layout on its slot.
#[derive(Clone)]
pub(crate) struct MmPlan {
    /// [t, h, w] rope position of every prompt row.
    rope: Vec<[u32; 3]>,
    /// (first row, picture) in prompt order. Held only while the prompt is
    /// being walked - the rows are in the KV after that.
    pictures: Vec<(usize, Picture)>,
    /// A queued prompt's pictures not through the tower yet - (first row,
    /// the request's pixels as `(rgb, w, h)`), encoded into `pictures` when
    /// one of its spans is about to walk (`ensure_pictures`).
    raw: Vec<(usize, Arc<(Vec<u8>, usize, usize)>)>,
    /// Past the prompt, rope position = KV position + delta.
    delta: i64,
    /// The prefix radix's key of every prompt row: the token, or the
    /// picture-row key.
    keys: Vec<u32>,
}

/// The prefix radix's view of a slot's tokens: the plan's keys over the
/// prompt rows they cover (picture rows), the tokens as they are past them.
pub(super) fn keyed<'a>(plan: Option<&MmPlan>, tokens: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
    match plan {
        Some(m) if tokens.len() >= m.keys.len() => {
            let mut k = m.keys.clone();
            k.extend_from_slice(&tokens[m.keys.len()..]);
            std::borrow::Cow::Owned(k)
        }
        _ => std::borrow::Cow::Borrowed(tokens),
    }
}

impl MmPlan {
    fn rope_at(&self, p: usize) -> [u32; 3] {
        match self.rope.get(p) {
            Some(r) => *r,
            None => [(p as i64 + self.delta).max(0) as u32; 3],
        }
    }
}

/// One picture's rows inside a walk: `len` rows from row `src` of `pic`
/// land on walk row `dst`.
pub(crate) struct Splice {
    pub dst: usize,
    pub pic: Picture,
    pub src: usize,
    pub len: usize,
}

/// The pictures' rows that fall in KV rows `from..to` of a plan, as walk
/// rows (row 0 = `from`).
pub(super) fn splices(plan: Option<&MmPlan>, from: usize, to: usize) -> Vec<Splice> {
    let Some(plan) = plan else {
        return Vec::new();
    };
    plan.pictures
        .iter()
        .filter_map(|(first, pic)| {
            let (a, b) = ((*first).max(from), (first + pic.nx * pic.ny).min(to));
            (a < b).then(|| Splice {
                dst: a - from,
                pic: pic.clone(),
                src: a - first,
                len: b - a,
            })
        })
        .collect()
}

/// A walk's two rope planes, axis-major `[4, n]`: each row's position, and the
/// position of the first token of the indexer block the row would close
/// (`cr` tokens a block). A row is `(slot, kv position, base)`: `base` turns a
/// head-relative KV position into the sequence's (the MTP head's cache starts
/// at its own base). A slot without a plan rotates by the position as given -
/// the planes a text walk always staged, bit for bit.
pub(super) fn rope_planes(
    plans: &[Option<Arc<MmPlan>>],
    rows: impl ExactSizeIterator<Item = (usize, usize, usize)>,
    cr: usize,
) -> (Vec<u32>, Vec<u32>) {
    let n = rows.len();
    let (mut rope, mut block) = (vec![0u32; 4 * n], vec![0u32; 4 * n]);
    for (i, (slot, p, base)) in rows.enumerate() {
        let first = (p + 1).saturating_sub(cr);
        let (r, b) = match plans.get(slot).and_then(Option::as_ref) {
            Some(m) => (m.rope_at(base + p), m.rope_at(base + first)),
            None => ([p as u32; 3], [first as u32; 3]),
        };
        for a in 0..3 {
            rope[a * n + i] = r[a];
            block[a * n + i] = b[a];
        }
        // the fourth plane carries no rotary pairs ([11, 11, 10, 0]); it
        // holds t, as the text walk's planes always did
        rope[3 * n + i] = r[0];
        block[3 * n + i] = b[0];
    }
    (rope, block)
}

/// A prompt's rows: token ids (a picture's rows carry `image_id`), the
/// radix keys, each row's rope position, each picture's first row, and the
/// decode delta.
struct Layout {
    ids: Vec<u32>,
    keys: Vec<u32>,
    rope: Vec<[u32; 3]>,
    firsts: Vec<usize>,
    delta: i64,
}

/// Lay the chunks out; `grids` are the pictures' merged grids in chunk order.
fn layout(
    chunks: &[MmChunk],
    grids: &[(usize, usize)],
    image_id: u32,
) -> Result<Layout, GpuModelError> {
    let (mut ids, mut keys, mut rope, mut firsts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut cursor = 0u32;
    let mut grids = grids.iter();
    for c in chunks {
        match c {
            MmChunk::Text(t) => {
                for &tok in t {
                    ids.push(tok);
                    keys.push(tok);
                    rope.push([cursor; 3]);
                    cursor += 1;
                }
            }
            MmChunk::Image { rgb, w, h } => {
                let &(nx, ny) = grids.next().ok_or_else(|| {
                    GpuModelError::Unsupported("picture chunk without an encoding".into())
                })?;
                if nx == 0 || ny == 0 {
                    return Err(GpuModelError::Unsupported("empty picture grid".into()));
                }
                firsts.push(ids.len());
                let k = picture_key(rgb, *w, *h);
                let hash = u64::from_le_bytes(k[..8].try_into().expect("32-byte key"));
                for j in 0..nx * ny {
                    ids.push(image_id);
                    keys.push(image_key_row(hash, j));
                    rope.push([cursor, cursor + (j / nx) as u32, cursor + (j % nx) as u32]);
                }
                cursor += nx.max(ny) as u32;
            }
            _ => {
                return Err(GpuModelError::Unsupported(
                    "qwen4exp takes text and pictures only - routing bug".into(),
                ));
            }
        }
    }
    if grids.next().is_some() || firsts.is_empty() {
        return Err(GpuModelError::Unsupported(
            "picture chunks and encodings disagree".into(),
        ));
    }
    let delta = cursor as i64 - ids.len() as i64;
    Ok(Layout {
        ids,
        keys,
        rope,
        firsts,
        delta,
    })
}

impl Qwen4ExpGpu {
    /// Attach the vision tower from its mmproj GGUF (same device).
    pub fn attach_vision(&mut self, mmproj: &MappedGguf) -> Result<(), GpuModelError> {
        if self.cfg.image_token_id.is_none() {
            return Err(GpuModelError::Unsupported(
                "this checkpoint declares no image token; it takes no pictures".into(),
            ));
        }
        let vm = VisionModel::load(self.exec.clone(), mmproj)?;
        self.set_vision(vm)
    }

    /// Attach the tower the checkpoint in `dir` ships (`model.visual.*`, BF16
    /// on Qwen4's FP8 release): the same tensors as the mmproj companion, so
    /// the same tower and the same picture rows, without the extra file.
    pub fn attach_vision_hf(&mut self, dir: &std::path::Path) -> Result<(), GpuModelError> {
        if self.cfg.image_token_id.is_none() {
            return Err(GpuModelError::Unsupported(
                "this checkpoint declares no image token; it takes no pictures".into(),
            ));
        }
        let st = paddock_models::safetensors::ShardedSafetensors::open_dir(dir)
            .map_err(|e| GpuModelError::Unsupported(format!("vision tower: {e}")))?;
        let vm = VisionModel::load_hf(self.exec.clone(), &st, dir)?;
        self.set_vision(vm)
    }

    fn set_vision(&mut self, vm: VisionModel) -> Result<(), GpuModelError> {
        if vm.deepstack_taps() != 0 {
            return Err(GpuModelError::Unsupported(
                "a tower with DeepStack taps is not Qwen4's".into(),
            ));
        }
        self.vision = Some(vm);
        Ok(())
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn vision_budget(&self) -> Option<crate::generator::VisionBudget> {
        self.vision.as_ref().map(VisionModel::budget)
    }

    /// Every picture in the chunks, encoded or served from the store, in
    /// chunk order.
    fn encode_pictures<'a>(
        &mut self,
        chunks: impl Iterator<Item = &'a MmChunk>,
    ) -> Result<Vec<Picture>, GpuModelError> {
        let want: Vec<(&[u8], usize, usize)> = chunks
            .filter_map(|c| match c {
                MmChunk::Image { rgb, w, h } => Some((rgb.as_slice(), *w, *h)),
                _ => None,
            })
            .collect();
        self.encode_pixels(&want)
    }

    /// [`Self::encode_pictures`] over `(rgb, w, h)` pixels.
    fn encode_pixels(
        &mut self,
        want: &[(&[u8], usize, usize)],
    ) -> Result<Vec<Picture>, GpuModelError> {
        let vm = self.vision.as_ref().ok_or_else(|| {
            GpuModelError::Unsupported(
                "loaded without a picture tower (no mmproj, or `vision = false`) - it takes no pictures".into(),
            )
        })?;
        let pics = encode_with_store(vm, &mut self.pictures, want)?;
        // the tower's stream is the one it was loaded on, and a span that reads
        // the rows walks on another
        self.exec
            .stream
            .join(vm.stream())
            .map_err(crate::gpu::from_driver)?;
        if let Some(p) = pics
            .iter()
            .find(|p| p.embd.len() != p.nx * p.ny * self.cfg.hidden)
        {
            return Err(GpuModelError::Unsupported(format!(
                "the tower writes {} values for a {}x{} grid; the model is {} wide",
                p.embd.len(),
                p.nx,
                p.ny,
                self.cfg.hidden
            )));
        }
        Ok(pics)
    }

    /// Every pending picture prompt of a scheduler pass: all their pictures
    /// in one tower pass (same-size pictures share it, across requests), then
    /// the prompts in waves of at most a walk's rows - concurrent picture
    /// requests prefill together rather than one after another. A prompt
    /// longer than a walk takes the single-slot path. Per item: the logits
    /// and the row count.
    pub fn prefill_multimodal_batch(
        &mut self,
        items: Vec<(usize, Vec<MmChunk>)>,
    ) -> Vec<(usize, Result<(Vec<f32>, usize), GpuModelError>)> {
        let pics = match self.encode_pictures(items.iter().flat_map(|(_, c)| c.iter())) {
            Ok(p) => p,
            Err(e) => {
                let msg = e.to_string();
                return items
                    .into_iter()
                    .map(|(s, _)| (s, Err(GpuModelError::Unsupported(msg.clone()))))
                    .collect();
            }
        };
        let image_id = self.cfg.image_token_id.expect("attach_vision checked it");
        // each item's ids and plan; its pictures are the next ones in `pics`
        let mut taken = 0usize;
        let mut laid: Vec<(usize, Result<(Vec<u32>, Arc<MmPlan>), GpuModelError>)> = Vec::new();
        for (slot, chunks) in &items {
            let n = chunks
                .iter()
                .filter(|c| matches!(c, MmChunk::Image { .. }))
                .count();
            let mine = &pics[taken..taken + n];
            taken += n;
            let grids: Vec<(usize, usize)> = mine.iter().map(|p| (p.nx, p.ny)).collect();
            let plan = layout(chunks, &grids, image_id).and_then(|l| {
                if l.ids.len() > self.max_tokens {
                    return Err(GpuModelError::Unsupported(format!(
                        "prompt of {} rows (pictures included); this lane is sized for {}",
                        l.ids.len(),
                        self.max_tokens
                    )));
                }
                let plan = MmPlan {
                    rope: l.rope,
                    pictures: l.firsts.into_iter().zip(mine.iter().cloned()).collect(),
                    raw: Vec::new(),
                    delta: l.delta,
                    keys: l.keys,
                };
                Ok((l.ids, Arc::new(plan)))
            });
            laid.push((*slot, plan));
        }
        let mut out = Vec::with_capacity(laid.len());
        let mut wave: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut plans: Vec<Option<Arc<MmPlan>>> = Vec::new();
        let mut rows = 0usize;
        let flush =
            |me: &mut Self,
             wave: &mut Vec<(usize, Vec<u32>)>,
             plans: &mut Vec<Option<Arc<MmPlan>>>,
             out: &mut Vec<(usize, Result<(Vec<f32>, usize), GpuModelError>)>| {
                if wave.is_empty() {
                    return;
                }
                let walked = me.prefill_wave(wave, plans);
                for (k, (slot, ids)) in wave.iter().enumerate() {
                    me.drop_pictures(*slot);
                    let r = match &walked {
                        Ok(l) => Ok((l[k].clone(), ids.len())),
                        Err(e) => Err(GpuModelError::Unsupported(e.to_string())),
                    };
                    out.push((*slot, r));
                }
                wave.clear();
                plans.clear();
            };
        for (slot, plan) in laid {
            let (ids, plan) = match plan {
                Ok(p) => p,
                Err(e) => {
                    out.push((slot, Err(e)));
                    continue;
                }
            };
            if !wave.is_empty() && rows + ids.len() > self.walk_rows {
                flush(self, &mut wave, &mut plans, &mut out);
                rows = 0;
            }
            rows += ids.len();
            wave.push((slot, ids));
            plans.push(Some(plan));
            if rows > self.walk_rows {
                // longer than a walk: the single-slot path splits it
                flush(self, &mut wave, &mut plans, &mut out);
                rows = 0;
            }
        }
        flush(self, &mut wave, &mut plans, &mut out);
        // the scheduler matches results by slot
        out
    }

    /// Picture prompts onto the chunked queue, each with its plan and its
    /// pictures still as pixels: a prompt's pictures go through the tower
    /// when its first span is about to walk (`ensure_pictures`), so it
    /// advances in the scheduler's mixed ticks beside live decode rows and
    /// streams its first token the tick its own last row lands - not after
    /// every picture of its cohort was encoded (four pages: the second
    /// request waited out the third and fourth pages' tower too), and a
    /// prompt that resumes past its picture rows never runs the tower.
    pub fn prefill_begin_multimodal_impl(
        &mut self,
        items: Vec<(usize, Vec<MmChunk>)>,
    ) -> Vec<(usize, crate::generator::MmAdmit)> {
        use crate::generator::{GenError, MmAdmit};
        let failed = |e: &GpuModelError| MmAdmit::Failed(GenError::Backend(e.to_string()));
        let image_id = self.cfg.image_token_id.expect("attach_vision checked it");
        let mut out = Vec::with_capacity(items.len());
        for (slot, chunks) in items {
            let admit = (|| {
                let vm = self.vision.as_ref().ok_or_else(|| {
                    GpuModelError::Unsupported(
                        "loaded without a picture tower (no mmproj, or `vision = false`) - it takes no pictures".into(),
                    )
                })?;
                let grids: Vec<(usize, usize)> = chunks
                    .iter()
                    .filter_map(|c| match c {
                        MmChunk::Image { w, h, .. } => Some(vm.merged_grid(*w, *h)),
                        _ => None,
                    })
                    .collect();
                let l = layout(&chunks, &grids, image_id)?;
                let raw = l
                    .firsts
                    .into_iter()
                    .zip(chunks.into_iter().filter_map(|c| match c {
                        MmChunk::Image { rgb, w, h } => Some(Arc::new((rgb, w, h))),
                        _ => None,
                    }))
                    .collect();
                let plan = MmPlan {
                    rope: l.rope,
                    pictures: Vec::new(),
                    raw,
                    delta: l.delta,
                    keys: l.keys,
                };
                self.prefill_begin_planned(slot, l.ids, Some(Arc::new(plan)))?;
                // `PADDOCK_Q4X_EAGER_TOWER=1`: the tower at admission (A/B)
                if paddock_models::dev_var_os!("PADDOCK_Q4X_EAGER_TOWER").is_some() {
                    self.ensure_pictures(slot, 0)?;
                }
                Ok(())
            })();
            out.push((
                slot,
                admit.map_or_else(|e| failed(&e), |()| MmAdmit::Queued),
            ));
        }
        out
    }

    /// Run a queued picture prompt's pictures through the tower (or serve
    /// them from the store) ahead of its first walked span, which starts at
    /// row `from`; a no-op once they are, and for a text prompt. Pictures
    /// wholly before `from` (a prefix-cache resume past them) never run.
    pub(super) fn ensure_pictures(
        &mut self,
        slot: usize,
        from: usize,
    ) -> Result<(), GpuModelError> {
        let Some(plan) = self.mm[slot].as_ref().filter(|p| !p.raw.is_empty()) else {
            return Ok(());
        };
        let vm = self
            .vision
            .as_ref()
            .expect("a plan with pictures has a tower");
        let raw: Vec<_> = plan
            .raw
            .iter()
            .filter(|(first, p)| {
                let (nx, ny) = vm.merged_grid(p.1, p.2);
                first + nx * ny > from
            })
            .cloned()
            .collect();
        if raw.is_empty() {
            Arc::make_mut(self.mm[slot].as_mut().expect("checked above"))
                .raw
                .clear();
            return Ok(());
        }
        let want: Vec<(&[u8], usize, usize)> = raw
            .iter()
            .map(|(_, p)| (p.0.as_slice(), p.1, p.2))
            .collect();
        let t0 = std::time::Instant::now();
        let pics = self.encode_pixels(&want)?;
        tracing::debug!(
            slot,
            pictures = want.len(),
            ms = t0.elapsed().as_secs_f64() * 1e3,
            "qwen4exp picture tower"
        );
        let plan = Arc::make_mut(self.mm[slot].as_mut().expect("checked above"));
        plan.pictures = raw.iter().map(|(first, _)| *first).zip(pics).collect();
        plan.raw.clear();
        Ok(())
    }

    /// The pictures are in the KV once the prompt is walked; keep the rope
    /// and the keys.
    pub(super) fn drop_pictures(&mut self, slot: usize) {
        if let Some(plan) = self.mm[slot].take() {
            let plan = Arc::try_unwrap(plan).unwrap_or_else(|p| MmPlan {
                rope: p.rope.clone(),
                pictures: Vec::new(),
                raw: Vec::new(),
                delta: p.delta,
                keys: p.keys.clone(),
            });
            self.mm[slot] = Some(Arc::new(MmPlan {
                pictures: Vec::new(),
                raw: Vec::new(),
                ..plan
            }));
        }
    }

    /// Prefill a prompt of text and pictures into `slot`: the last row's
    /// logits and the row count (picture rows included - what usage reports).
    pub fn prefill_multimodal(
        &mut self,
        slot: usize,
        chunks: &[MmChunk],
    ) -> Result<(Vec<f32>, usize), GpuModelError> {
        let pics = self.encode_pictures(chunks.iter())?;
        let grids: Vec<(usize, usize)> = pics.iter().map(|p| (p.nx, p.ny)).collect();
        let image_id = self.cfg.image_token_id.expect("attach_vision checked it");
        let Layout {
            ids,
            keys,
            rope,
            firsts,
            delta,
        } = layout(chunks, &grids, image_id)?;
        if ids.len() > self.max_tokens {
            return Err(GpuModelError::Unsupported(format!(
                "prompt of {} rows (pictures included); this lane is sized for {}",
                ids.len(),
                self.max_tokens
            )));
        }
        // resume like text, on the radix keys
        let start = self.prefix_resume(slot, &keys)?;
        self.mm_pending = Some(Arc::new(MmPlan {
            rope,
            pictures: firsts.into_iter().zip(pics).collect(),
            raw: Vec::new(),
            delta,
            keys,
        }));
        let logits = self.prefill_from(slot, &ids, start);
        self.mm_pending = None;
        self.drop_pictures(slot);
        Ok((logits?, ids.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_planes() {
        let chunks = vec![
            MmChunk::Text(vec![1, 2]),
            MmChunk::Image {
                rgb: Vec::new(),
                w: 0,
                h: 0,
            },
            MmChunk::Text(vec![3]),
        ];
        let Layout {
            ids,
            keys,
            rope,
            firsts,
            delta,
        } = layout(&chunks, &[(3, 2)], 9).unwrap();
        assert_eq!(&keys[..2], &[1, 2]);
        assert!(keys[2..8].iter().all(|&k| k & 0x8000_0000 != 0));
        assert_eq!(keys[8], 3);
        assert_eq!(ids, vec![1, 2, 9, 9, 9, 9, 9, 9, 3]);
        assert_eq!(firsts, vec![2]);
        // the grid at cursor 2: h over rows, w over columns
        assert_eq!(rope[2], [2, 2, 2]);
        assert_eq!(rope[4], [2, 2, 4]);
        assert_eq!(rope[5], [2, 3, 2]);
        // text after the picture: cursor 2 + max(3, 2)
        assert_eq!(rope[8], [5, 5, 5]);
        assert_eq!(delta, 6 - 9);
        let plan = MmPlan {
            rope,
            pictures: Vec::new(),
            raw: Vec::new(),
            delta,
            keys,
        };
        assert_eq!(plan.rope_at(9), [6, 6, 6]);
        // a slot with no plan rotates by the position as given
        let plans = vec![None, Some(Arc::new(plan))];
        let (r, b) = rope_planes(&plans, [(0, 7, 0), (1, 5, 0), (1, 9, 0)].into_iter(), 4);
        assert_eq!(&r[0..3], &[7, 2, 6]);
        assert_eq!(&r[3..6], &[7, 3, 6]);
        assert_eq!(&r[9..12], &[7, 2, 6]);
        // block-start: row 7 opens at 4, row 5 at 2 (a picture row), row 9 at 6
        assert_eq!(&b[0..3], &[4, 2, 2]);
        assert_eq!(&b[3..6], &[4, 2, 3]);
        assert_eq!(&b[6..9], &[4, 2, 3]);
    }
}
