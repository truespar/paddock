//! Picture prompts: a request's interleaved text / picture chunks laid out as
//! one prompt, each picture's projected rows written over its `[IMG]` rows
//! right after a pass's embedding.
//!
//! A picture is one `[IMG]` placeholder in the rendered prompt (the runner
//! cuts it there); here it becomes mistral_common's run - each grid row its
//! columns of `[IMG]` then `[IMG_BREAK]`, the last break an `[IMG_END]` - and
//! only the `[IMG]` rows take picture rows (the breaks keep their own
//! embeddings). A request's picture rows sit back to back in one plane in
//! `[IMG]` order, so the `[IMG]` rows of any span of the prompt take one
//! contiguous slice of it.

use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::mistral5 as m5;
use paddock_models::mistral5::vision as mv;

use super::GpuMistral5;
use super::forward::{Logits, Seg};
use super::vision::{Picture, PictureRows};
use crate::generator::VisionBudget;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::service::MmChunk;

/// A laid-out picture prompt: its ids, the prompt position of every `[IMG]`
/// row in order, and their projected rows (`[n][3072]` f32).
pub(crate) struct MmPrompt {
    pub ids: Vec<u32>,
    pub img_pos: Vec<u32>,
    pub feats: CudaSlice<f32>,
    /// the prefix cache's key: the ids with each `[IMG]` row an id of its
    /// picture's digest and place (two pictures never share a path)
    pub key: Vec<u32>,
}

/// Projected picture rows kept by the picture's digest (its size and RGB
/// bytes), LRU within [`STORE_BYTES`]: a picture a conversation re-sends -
/// every turn of a chat about one picture - skips the tower.
#[derive(Default)]
pub(crate) struct PictureStore {
    map: std::collections::HashMap<[u8; 32], (Arc<PictureRows>, u64)>,
    bytes: u64,
    tick: u64,
}

/// Device bytes the picture store keeps.
const STORE_BYTES: u64 = 1 << 30;

impl PictureStore {
    fn get(&mut self, d: &[u8; 32]) -> Option<Arc<PictureRows>> {
        self.tick += 1;
        let t = self.tick;
        self.map.get_mut(d).map(|e| {
            e.1 = t;
            e.0.clone()
        })
    }

    fn put(&mut self, d: [u8; 32], rows: Arc<PictureRows>) {
        let b = (rows.n * m5::WIDTH * 4) as u64;
        if b > STORE_BYTES {
            return;
        }
        while self.bytes + b > STORE_BYTES {
            let Some((&k, _)) = self.map.iter().min_by_key(|(_, v)| v.1) else {
                break;
            };
            if let Some((r, _)) = self.map.remove(&k) {
                self.bytes -= (r.n * m5::WIDTH * 4) as u64;
            }
        }
        self.tick += 1;
        self.bytes += b;
        self.map.insert(d, (rows, self.tick));
    }
}

/// A picture's digest: its size and RGB bytes.
fn digest(p: &Picture<'_>) -> [u8; 32] {
    let mut hs = blake3::Hasher::new();
    hs.update(&(p.w as u64).to_le_bytes());
    hs.update(&(p.h as u64).to_le_bytes());
    hs.update(p.rgb);
    *hs.finalize().as_bytes()
}

/// The picture rows a pass writes: pass segment `seg`, which starts at
/// prompt position `off` of `prompt`.
pub(crate) struct Overlay {
    pub seg: usize,
    pub prompt: Arc<MmPrompt>,
    pub off: usize,
}

type Layout<'a> = (Vec<u32>, Vec<u32>, Vec<Picture<'a>>);

/// The prompt with every picture expanded to its run.
fn layout(chunks: &[MmChunk]) -> Result<Layout<'_>, String> {
    let mut ids = Vec::new();
    let mut img_pos = Vec::new();
    let mut pics = Vec::new();
    for c in chunks {
        match c {
            MmChunk::Text(t) => ids.extend_from_slice(t),
            MmChunk::Image { rgb, w, h } => {
                let (cols, rows) = mv::grid(*w, *h)?;
                let run = mv::prompt_run(cols, rows);
                for (k, &t) in run.iter().enumerate() {
                    if t == m5::IMG {
                        img_pos.push((ids.len() + k) as u32);
                    }
                }
                ids.extend(run);
                pics.push(Picture { rgb, w: *w, h: *h });
            }
            _ => return Err("Mistral 5 takes text and pictures".into()),
        }
    }
    Ok((ids, img_pos, pics))
}

impl GpuMistral5 {
    /// Lay out `chunks` and encode their pictures.
    pub(crate) fn mm_prompt(&mut self, chunks: &[MmChunk]) -> Result<Arc<MmPrompt>, GpuModelError> {
        let (ids, img_pos, pics) = layout(chunks).map_err(GpuModelError::Unsupported)?;
        let e = self.exec.clone();
        let tower = self.vision.as_mut().ok_or_else(|| {
            GpuModelError::Unsupported("this endpoint serves Mistral 5 without pictures".into())
        })?;
        // the store answers the pictures it holds; the tower encodes the rest
        let digests: Vec<[u8; 32]> = pics.iter().map(digest).collect();
        let mut rows: Vec<Option<Arc<PictureRows>>> =
            digests.iter().map(|d| self.pic_store.get(d)).collect();
        let miss: Vec<usize> = (0..pics.len()).filter(|&i| rows[i].is_none()).collect();
        if !miss.is_empty() {
            let todo: Vec<Picture<'_>> = miss
                .iter()
                .map(|&i| Picture {
                    rgb: pics[i].rgb,
                    w: pics[i].w,
                    h: pics[i].h,
                })
                .collect();
            for (&i, r) in miss.iter().zip(tower.encode(&e, &todo)?) {
                self.pic_store.put(digests[i], r.clone());
                rows[i] = Some(r);
            }
        }
        let rows: Vec<Arc<PictureRows>> = rows.into_iter().map(|r| r.expect("filled")).collect();
        // the cache key: each picture's [IMG] rows from its digest (the high
        // bit set - no vocabulary id has it - so a key row never meets a text
        // token), in the order the rows sit
        let mut key = ids.clone();
        let mut at = 0usize;
        for (p, d) in pics.iter().zip(&digests) {
            let base = u32::from_le_bytes(d[..4].try_into().expect("4 bytes"));
            let (cols, rows_n) = mv::grid(p.w, p.h).map_err(GpuModelError::Unsupported)?;
            for k in 0..cols * rows_n {
                let r = img_pos[at + k] as usize;
                key[r] = 0x8000_0000
                    | (base.wrapping_add((k as u32).wrapping_mul(0x9E37_79B9)) & 0x7FFF_FFFF);
            }
            at += cols * rows_n;
        }
        let w = m5::WIDTH;
        let n: usize = rows.iter().map(|r| r.n).sum();
        debug_assert_eq!(n, img_pos.len());
        let mut feats = e.alloc(n.max(1) * w)?;
        let mut at = 0;
        for r in &rows {
            e.copy_region(&r.rows, 0, &mut feats, at * w, r.n * w)?;
            at += r.n;
        }
        Ok(Arc::new(MmPrompt {
            ids,
            img_pos,
            feats,
            key,
        }))
    }

    /// Write the overlays' picture rows over this pass's embedded streams
    /// (`segs` the pass's segments).
    pub(crate) fn apply_overlay(&mut self, segs: &[Seg<'_>]) -> Result<(), GpuModelError> {
        let w = m5::WIDTH;
        let e = self.exec.clone();
        let overlay = std::mem::take(&mut self.overlay);
        for ov in &overlay {
            let first: usize = segs[..ov.seg].iter().map(|s| s.ids.len()).sum();
            let len = segs[ov.seg].ids.len();
            let pos = &ov.prompt.img_pos;
            let lo = pos.partition_point(|&p| (p as usize) < ov.off);
            let hi = pos.partition_point(|&p| (p as usize) < ov.off + len);
            if lo == hi {
                continue;
            }
            let rows: Vec<u32> = pos[lo..hi]
                .iter()
                .map(|&p| (first + p as usize - ov.off) as u32)
                .collect();
            let s = &mut self.scratch;
            e.copy_region(&ov.prompt.feats, lo * w, &mut s.img_feats, 0, (hi - lo) * w)?;
            e.m5_htod_at(&rows, &mut s.img_rows, 0)?;
            e.m5_img_rows(&mut s.streams, &s.img_rows, &s.img_feats, hi - lo, w)?;
        }
        self.overlay = overlay;
        Ok(())
    }

    /// A picture prompt prefilled whole on `slot` (from position 0): its last
    /// logits and the rows the slot holds.
    pub(crate) fn prefill_mm(
        &mut self,
        slot: usize,
        chunks: &[MmChunk],
    ) -> Result<(Vec<f32>, usize), GpuModelError> {
        let mp = self.mm_prompt(chunks)?;
        if mp.ids.is_empty() || mp.ids.len() > self.max_ctx {
            return Err(GpuModelError::ContextExceeded {
                got: mp.ids.len(),
                max: self.max_ctx,
            });
        }
        let (start, cap) = self.cache_begin(slot, &mp.key)?;
        let rows = self.scratch.rows;
        let n = mp.ids.len();
        let mut out = Vec::new();
        let mut done = start;
        while done < n {
            let end = (done + rows).min(n);
            let seg = Seg {
                slot,
                ids: &mp.ids[done..end],
                want: if end == n { Logits::Last } else { Logits::None },
                stash: false,
                next: mp.ids.get(end).copied(),
                cap: cap
                    .filter(|&(row, _)| row >= done && row < end)
                    .map(|(row, idx)| (row - done, idx)),
            };
            self.overlay = vec![Overlay {
                seg: 0,
                prompt: mp.clone(),
                off: done,
            }];
            let r = self.forward_segs(&[seg], &mut |_, _, l| out = l.to_vec());
            self.overlay.clear();
            r?;
            done = end;
        }
        self.cache_land(slot);
        Ok((out, n))
    }

    /// Gates: one picture through the processor alone - its f16 patch rows
    /// (`[patches][592]`).
    pub fn picture_patch_rows(
        &mut self,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<Vec<half::f16>, GpuModelError> {
        let e = self.exec.clone();
        let tower = self
            .vision
            .as_mut()
            .ok_or_else(|| GpuModelError::Unsupported("no picture tower".into()))?;
        tower.patch_rows(&e, &Picture { rgb, w, h })
    }

    /// Gates: one picture's projected rows (`[n][3072]`) and its tower
    /// output before the projector (`[4 n][2048]`).
    pub fn picture_rows(
        &mut self,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), GpuModelError> {
        let e = self.exec.clone();
        let tower = self
            .vision
            .as_mut()
            .ok_or_else(|| GpuModelError::Unsupported("no picture tower".into()))?;
        let r = tower.encode(&e, &[Picture { rgb, w, h }])?;
        let x = tower.last_tower_rows(&e, 4 * r[0].n)?;
        Ok((e.m5_to_host(&r[0].rows, r[0].n * m5::WIDTH)?, x))
    }

    /// Gates: `chunks` laid out and prefilled on slot 0 with every row's
    /// greedy pick - (the laid-out ids, the picks).
    pub fn mm_top1_all(
        &mut self,
        chunks: &[MmChunk],
    ) -> Result<(Vec<u32>, Vec<u32>), GpuModelError> {
        let mp = self.mm_prompt(chunks)?;
        self.kv.reset_slot(&self.exec, 0)?;
        self.spec_reset_slot(0, false);
        let rows = self.scratch.rows;
        let n = mp.ids.len();
        let mut picks = vec![0u32; n];
        let mut done = 0;
        while done < n {
            let end = (done + rows).min(n);
            let seg = Seg::new(0, &mp.ids[done..end], Logits::All);
            self.overlay = vec![Overlay {
                seg: 0,
                prompt: mp.clone(),
                off: done,
            }];
            let base = done;
            let r = self.forward_segs(&[seg], &mut |_, r, l| {
                let mut best = 0usize;
                for (i, &v) in l.iter().enumerate() {
                    if v > l[best] {
                        best = i;
                    }
                }
                picks[base + r] = best as u32;
            });
            self.overlay.clear();
            r?;
            done = end;
        }
        Ok((mp.ids.clone(), picks))
    }

    /// What a picture costs this endpoint: 784 pixels a token, the longest
    /// side capped at 1540 by the processor's own resize (which never takes
    /// a picture past 55 x 55 tokens).
    pub(crate) fn vision_budget_impl(&self) -> Option<VisionBudget> {
        self.vision.as_ref()?;
        let unit = mv::UNIT as u64;
        let side = mv::MAX_SIDE as u64;
        let max_side_tokens = side.div_ceil(unit) as u32;
        Some(VisionBudget {
            max_pixels: side * side,
            min_pixels: 1,
            max_edge: Some(mv::MAX_SIDE as u32),
            pixels_per_token: unit * unit,
            max_tokens: max_side_tokens * max_side_tokens,
            min_tokens: 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_expands_to_its_grid_run() {
        let rgb = vec![0u8; 56 * 28 * 3];
        let chunks = [
            MmChunk::Text(vec![1, 3]),
            MmChunk::Image {
                rgb: rgb.clone(),
                w: 56,
                h: 28,
            },
            MmChunk::Text(vec![4]),
        ];
        let (ids, pos, pics) = layout(&chunks).unwrap();
        // 56 x 28 is 2 x 1 tokens: [IMG] [IMG] [IMG_END]
        assert_eq!(ids, [1, 3, m5::IMG, m5::IMG, m5::IMG_END, 4]);
        assert_eq!(pos, [2, 3]);
        assert_eq!(pics.len(), 1);
    }
}
