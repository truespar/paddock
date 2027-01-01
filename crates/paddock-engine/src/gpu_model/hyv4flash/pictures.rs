//! Pictures in a prompt. Hy4's tower is the Qwen tower with seams of its own
//! (qwen35/vision_src.rs); every merged row of a picture ends in a learned
//! newline, which here is one more column of its grid.
//!
//! A slot knows a picture's row by a key of the picture's content and the
//! row's place in it, above every token id: the prefix cache tells two pictures
//! apart and finds one sent again, and the Engram reads any of them as the
//! image token. What the pass puts in such a row is the tower's output, before
//! the state's four streams are made of it.
//!
//! A row turns by three positions. Text has the same one on every axis; a
//! picture's rows share the first and count rows and columns from it on the
//! others, and the text behind goes on past the longer edge. So a slot keeps
//! its pictures' places for as long as it lives, and their pixels and
//! embeddings only until the pass that reads them.

use std::sync::Arc;

use super::HyV4FlashGpu;
use super::load::bad;
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::picture_store::{PictureStore, picture_key};
use crate::gpu_model::prefix_cache::image_key_row;
use crate::gpu_model::qwen35::pictures::{Picture, PictureEmbd, encode_with_store};
use crate::gpu_model::qwen35::vision::VisionModel;
use crate::service::MmChunk;

/// A row of a picture, among token ids.
pub(super) const ROW: u32 = 0x8000_0000;

/// Largest pictures the store holds, to serve one sent again.
const KEPT: u64 = 4;

pub(crate) struct Tower {
    pub vm: VisionModel,
    store: PictureStore<PictureEmbd>,
}

impl Tower {
    /// `width`: the model's.
    pub(super) fn new(vm: VisionModel, width: usize) -> Self {
        let largest = u64::from(vm.budget().max_tokens) * width as u64 * 4;
        Self {
            vm,
            store: PictureStore::new(KEPT * largest),
        }
    }

    /// Device bytes beside the weights: the widest pass and the store.
    pub(super) fn reserve(&self) -> u64 {
        let widest = self.vm.budget().max_tokens as usize * 4;
        self.vm.pass_bytes(widest) + self.store.budget()
    }
}

type Pixels = (Vec<u8>, usize, usize);

/// A picture in a slot.
#[derive(Clone)]
struct Seen {
    /// its first row in the slot, and the position that one turns by
    first: usize,
    from: u32,
    /// its newlines are a column
    cols: usize,
    rows: usize,
    /// until the pass over its last row
    pixels: Option<Arc<Pixels>>,
    embd: Option<Picture>,
}

impl Seen {
    fn end(&self) -> usize {
        self.first + self.cols * self.rows
    }
}

/// A slot's pictures in order.
#[derive(Clone, Default)]
pub(crate) struct Pictures(Vec<Seen>);

/// `len` rows of a picture from `src` on, for a pass's rows from `dst` on.
pub(super) struct Shown {
    pub dst: usize,
    pub src: usize,
    pub len: usize,
    pub embd: Picture,
}

impl Pictures {
    /// What the slot's row `pos` turns by: (time, height, width).
    pub(super) fn turn(&self, pos: usize) -> [u32; 3] {
        let before = self.0.partition_point(|p| p.first <= pos);
        let Some(p) = before.checked_sub(1).map(|i| &self.0[i]) else {
            return [pos as u32; 3];
        };
        if pos < p.end() {
            let j = pos - p.first;
            let (row, col) = ((j / p.cols) as u32, (j % p.cols) as u32);
            return [p.from, p.from + row, p.from + col];
        }
        [p.from + p.cols.max(p.rows) as u32 + (pos - p.end()) as u32; 3]
    }

    /// The rows of pictures among the slot's rows `from..to`, which are a
    /// pass's from `at` on.
    pub(super) fn shown(
        &self,
        (from, to): (usize, usize),
        at: usize,
        out: &mut Vec<Shown>,
    ) -> Result<(), GpuModelError> {
        for p in &self.0 {
            let (a, b) = (p.first.max(from), p.end().min(to));
            if a >= b {
                continue;
            }
            let embd = p.embd.clone();
            out.push(Shown {
                dst: at + a - from,
                src: a - p.first,
                len: b - a,
                embd: embd.ok_or_else(|| bad("a picture's rows without the picture"))?,
            });
        }
        Ok(())
    }

    /// Where the last of them ends, 0 without any.
    pub(super) fn end(&self) -> usize {
        self.0.last().map_or(0, Seen::end)
    }

    /// The slot holds `len` rows: the pictures among them are read.
    pub(super) fn settle(&mut self, len: usize) {
        for p in self.0.iter_mut().filter(|p| p.end() <= len) {
            (p.pixels, p.embd) = (None, None);
        }
    }
}

/// A prompt's rows as its slot keeps them, and its pictures; `grid` is what the
/// tower makes of a picture of that size: (columns, rows).
fn lay_out(
    chunks: Vec<MmChunk>,
    grid: impl Fn(usize, usize) -> (usize, usize),
) -> Result<(Vec<u32>, Pictures), GpuModelError> {
    let (mut ids, mut pics) = (Vec::new(), Pictures::default());
    for c in chunks {
        match c {
            MmChunk::Text(t) => ids.extend(t),
            MmChunk::Image { rgb, w, h } => {
                if w == 0 || h == 0 || rgb.len() != 3 * w * h {
                    return Err(bad(format!("{} bytes of a {w}x{h} picture", rgb.len())));
                }
                let (cols, rows) = grid(w, h);
                let first = ids.len();
                let k = picture_key(&rgb, w, h);
                let hash = u64::from_le_bytes(k[..8].try_into().expect("a 32-byte key"));
                ids.extend((0..cols * rows).map(|j| image_key_row(hash, j)));
                let [from, ..] = pics.turn(first);
                pics.0.push(Seen {
                    first,
                    from,
                    cols,
                    rows,
                    pixels: Some(Arc::new((rgb, w, h))),
                    embd: None,
                });
            }
            _ => return Err(bad("it reads text and pictures, nothing else")),
        }
    }
    Ok((ids, pics))
}

impl HyV4FlashGpu {
    /// A prompt with pictures as rows and places; the tower has yet to run.
    pub(super) fn read_chunks(
        &self,
        chunks: Vec<MmChunk>,
    ) -> Result<(Vec<u32>, Pictures), GpuModelError> {
        let t = self.tower.as_ref().ok_or_else(|| {
            bad("loaded without its picture tower (`vision = false`) - it takes no pictures")
        })?;
        lay_out(chunks, |w, h| t.vm.merged_grid(w, h))
    }

    /// The pictures whose rows are among each slot's next `n`, through the
    /// tower or out of the store.
    pub(super) fn look(&mut self, spans: &[(usize, usize)]) -> Result<(), GpuModelError> {
        let Self { tower, kv, cfg, .. } = self;
        let Some(t) = tower.as_mut() else {
            return Ok(());
        };
        let mut want: Vec<((usize, usize), Arc<Pixels>)> = Vec::new();
        for &(slot, n) in spans.iter().filter(|s| s.0 < kv.slots) {
            let at = kv.len(slot);
            for (i, p) in kv.pictures[slot].0.iter().enumerate() {
                if let (true, None, Some(px)) =
                    (p.first < at + n && at < p.end(), &p.embd, &p.pixels)
                {
                    want.push(((slot, i), px.clone()));
                }
            }
        }
        if want.is_empty() {
            return Ok(());
        }
        let pixels: Vec<(&[u8], usize, usize)> = want
            .iter()
            .map(|(_, p)| (p.0.as_slice(), p.1, p.2))
            .collect();
        let got = encode_with_store(&t.vm, &mut t.store, &pixels)?;
        for (((slot, i), _), pic) in want.iter().zip(got) {
            let p = &mut kv.pictures[*slot].0[*i];
            let w = cfg.hidden;
            if (pic.nx, pic.ny) != (p.cols, p.rows) || pic.embd.len() != p.cols * p.rows * w {
                return Err(bad(format!(
                    "the tower made {}x{} of a picture laid out as {}x{}",
                    pic.nx, pic.ny, p.cols, p.rows
                )));
            }
            p.embd = Some(pic);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_between_text() {
        let px = |v: u8| MmChunk::Image {
            rgb: vec![v; 12],
            w: 2,
            h: 2,
        };
        let chunks = vec![
            MmChunk::Text(vec![5, 6]),
            px(1),
            MmChunk::Text(vec![7, 8]),
            px(2),
            MmChunk::Text(vec![9]),
        ];
        // two rows of two cells and a newline
        let (ids, pics) = lay_out(chunks, |_, _| (3, 2)).unwrap();
        assert_eq!(ids.len(), 2 + 6 + 2 + 6 + 1);
        assert_eq!((ids[0], ids[8], ids[16]), (5, 7, 9));
        assert!(ids[2..8].iter().chain(&ids[10..16]).all(|k| k & ROW != 0));
        assert_ne!(ids[2..8], ids[10..16]);
        let turns: Vec<_> = (0..18).map(|p| pics.turn(p)).collect();
        assert_eq!(turns[1], [1; 3]);
        assert_eq!(turns[2..5], [[2, 2, 2], [2, 2, 3], [2, 2, 4]]);
        assert_eq!(turns[5..8], [[2, 3, 2], [2, 3, 3], [2, 3, 4]]);
        // on past the longer edge, which is the row with its newline
        assert_eq!(turns[8..10], [[5; 3], [6; 3]]);
        assert_eq!((turns[10], turns[15]), ([7, 7, 7], [7, 8, 9]));
        // and so does what the slot has yet to write
        assert_eq!(turns[16..], [[10; 3], [11; 3]]);
    }

    #[test]
    fn a_broken_picture_is_refused() {
        let c = MmChunk::Image {
            rgb: vec![0; 11],
            w: 2,
            h: 2,
        };
        assert!(lay_out(vec![c], |_, _| (3, 2)).is_err());
    }
}
