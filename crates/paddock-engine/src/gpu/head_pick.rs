//! The best tokens of a decode walk's rows without their logits (pack slots
//! 1196 and 1197, gemm/head_pick.cuh): a copy of the output head in two bits a
//! weight finds them, and the head itself is read for those alone.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

use super::error::{check, drv};
use super::{GpuError, GpuExecutor, PlaneWords};

/// The ids a row gets back.
pub const HEAD_PICKS: usize = 64;
/// Rows a launch takes at most.
const ROWS: usize = 32;

// The copy's layout, gemm/head_pick.cuh's: tasks of two tiles of outputs, a
// tile's codes and scales by units of columns.
const TILE: usize = 16;
const TASK: usize = 2 * TILE;
const UNIT: usize = 256;
const BLOCK: usize = 16;
/// An output's bytes of a unit: its codes, its blocks' scales.
const CODES: usize = UNIT / 4;
const SCALES: usize = UNIT / BLOCK;
const TILE_BYTES: usize = TILE * (CODES + SCALES);
/// A block's largest scale: thrice it is inside an s8.
const TOP: f32 = 42.0;

/// The bytes of a task of outputs of `k` columns.
fn task_bytes(k: usize) -> usize {
    TASK * 4 + k / UNIT * 2 * TILE_BYTES
}

/// The bytes of [`bf16_to_head_copy`]'s copy of a `[vocab, k]` output head.
pub fn head_copy_bytes(k: usize, vocab: usize) -> usize {
    vocab / TASK * task_bytes(k)
}

/// An output head's copy in two bits a weight ([`bf16_to_head_copy`]).
pub struct HeadCopy {
    image: CudaSlice<u8>,
    in_dim: usize,
    vocab: usize,
}

impl HeadCopy {
    pub fn bytes(&self) -> usize {
        self.image.len()
    }
}

fn weight(c: &[u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)
}

/// The place of a block's `i`-th column among its codes.
fn place(i: usize) -> usize {
    (i & 8) | (i & 3) << 1 | (i >> 2 & 1)
}

/// The scale whose ones and threes come nearest a block's weights: the best of
/// five, each the least squares' own once a bound in shares of the block's rms
/// has said which weights are threes.
fn block_scale(y: &[f32; BLOCK]) -> f32 {
    let rms = (y.iter().map(|v| v * v).sum::<f32>() / BLOCK as f32).sqrt();
    let mut best = (f32::INFINITY, 0.0);
    for share in [0.40, 0.45, 0.50, 0.55, 0.60] {
        let of = y.map(|v| {
            if v.abs() >= 2.0 * share * rms {
                3.0
            } else {
                1.0
            }
        });
        let dot: f32 = y.iter().zip(&of).map(|(v, m)| m * v.abs()).sum();
        let s = dot / of.iter().map(|m| m * m).sum::<f32>();
        let err: f32 = y
            .iter()
            .zip(&of)
            .map(|(v, m)| (m * s - v.abs()).powi(2))
            .sum();
        if err < best.0 {
            best = (err, s);
        }
    }
    best.1
}

/// Output `o` of its task, less the mean output.
fn encode(row: &[[u8; 2]], mean: &[f32], o: usize, task: &mut [u8]) {
    let x: Vec<f32> = row.iter().zip(mean).map(|(c, m)| weight(c) - m).collect();
    let blocks = x.as_chunks::<BLOCK>().0;
    let scales: Vec<f32> = blocks.iter().map(block_scale).collect();
    let one = (scales.iter().copied().fold(0.0, f32::max) / TOP).max(1e-30);
    task[o * 4..][..4].copy_from_slice(&one.to_le_bytes());
    let (tile, r) = (o / TILE, o % TILE);
    for (b, (y, s)) in blocks.iter().zip(scales).enumerate() {
        let s = (s / one).round_ties_even().clamp(1.0, TOP);
        // a code c stands for 2c - 3
        let codes = y.iter().enumerate().fold(0u32, |codes, (i, &v)| {
            let three = u32::from(v.abs() > 2.0 * s * one);
            let c = if v < 0.0 { 1 - three } else { 2 + three };
            codes | c << (2 * place(i))
        });
        let (unit, j) = (b / SCALES, b % SCALES);
        let at = TASK * 4 + (2 * unit + tile) * TILE_BYTES;
        task[at + r * CODES + j * 4..][..4].copy_from_slice(&codes.to_le_bytes());
        task[at + TILE * CODES + r * SCALES + j] = s as u8;
    }
}

/// A bf16 `[vocab, k]` output head (little-endian pairs) as slot 1197's copy of
/// it: an output less the mean one is a row's distance above its mean logit,
/// its weights -3, -1, 1 or 3 over a block's scale of 1 to 42 over its own.
/// Host-side load-time work, shared by the host's cores as `bf16_to_b8`.
/// `None` for a head with a weight that is not finite, or one that is not
/// whole tasks of whole units.
pub fn bf16_to_head_copy(raw: &[u8], k: usize) -> Option<Vec<u8>> {
    let w = raw.as_chunks::<2>().0;
    if k == 0 || !k.is_multiple_of(UNIT) || w.is_empty() || !w.len().is_multiple_of(k * TASK) {
        return None;
    }
    let tasks = w.len() / (k * TASK);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let per = tasks.div_ceil(threads);
    let shares = || w.chunks(per * TASK * k);
    let mut sums = vec![0f64; shares().len() * k];
    std::thread::scope(|s| {
        for (rows, sum) in shares().zip(sums.chunks_mut(k)) {
            s.spawn(move || {
                for row in rows.chunks_exact(k) {
                    for (s, c) in sum.iter_mut().zip(row) {
                        *s += f64::from(weight(c));
                    }
                }
            });
        }
    });
    let mean: Vec<f32> = (0..k)
        .map(|i| sums.iter().skip(i).step_by(k).sum::<f64>() / (tasks * TASK) as f64)
        .map(|m| m as f32)
        .collect();
    if !mean.iter().all(|m| m.is_finite()) {
        return None;
    }
    let bytes = task_bytes(k);
    let mut image = vec![0u8; tasks * bytes];
    std::thread::scope(|s| {
        for (rows, out) in shares().zip(image.chunks_mut(per * bytes)) {
            let mean = &mean;
            s.spawn(move || {
                for (rows, task) in rows.chunks_exact(TASK * k).zip(out.chunks_exact_mut(bytes)) {
                    for (o, row) in rows.chunks_exact(k).enumerate() {
                        encode(row, mean, o, task);
                    }
                }
            });
        }
    });
    Some(image)
}

impl GpuExecutor {
    /// The bytes [`Self::head_pick`] works in over a `[vocab, in_dim]` head: 0
    /// where the pack or the device does not offer it.
    fn head_pick_bytes(&self, in_dim: usize, vocab: usize) -> usize {
        match (self.kernels.head_pick, self.kernels.head_pick_room) {
            // SAFETY: ABI contract (slot 1196): a pure function of its arguments
            (Some(_), Some(f)) => (unsafe { f(in_dim as u32, vocab as u32) }) as usize,
            _ => 0,
        }
    }

    /// Whether the pack has [`Self::head_pick`]'s two slots.
    pub fn has_head_pick(&self) -> bool {
        self.kernels.head_pick.is_some() && self.kernels.head_pick_room.is_some()
    }

    /// Whether [`Self::head_pick`] takes a `[vocab, in_dim]` output head.
    pub fn head_pick_takes(&self, in_dim: usize, vocab: usize) -> bool {
        self.head_pick_bytes(in_dim, vocab) > 0
    }

    /// Seats [`bf16_to_head_copy`]'s copy of a `[vocab, in_dim]` output head.
    pub fn head_copy_upload(
        &self,
        image: &[u8],
        in_dim: usize,
        vocab: usize,
    ) -> Result<HeadCopy, GpuError> {
        if image.len() != head_copy_bytes(in_dim, vocab) || !self.head_pick_takes(in_dim, vocab) {
            return Err(GpuError::Unsupported(format!(
                "head_copy_upload: {} bytes for a head of [{vocab}, {in_dim}]",
                image.len()
            )));
        }
        Ok(HeadCopy {
            image: self.stream.clone_htod(image).map_err(drv)?,
            in_dim,
            vocab,
        })
    }

    /// What [`Self::head_pick`] works in over `c`: one stream's.
    pub fn head_pick_room(&self, c: &HeadCopy) -> Result<CudaSlice<u8>, GpuError> {
        self.alloc_u8(self.head_pick_bytes(c.in_dim, c.vocab))
    }

    /// The [`HEAD_PICKS`] best of the ids it reads of rows `x` `[rows,
    /// in_dim]` over the first `vocab` outputs of `head`, whose copy `c` is
    /// (slot 1197): `out [rows, HEAD_PICKS, 2]`, each (id, logit bits) in
    /// [`Self::topk_rows`]' order of [`Self::nvf4_gemm_stream`]'s logits - the
    /// same bits - but best first. `margins`, one a row: how many logits below
    /// the row's best by the copy an id may lie and be read; the 64 nearest
    /// are in any case. An id the copy puts lower is missed, so the picks are
    /// `topk_rows`' only where the copy read all of those (a tie of the 64th
    /// it did not read included). A row the copy cannot tell - fewer than 64
    /// ids above its floor, more than 1024 to read, or a margin that reaches
    /// under the floor - is `0xFFFFFFFF` and -inf throughout: what the margin
    /// asks for is never trimmed. No row's result depends on the others or
    /// their number.
    #[allow(clippy::too_many_arguments)]
    pub fn head_pick(
        &self,
        c: &HeadCopy,
        head: PlaneWords<'_>,
        x: &CudaSlice<f32>,
        vocab: usize,
        margins: &[u8],
        out: &mut CudaSlice<u32>,
        room: &mut CudaSlice<u8>,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .head_pick
            .ok_or(GpuError::MissingOp("head_pick"))?;
        let (rows, k) = (margins.len(), c.in_dim);
        let bytes = self.head_pick_bytes(k, vocab);
        if (head.in_dim, head.out_dim) != (k, c.vocab)
            || vocab > c.vocab
            || bytes == 0
            || room.len() < bytes
            || x.len() < rows * k
            || out.len() < rows * HEAD_PICKS * 2
        {
            return Err(GpuError::Unsupported(format!(
                "head_pick: {rows} rows of x {} over {vocab} outputs of [{}, {}], a copy of [{}, \
                 {k}], a room of {} of {bytes}, {} out",
                x.len(),
                head.out_dim,
                head.in_dim,
                c.vocab,
                room.len(),
                out.len()
            )));
        }
        let st = &self.stream;
        let (ip, _g1) = c.image.device_ptr(st);
        let (dp, _g2) = head.data.device_ptr(st);
        let (sp, _g3) = head.scale.device_ptr(st);
        let (xp, _g4) = x.device_ptr(st);
        let (op, _g5) = out.device_ptr_mut(st);
        let (rp, _g6) = room.device_ptr_mut(st);
        for (i, m) in margins.chunks(ROWS).enumerate() {
            let r0 = i * ROWS;
            // SAFETY: ABI contract (slot 1197); the planes are a whole head's and
            // its copy's, x and out hold this launch's rows, m a margin for each
            check(unsafe {
                f(
                    ip as *const _,
                    dp as *const _,
                    sp as *const _,
                    head.scale2,
                    head.bits,
                    (xp + (r0 * k * 4) as u64) as *const _,
                    k as u32,
                    vocab as u32,
                    m.len() as u32,
                    m.as_ptr(),
                    (op + (r0 * HEAD_PICKS * 8) as u64) as *mut _,
                    rp as *mut _,
                    self.stream_ptr(),
                )
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = 512;

    fn head(n: usize) -> Vec<f32> {
        let mut s = 7u64;
        (0..n * K)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((s >> 33) as f32 / (1u64 << 30) as f32) - 1.0;
                let v = v * 0.01 * (1.0 + (i / K % 5) as f32);
                // one column far off zero for every output: the mean's to take
                let v = if i % K == 3 { v + 0.5 } else { v };
                half::bf16::from_f32(v).to_f32()
            })
            .collect()
    }

    fn raw(w: &[f32]) -> Vec<u8> {
        w.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect()
    }

    /// The weight the copy holds for column `i` of output `o`.
    fn held(image: &[u8], o: usize, i: usize) -> f32 {
        let task = &image[o / TASK * task_bytes(K)..][..task_bytes(K)];
        let (o, unit, b) = (o % TASK, i / UNIT, i % UNIT / BLOCK);
        let one = f32::from_le_bytes(task[o * 4..][..4].try_into().expect("four bytes"));
        let at = TASK * 4 + (2 * unit + o / TILE) * TILE_BYTES;
        let codes = &task[at + o % TILE * CODES + b * 4..][..4];
        let s = task[at + TILE * CODES + o % TILE * SCALES + b];
        let p = place(i % BLOCK);
        let c = codes[p / 4] >> (2 * (p % 4)) & 3;
        assert!((1..=42).contains(&s), "a scale of {s}");
        (2.0 * f32::from(c) - 3.0) * f32::from(s) * one
    }

    /// The copy is the head less its mean output, as near as two bits come: a
    /// uniform block's error is about a tenth of its power.
    #[test]
    fn the_copy_holds_the_outputs_less_their_mean() {
        const N: usize = 3 * TASK;
        let w = head(N);
        let image = bf16_to_head_copy(&raw(&w), K).expect("a head");
        assert_eq!(image.len(), N / TASK * task_bytes(K));
        let mean: Vec<f32> = (0..K)
            .map(|i| (0..N).map(|o| w[o * K + i]).sum::<f32>() / N as f32)
            .collect();
        for o in 0..N {
            let (mut err, mut all) = (0.0, 0.0);
            for i in 0..K {
                let v = w[o * K + i] - mean[i];
                err += (held(&image, o, i) - v).powi(2);
                all += v * v;
            }
            assert!(
                err < 0.12 * all,
                "output {o}: {:.3} of its power",
                err / all
            );
        }
    }

    /// Nothing is made of a head with a weight that is no number, nor of one
    /// that is not whole tasks.
    #[test]
    fn a_head_it_cannot_hold_has_no_copy() {
        let mut w = raw(&head(TASK));
        assert!(bf16_to_head_copy(&w[..(TASK - 1) * K * 2], K).is_none());
        assert!(bf16_to_head_copy(&w, K).is_some());
        w[K * 2..][..2].copy_from_slice(&half::bf16::INFINITY.to_le_bytes());
        assert!(bf16_to_head_copy(&w, K).is_none());
    }
}
