//! B8: a dense plane's weights in eight bits, an integer over a power of two a
//! block of 32 along K. Every weight is exact in bf16, and in
//! f16 where the plane's largest weight is under 2^15, so a plane may hold its
//! numbers in those beside the codes and any kernel of either reads the same
//! plane.

use cudarc::driver::CudaSlice;

use super::error::drv;
use super::{GpuError, GpuExecutor, Nvf4Layout, Nvf4Plane};

/// Weights an exponent.
pub const B8_BLOCK: usize = 32;
/// The largest exponent byte: 1664 steps of it are inside f16's range, for a
/// kernel that takes them off a code there.
const TOP: i32 = 20;

/// A plane in B8 (`bf16_to_b8`): row-major.
pub struct B8Plane {
    /// `[out, in]`, each 128 over its integer
    pub data: CudaSlice<u8>,
    /// `[out, in / 32]` the blocks' exponents
    pub scale: CudaSlice<u8>,
    pub scale2: f32,
    pub out_dim: usize,
    pub in_dim: usize,
}

/// A dense plane's words as the launches that bring them in a stream read
/// them: one shape for the two formats they know.
#[derive(Clone, Copy)]
pub struct PlaneWords<'a> {
    pub(super) data: &'a CudaSlice<u8>,
    pub(super) scale: &'a CudaSlice<u8>,
    pub(super) scale2: f32,
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
    pub(super) bits: u32,
}

impl B8Plane {
    pub fn words(&self) -> PlaneWords<'_> {
        PlaneWords {
            data: &self.data,
            scale: &self.scale,
            scale2: self.scale2,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            bits: 8,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() + self.scale.len()
    }
}

impl Nvf4Plane {
    /// `None` where the plane's rows do not lie one behind another.
    pub fn words(&self) -> Option<PlaneWords<'_>> {
        (self.layout == Nvf4Layout::Row && !self.gu_pairs).then_some(PlaneWords {
            data: &self.data,
            scale: &self.scale,
            scale2: self.scale2,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            bits: 4,
        })
    }
}

fn weight(c: &[u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)
}

fn pow2(e: i32) -> f32 {
    2f32.powi(e)
}

/// The least step, as a power of two, that holds `m` in seven bits.
fn step_of(m: f32) -> i32 {
    if m == 0.0 {
        return i32::MIN / 2;
    }
    // m = f * 2^e with f in [1, 2): 64 f steps of 2^(e - 6), which round to 128
    // at the very top of the binade
    let e = (m.to_bits() >> 23) as i32 - 127 - 6;
    if (m * pow2(-e)).round_ties_even() > 127.0 {
        e + 1
    } else {
        e
    }
}

/// A bf16 `[n, k]` plane (little-endian pairs, `k` a multiple of 32) as B8's
/// codes, exponents and plane scale. A block's step is the least that holds
/// its largest weight or half of it, with that weight clipped, whichever
/// leaves the smaller squared error over the block - and no finer than f16 can
/// hold a single step of. Host-side load-time work, shared by the host's cores
/// as `bf16_to_nvf4`. `Err` is the index of the first weight that is not
/// finite.
pub fn bf16_to_b8(raw: &[u8], k: usize) -> Result<(Vec<u8>, Vec<u8>, f32), usize> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const PAIRS: usize = B8_BLOCK * 2;
    // a part block would be left out of the planes, not refused
    assert!(
        k.is_multiple_of(B8_BLOCK) && raw.len().is_multiple_of(PAIRS),
        "whole 32-weight blocks"
    );
    let blocks = raw.len() / PAIRS;
    let amax = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| weight(c).abs())
        .filter(|x| x.is_finite())
        .fold(0f32, f32::max);
    // the plane's scale puts its largest step at the top exponent
    let top = step_of(amax).max(-24);
    let low = (top - TOP + 1).max(-24);
    let mut codes = vec![0u8; blocks * B8_BLOCK];
    let mut exps = vec![0u8; blocks];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let per = blocks.div_ceil(threads).max(1);
    let bad = AtomicUsize::new(usize::MAX);
    std::thread::scope(|s| {
        for (t, ((src, dst), ex)) in raw
            .chunks(per * PAIRS)
            .zip(codes.chunks_mut(per * B8_BLOCK))
            .zip(exps.chunks_mut(per))
            .enumerate()
        {
            let bad = &bad;
            s.spawn(move || {
                let (src, dst) = (
                    src.as_chunks::<PAIRS>().0,
                    dst.as_chunks_mut::<B8_BLOCK>().0,
                );
                for (b, ((blk, o), e)) in src.iter().zip(dst).zip(ex).enumerate() {
                    let mut v = [0f32; B8_BLOCK];
                    let mut m = 0f32;
                    for (j, (x, c)) in v.iter_mut().zip(blk.as_chunks::<2>().0).enumerate() {
                        *x = weight(c);
                        if !x.is_finite() {
                            bad.fetch_min((t * per + b) * B8_BLOCK + j, Ordering::Relaxed);
                        }
                        m = m.max(x.abs());
                    }
                    let quant = |step: i32| {
                        let (s, inv) = (pow2(step), pow2(-step));
                        let q = v.map(|x| (x * inv).round_ties_even().clamp(-127.0, 127.0));
                        let err: f32 = v.iter().zip(&q).map(|(x, q)| (x - q * s).powi(2)).sum();
                        (q, err)
                    };
                    let whole = step_of(m).max(low);
                    let (mut best, err) = quant(whole);
                    let mut step = whole;
                    if whole > low {
                        let (q, e) = quant(whole - 1);
                        if e < err {
                            (best, step) = (q, whole - 1);
                        }
                    }
                    for (c, q) in o.iter_mut().zip(best) {
                        *c = (q as i32 + 128) as u8;
                    }
                    *e = (step - top + TOP) as u8;
                }
            });
        }
    });
    match bad.into_inner() {
        usize::MAX => Ok((codes, exps, pow2(top - TOP + 15))),
        at => Err(at),
    }
}

/// B8's weights back as bf16 pairs, exactly.
pub fn b8_to_bf16(codes: &[u8], exps: &[u8], scale2: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(codes.len() * 2);
    for (blk, &e) in codes.as_chunks::<B8_BLOCK>().0.iter().zip(exps) {
        let s = pow2(e as i32 - 15) * scale2;
        for &c in blk {
            let x = (c as i32 - 128) as f32 * s;
            out.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    out
}

impl GpuExecutor {
    /// [`bf16_to_b8`]'s planes of a `[out_dim, in_dim]` one, on the device.
    pub fn b8_upload(
        &self,
        codes: &[u8],
        exps: &[u8],
        scale2: f32,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<B8Plane, GpuError> {
        if !in_dim.is_multiple_of(B8_BLOCK)
            || codes.len() != out_dim * in_dim
            || exps.len() != out_dim * (in_dim / B8_BLOCK)
        {
            return Err(GpuError::Unsupported(format!(
                "b8_upload: {} codes and {} exponents for [{out_dim}, {in_dim}]",
                codes.len(),
                exps.len()
            )));
        }
        Ok(B8Plane {
            data: self.stream.clone_htod(codes).map_err(drv)?,
            scale: self.stream.clone_htod(exps).map_err(drv)?,
            scale2,
            out_dim,
            in_dim,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bell-shaped plane in bf16 with outliers, a block of zeros and one of
    /// tiny weights.
    fn plane(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
        let mut unit = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut raw = Vec::with_capacity(n * 2);
        for i in 0..n {
            let mut x = 0.02 * (unit() + unit() + unit() + unit() - 2.0);
            if i % 1013 == 7 {
                x *= 9.0;
            }
            if i / 32 == 2 {
                x = 0.0;
            }
            if i / 32 == 5 {
                x *= 1e-9;
            }
            raw.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
        }
        raw
    }

    fn values(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<2>().0.iter().map(weight).collect()
    }

    #[test]
    fn a_weight_is_within_half_a_step_and_exact_in_both_halves() {
        let raw = plane(64 * 512, 3);
        let (codes, exps, scale2) = bf16_to_b8(&raw, 512).expect("finite");
        assert_eq!((codes.len(), exps.len()), (64 * 512, 64 * 16));
        assert!(scale2 > 0.0 && scale2.to_bits() & 0x007f_ffff == 0);
        assert!(exps.iter().all(|e| (1..=20).contains(e)));
        assert!(codes.iter().all(|&c| c != 0), "-127 is the least integer");
        let (want, got) = (values(&raw), values(&b8_to_bf16(&codes, &exps, scale2)));
        let (mut err, mut all) = (0f64, 0f64);
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            let step = pow2(exps[i / 32] as i32 - 15) * scale2;
            // bf16 took the number whole: its seven bits are the code's
            assert_eq!(*g, (codes[i] as i32 - 128) as f32 * step, "weight {i}");
            assert_eq!(half::f16::from_f32(*g).to_f32(), *g, "weight {i} in f16");
            let clipped = codes[i] == 255 || codes[i] == 1;
            assert!(clipped || (w - g).abs() <= step / 2.0, "weight {i}");
            err += (*w as f64 - *g as f64).powi(2);
            all += (*w as f64).powi(2);
        }
        let rel = (err / all).sqrt();
        assert!(rel < 0.015, "{rel} of the plane's rms");
        assert!(got[64..96].iter().all(|&x| x.to_bits() == 0));
    }

    #[test]
    fn a_plane_of_the_format_is_its_own_image() {
        let raw = plane(32 * 256, 11);
        let (c, e, s) = bf16_to_b8(&raw, 256).expect("finite");
        let image = b8_to_bf16(&c, &e, s);
        let (c, e, s) = bf16_to_b8(&image, 256).expect("finite");
        assert_eq!(values(&b8_to_bf16(&c, &e, s)), values(&image));
    }

    #[test]
    fn the_top_of_a_binade_rounds_into_the_next() {
        // 255/256 of a power of two is 127.5 steps of the one below
        let mut v = [0.0f32; 32];
        v[3] = 0.498_046_88;
        v[9] = -0.25;
        let raw: Vec<u8> = v
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let (c, e, s) = bf16_to_b8(&raw, 32).expect("finite");
        let got = values(&b8_to_bf16(&c, &e, s));
        assert!((got[3] - v[3]).abs() <= 1.0 / 256.0 && got[9] == -0.25);
    }

    #[test]
    fn a_weight_that_is_not_finite_is_named() {
        let mut raw = plane(128, 5);
        raw[77 * 2..77 * 2 + 2].copy_from_slice(&0x7f80u16.to_le_bytes());
        raw[90 * 2..90 * 2 + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        // the first of them, not its block's first weight
        assert_eq!(bf16_to_b8(&raw, 64).unwrap_err(), 77);
    }
}
