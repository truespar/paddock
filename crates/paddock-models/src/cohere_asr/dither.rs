//! The feature extractor's deterministic dither: `waveform[:n] += dither *
//! torch.randn(n, generator=g)` with a CPU `torch.Generator` seeded with the
//! chunk's own sample count `n`, so a chunk's features do not depend on what
//! it was batched with.
//!
//! This is that draw, written from PyTorch's CPU code: the generator is a
//! 32-bit Mersenne Twister (`at::mt19937`, `init_with_uint32` seeding, the
//! standard twist and tempering); a float tensor of 16 or more elements is
//! filled by `normal_fill` - every element first a uniform
//! `(r & 0xFFFFFF) * 2^-24`, then each 16-block through Box-Muller in place
//! (`normal_fill_16`: u1 = 1 - d[j], u2 = d[j + 8], radius `sqrt(-2 log u1)`
//! in f32, theta `2 pi u2` formed in f64 and rounded to f32, d[j] = radius
//! cos theta * 1 + 0, d[j + 8] = radius sin theta * 1 + 0 - the mean's
//! `+ 0` is what turns a -0 into +0), and a length that is not a
//! multiple of 16 redraws 16 fresh uniforms over the last 16 elements and
//! transforms those. The f32 `log` / `cos` / `sin` are the C library's, as
//! in PyTorch's scalar path.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER: u32 = 0x8000_0000;
const LOWER: u32 = 0x7fff_ffff;

/// `at::mt19937`.
pub struct Mt19937 {
    state: [u32; N],
    left: usize,
    next: usize,
}

impl Mt19937 {
    pub fn new(seed: u64) -> Self {
        let mut state = [0u32; N];
        state[0] = seed as u32;
        for j in 1..N {
            let p = state[j - 1];
            state[j] = 1_812_433_253u32
                .wrapping_mul(p ^ (p >> 30))
                .wrapping_add(j as u32);
        }
        Self {
            state,
            left: 1,
            next: 0,
        }
    }

    fn twist(u: u32, v: u32) -> u32 {
        (((u & UPPER) | (v & LOWER)) >> 1) ^ if v & 1 != 0 { MATRIX_A } else { 0 }
    }

    fn next_state(&mut self) {
        let s = &mut self.state;
        for i in 0..N - M {
            s[i] = s[i + M] ^ Self::twist(s[i], s[i + 1]);
        }
        for i in N - M..N - 1 {
            s[i] = s[i + M - N] ^ Self::twist(s[i], s[i + 1]);
        }
        s[N - 1] = s[M - 1] ^ Self::twist(s[N - 1], s[0]);
        self.left = N;
        self.next = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `uniform_real_distribution<float>(0, 1)`: the low 24 bits over 2^24.
    fn uniform(&mut self) -> f32 {
        (self.next_u32() & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0)
    }
}

fn normal_fill_16(d: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1.0f32 - d[j];
        let u2 = d[j + 8];
        let radius = (-2.0f32 * u1.ln()).sqrt();
        let theta = (2.0f64 * std::f64::consts::PI * f64::from(u2)) as f32;
        // `* std + mean` with std 1 and mean 0, as PyTorch spells it: the
        // `+ 0.0` turns a -0 (radius -0 when the uniform drew exactly 0) into +0
        d[j] = radius * theta.cos() * 1.0 + 0.0;
        d[j + 8] = radius * theta.sin() * 1.0 + 0.0;
    }
}

/// `torch.randn(n)` from a CPU generator seeded with `seed`, for `n >= 16`
/// (shorter draws take PyTorch's double-precision serial path, which no
/// chunk here reaches: a chunk is at least one 160-sample hop).
pub fn randn(seed: u64, n: usize) -> Option<Vec<f32>> {
    if n < 16 {
        return None;
    }
    let mut g = Mt19937::new(seed);
    let mut d: Vec<f32> = (0..n).map(|_| g.uniform()).collect();
    let mut i = 0usize;
    while i + 16 <= n {
        normal_fill_16(&mut d[i..i + 16]);
        i += 16;
    }
    if !n.is_multiple_of(16) {
        let tail = n - 16;
        for x in &mut d[tail..] {
            *x = g.uniform();
        }
        normal_fill_16(&mut d[tail..]);
    }
    Some(d)
}

/// A chunk's samples with the extractor's dither added in place:
/// `x += dither * noise` in f32, the noise seeded with the chunk's length.
/// Returns false (samples untouched) for a chunk under 16 samples or a zero
/// dither.
pub fn apply(chunk: &mut [f32], dither: f32) -> bool {
    if dither <= 0.0 {
        return false;
    }
    let Some(noise) = randn(chunk.len() as u64, chunk.len()) else {
        return false;
    };
    for (x, n) in chunk.iter_mut().zip(noise) {
        *x += dither * n;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mersenne_twister_reference_values() {
        // std::mt19937 with the default seed: the 10000th output is 4123659995
        let mut g = Mt19937::new(5489);
        let mut v = 0;
        for _ in 0..10_000 {
            v = g.next_u32();
        }
        assert_eq!(v, 4_123_659_995);
    }

    #[test]
    fn short_draws_are_refused() {
        assert!(randn(7, 15).is_none());
        assert_eq!(randn(7, 16).unwrap().len(), 16);
    }

    /// The oracle's own noise: COHERE_ASR_ORACLE=<dir with <fixture>/chunk0.safetensors>.
    #[test]
    fn matches_the_reference_noise() {
        let Ok(root) = std::env::var("COHERE_ASR_ORACLE") else {
            return;
        };
        let mut checked = 0;
        for e in std::fs::read_dir(&root).unwrap() {
            let d = e.unwrap().path();
            for c in 0..4 {
                let p = d.join(format!("chunk{c}.safetensors"));
                if !p.is_file() {
                    break;
                }
                let f = crate::safetensors::SafetensorsFile::open(&p).unwrap();
                let (t, b) = f.bytes("noise").unwrap();
                assert_eq!(t.dtype, crate::safetensors::StDtype::F32);
                let want: Vec<f32> = b
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let got = randn(want.len() as u64, want.len()).unwrap();
                let bad = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(bad, 0, "{}: {bad} of {} differ", p.display(), want.len());
                checked += 1;
            }
        }
        assert!(checked > 0);
    }
}
