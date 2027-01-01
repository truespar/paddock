//! NumPy's default random stream, where a checkpoint format is defined by it.
//!
//! Hy4.1-flash's Engram layers hash n-grams with multipliers that its
//! checkpoint does not hold: they are what `numpy.random.default_rng(seed)
//! .integers(0, bound)` returns. So three published algorithms are part of
//! that format and have to match to the bit: the seed mixing (O'Neill's
//! `seed_seq` design as NumPy specifies it), PCG64 with the XSL-RR output, and
//! Lemire's unbiased bounded draw. NumPy keeps this stream stable by policy.

/// `numpy.random.default_rng(seed)` for a non-negative integer seed.
pub struct NumpyRng {
    state: u128,
    inc: u128,
    /// the high half of a draw whose low half answered a 32-bit request
    half: Option<u32>,
}

const PCG_MULT: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// The seed's entropy pool: four words, each stirred into every other.
fn seed_pool(seed: u64) -> [u32; 4] {
    let mut mult = 0x43b0_d7e5_u32;
    let mut hash = |v: u32| {
        let v = v ^ mult;
        mult = mult.wrapping_mul(0x931e_8875);
        let v = v.wrapping_mul(mult);
        v ^ (v >> 16)
    };
    // two words of a 64-bit seed; absent words count as zeros
    let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0].map(&mut hash);
    for from in 0..4 {
        for to in 0..4 {
            if from != to {
                let v = pool[to]
                    .wrapping_mul(0xca01_f9dd)
                    .wrapping_sub(hash(pool[from]).wrapping_mul(0x4973_f715));
                pool[to] = v ^ (v >> 16);
            }
        }
    }
    pool
}

/// Eight words drawn from the pool, as four 64-bit ones.
fn seed_words(seed: u64) -> [u64; 4] {
    let pool = seed_pool(seed);
    let mut mult = 0x8b51_f9dd_u32;
    let mut word = |i: usize| {
        let v = pool[i % 4] ^ mult;
        mult = mult.wrapping_mul(0x58f3_8ded);
        let v = v.wrapping_mul(mult);
        u64::from(v ^ (v >> 16))
    };
    std::array::from_fn(|i| word(2 * i) | word(2 * i + 1) << 32)
}

impl NumpyRng {
    pub fn new(seed: u64) -> Self {
        let w = seed_words(seed);
        let wide = |hi: u64, lo: u64| u128::from(hi) << 64 | u128::from(lo);
        let mut rng = Self {
            state: 0,
            inc: wide(w[2], w[3]) << 1 | 1,
            half: None,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(wide(w[0], w[1]));
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }

    /// 32 bits at a time come out of one 64-bit draw, low half first.
    fn next_u32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.next_u64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }

    /// One draw of `integers(0, bound)`. A range that fits 32 bits draws 32
    /// at a time, as NumPy does.
    pub fn below(&mut self, bound: u64) -> u64 {
        assert!(bound > 0, "an empty range");
        match bound {
            1 => 0,
            0x1_0000_0000 => u64::from(self.next_u32()),
            b if b < 0x1_0000_0000 => {
                let reject = (0x1_0000_0000 - b) % b;
                loop {
                    let m = u64::from(self.next_u32()) * b;
                    if m & 0xffff_ffff >= reject {
                        return m >> 32;
                    }
                }
            }
            b => {
                let reject = b.wrapping_neg() % b;
                loop {
                    let m = u128::from(self.next_u64()) * u128::from(b);
                    if m as u64 >= reject {
                        return (m >> 64) as u64;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every number here was printed by NumPy 2.3.5.
    #[test]
    fn draws_what_numpy_draws() {
        assert_eq!(
            seed_words(20014),
            [
                11254349868803606857,
                17347804443547133926,
                15022704984681931549,
                1557507252363765803
            ]
        );
        let mut r = NumpyRng::new(20014);
        assert_eq!(r.state, 161013670677365994940018253229774477000);
        assert_eq!(r.inc, 213957621373598258920299964780147986519);
        assert_eq!(
            [r.next_u64(), r.next_u64(), r.next_u64()],
            [
                15162556381065574746,
                7352191438554230333,
                4488349457964797913
            ]
        );
        let four = |seed, bound| {
            let mut r = NumpyRng::new(seed);
            [(); 4].map(|_| r.below(bound))
        };
        assert_eq!(four(0, 10), [8, 6, 5, 2]);
        assert_eq!(
            four(1, 1 << 40),
            [562753827705, 1045045885889, 158505170440, 1043051097810]
        );
        assert_eq!(
            four(20014, (1 << 62) + 12345),
            [
                3790639095266403833,
                1838047859638562503,
                1122087364491202481,
                2673081938632220890
            ]
        );
        assert_eq!(
            four(123456789012345, 49791470723681),
            [
                26389826424813,
                2212837228749,
                37710117621838,
                23506673767118
            ]
        );
    }
}
