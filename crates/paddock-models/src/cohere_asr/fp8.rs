//! The encoder's FP8 class as Cohere's recipe quantizes it (fast-gpu-asr's
//! `FP8Linear`, reading the checkpoint's `fp8_scales.safetensors`): each
//! weight row's scale is its `amax / 448` (amax clamped up to 1e-12), the row
//! divided by it and cast to e4m3 as torch's `.to(torch.float8_e4m3fn)` casts;
//! each linear's input scale is the shipped amax / 448.

/// e4m3's largest finite value.
pub const E4M3_MAX: f32 = 448.0;

/// `float -> float8_e4m3fn` bit for bit as PyTorch converts (c10's
/// `fp8e4m3fn_from_fp32_value`): round to nearest even, NaN at and past 480
/// (the format has no infinity; 0x7F is NaN), the sign kept on zero.
pub fn f32_to_e4m3fn(f: f32) -> u8 {
    const FP8_MAX: u32 = 1087 << 20; // 480.0
    const DENORM_MASK: u32 = 141 << 23;
    let mut bits = f.to_bits();
    let sign = bits & 0x8000_0000;
    bits ^= sign;
    let r: u8 = if bits >= FP8_MAX {
        0x7F
    } else if bits < (121 << 23) {
        // below the smallest normal: let the f32 add round the denormal
        let b = (f32::from_bits(bits) + f32::from_bits(DENORM_MASK)).to_bits();
        b.wrapping_sub(DENORM_MASK) as u8
    } else {
        let mant_odd = (bits >> 20) & 1;
        let b = bits
            .wrapping_add(((7u32.wrapping_sub(127)) << 23).wrapping_add(0x7FFFF))
            .wrapping_add(mant_odd);
        (b >> 20) as u8
    };
    r | (sign >> 24) as u8
}

/// Rows `[out][in]` of f32 weights as e4m3 rows with one scale per row
/// (`amax / 448`), the reference's per-output-channel quantization.
pub fn quantize_rows(w: &[f32], out: usize, inp: usize) -> (Vec<u8>, Vec<f32>) {
    debug_assert_eq!(w.len(), out * inp);
    let mut q = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(out);
    for row in w.chunks_exact(inp) {
        let amax = row.iter().fold(0f32, |m, &x| m.max(x.abs()));
        let s = amax.max(1e-12) / E4M3_MAX;
        scales.push(s);
        q.extend(row.iter().map(|&x| f32_to_e4m3fn(x / s)));
    }
    (q, scales)
}

/// A linear input's scale from its calibrated amax.
pub fn input_scale(amax: f32) -> f32 {
    amax.max(1e-12) / E4M3_MAX
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modelopt::e4m3_to_f32;

    #[test]
    fn round_trips_every_finite_code() {
        for b in 0u8..=255 {
            if b & 0x7F == 0x7F {
                continue; // NaN
            }
            let v = e4m3_to_f32(b);
            assert_eq!(f32_to_e4m3fn(v), b, "code {b:#04x} = {v}");
        }
    }

    #[test]
    fn rounds_to_nearest_even() {
        // 1.0625 sits halfway between 1.0 (0x38) and 1.125 (0x39): even = 0x38
        assert_eq!(f32_to_e4m3fn(1.0625), 0x38);
        assert_eq!(f32_to_e4m3fn(1.1875), 0x3A);
        assert_eq!(f32_to_e4m3fn(448.0), 0x7E);
        assert_eq!(f32_to_e4m3fn(-0.0), 0x80);
        assert_eq!(f32_to_e4m3fn(500.0), 0x7F);
    }

    #[test]
    fn row_scales_map_amax_to_448() {
        let (q, s) = quantize_rows(&[0.5, -1.0, 0.25, 0.0], 2, 2);
        assert_eq!(s, vec![1.0 / 448.0, 0.25 / 448.0]);
        assert_eq!(q[1], f32_to_e4m3fn(-448.0));
        assert_eq!(q[2], f32_to_e4m3fn(448.0));
    }
}
