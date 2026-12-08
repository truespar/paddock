//! The mmq-tile prefill pair of the sorted Q8_0 routed experts (pack slots
//! 1053-1054) against the sorted int8-MMA pair the walk ran before it, bit for
//! bit: the routed partials of every (token, slot), each side quantizing the
//! same activations its own way (`quantize_q8` rows for the MMA pair,
//! `quantize_q8_mmq` records for the mmq tile - the same values) and sorting
//! the routing into its own block size (64 / 128 rows). Prefill numerics must
//! not move with the tile the walk elects.
//!
//! Routing is skewed (a few hot experts over a uniform tail), so experts take
//! one to many 128-row blocks and the PAD rows of partial blocks run. Shapes:
//! Qwen4's expert block (2048 hidden, ff 512, 256 experts, top-8) at 300 and
//! 2100 tokens, and a 1024 / 256 one with 12 experts, top-3 (two K chunks of
//! the down).
//!
//! Also the f16-partials tail (slots 1073-1074) against the f32 one.
//!
//! Gated on: CUDA device + built pack carrying the slots.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;
use paddock_engine::gpu::{GpuExecutor, RepackedQ8};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32) - 0.5)
        .collect()
}

fn experts(e: &GpuExecutor, in_dim: usize, out: usize, n_expert: usize, seed: u64) -> RepackedQ8 {
    let rows = n_expert * out;
    let q: Vec<u8> = det(rows * in_dim, seed)
        .iter()
        .map(|v| (v * 254.0) as i8 as u8)
        .collect();
    let sc: Vec<u8> = det(rows * in_dim / 32, seed + 1)
        .iter()
        .flat_map(|v| f16::from_f32(v * 0.02 + 0.011).to_le_bytes())
        .collect();
    RepackedQ8 {
        data: e.to_device_u8(&q).unwrap(),
        scale: e.to_device_u8(&sc).unwrap(),
        dims: vec![in_dim, out, n_expert],
    }
}

fn routing(n: usize, k: usize, n_expert: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    let mut idx = Vec::with_capacity(n * k);
    for _ in 0..n {
        let mut picked: Vec<u32> = Vec::with_capacity(k);
        while picked.len() < k {
            let r = lcg(&mut s);
            let ex = if r.is_multiple_of(3) {
                (lcg(&mut s) % 6) as u32 // hot
            } else {
                (lcg(&mut s) % n_expert as u64) as u32
            };
            if !picked.contains(&ex) {
                picked.push(ex);
            }
        }
        idx.extend(picked);
    }
    idx
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn mmq_tile_pair_matches_the_mma_pair() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q8_moe_pm() {
        common::missing("pack has no mmq-tile Q8_0 MoE pair (slots 1053-1054)");
        return;
    }
    for (h, ff, ne, k, ns) in [
        (2048usize, 512usize, 256usize, 8usize, &[300usize, 2100][..]),
        (1024, 256, 12, 3, &[200][..]),
    ] {
        let gate = experts(&e, h, ff, ne, 11);
        let up = experts(&e, h, ff, ne, 21);
        let down = experts(&e, ff, h, ne, 31);
        for &n in ns {
            let idx = routing(n, k, ne, 100 + n as u64);
            let d_idx = e.to_device_u32(&idx).unwrap();
            let topw: Vec<f32> = det(n * k, 7).iter().map(|v| v + 0.6).collect();
            let d_topw = e.to_device(&topw).unwrap();
            let d_x = e.to_device(&det(n * h, 5 + n as u64)).unwrap();

            // the sorted int8-MMA pair over 64-row blocks
            let mut xq = e.alloc_i8(n * h).unwrap();
            let mut xs = e.alloc(n * h / 32).unwrap();
            e.quantize_q8(&d_x, &mut xq, &mut xs, n * h).unwrap();
            let bm = 64usize;
            let nb = (n * k + ne * (bm - 1)).div_ceil(bm);
            let mut srow = e.alloc_u32(nb * bm).unwrap();
            let mut sslot = e.alloc_u32(nb * bm).unwrap();
            let mut bexp = e.alloc_u32(nb).unwrap();
            e.moe_align_bm(&d_idx, &mut srow, &mut sslot, &mut bexp, n, k, ne, bm, nb)
                .unwrap();
            let mut fq = e.alloc_i8(nb * bm * ff).unwrap();
            let mut fs = e.alloc(nb * bm * ff / 32).unwrap();
            e.q8_0_moe_gate_up_mma(&gate, &up, &srow, &bexp, &xq, &xs, &mut fq, &mut fs, nb, bm)
                .unwrap();
            let mut part_a = e.to_device(&vec![f32::NAN; n * k * h]).unwrap();
            e.q8_0_moe_down_mma(
                &down,
                &srow,
                &sslot,
                &bexp,
                &d_topw,
                &fq,
                &fs,
                &mut part_a,
                k,
                nb,
                bm,
            )
            .unwrap();

            // the mmq-tile pair over 128-row blocks
            let tok_pad = n.next_multiple_of(128);
            let mut yq = e.alloc_u8(h / 128 * tok_pad * 144).unwrap();
            e.quantize_q8_mmq(&d_x, &mut yq, h, n).unwrap();
            let bm = 128usize;
            let nb = (n * k + ne * (bm - 1)).div_ceil(bm);
            let mut srow = e.alloc_u32(nb * bm).unwrap();
            let mut sslot = e.alloc_u32(nb * bm).unwrap();
            let mut bexp = e.alloc_u32(nb).unwrap();
            e.moe_align_bm(&d_idx, &mut srow, &mut sslot, &mut bexp, n, k, ne, bm, nb)
                .unwrap();
            let mut yo = e.alloc_u8(ff / 128 * nb * bm * 144).unwrap();
            e.q8_0_moe_gate_up_pm(&gate, &up, &srow, &bexp, &yq, &mut yo, tok_pad, nb, false)
                .unwrap();
            let mut part_b = e.to_device(&vec![f32::NAN; n * k * h]).unwrap();
            e.q8_0_moe_down_pm(
                &down,
                &srow,
                &sslot,
                &bexp,
                &d_topw,
                &yo,
                &mut part_b,
                k,
                nb,
            )
            .unwrap();

            let (a, b) = (e.to_host(&part_a).unwrap(), e.to_host(&part_b).unwrap());
            assert!(
                b.iter().all(|v| v.is_finite()),
                "a partial was never written"
            );
            assert_eq!(
                bits(&a),
                bits(&b),
                "[{h} x {ff}, {ne} experts top-{k}] x {n}: the mmq tile parted from the MMA pair"
            );
            eprintln!("pm [{h} x {ff}, {ne}e top-{k}] x {n}: bit-identical");
        }
    }
}

/// The f16-partials tail (slots 1073-1074): the down's f16 partials are its
/// f32 partials rounded at the store (saturating at +-65504), and the fused
/// fold is the slot combine over the widened partials followed by the shared
/// expert's gated add, bit for bit.
#[test]
fn f16_tail_is_the_f32_tail_rounded() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q8_moe_pm() || !e.has_q8_moe_tail_h16() || !e.has_moe_slot_combine_init() {
        common::missing("pack has no f16 Q8_0 MoE tail (slots 1073-1074)");
        return;
    }
    let (h, ff, ne, k) = (2048usize, 512usize, 256usize, 8usize);
    let gate = experts(&e, h, ff, ne, 11);
    let up = experts(&e, h, ff, ne, 21);
    let down = experts(&e, ff, h, ne, 31);
    for n in [300usize, 2100] {
        let idx = routing(n, k, ne, 100 + n as u64);
        let d_idx = e.to_device_u32(&idx).unwrap();
        let topw: Vec<f32> = det(n * k, 7).iter().map(|v| v + 0.6).collect();
        let d_topw = e.to_device(&topw).unwrap();
        let d_x = e.to_device(&det(n * h, 5 + n as u64)).unwrap();
        let tok_pad = n.next_multiple_of(128);
        let mut yq = e.alloc_u8(h / 128 * tok_pad * 144).unwrap();
        e.quantize_q8_mmq(&d_x, &mut yq, h, n).unwrap();
        let bm = 128usize;
        let nb = (n * k + ne * (bm - 1)).div_ceil(bm);
        let mut srow = e.alloc_u32(nb * bm).unwrap();
        let mut sslot = e.alloc_u32(nb * bm).unwrap();
        let mut bexp = e.alloc_u32(nb).unwrap();
        e.moe_align_bm(&d_idx, &mut srow, &mut sslot, &mut bexp, n, k, ne, bm, nb)
            .unwrap();
        let mut yo = e.alloc_u8(ff / 128 * nb * bm * 144).unwrap();
        e.q8_0_moe_gate_up_pm(&gate, &up, &srow, &bexp, &yq, &mut yo, tok_pad, nb, false)
            .unwrap();
        let mut p32 = e.to_device(&vec![f32::NAN; n * k * h]).unwrap();
        e.q8_0_moe_down_pm(&down, &srow, &sslot, &bexp, &d_topw, &yo, &mut p32, k, nb)
            .unwrap();
        let mut p16 = e.to_device(&vec![f32::NAN; n * k * h]).unwrap();
        e.q8_0_moe_down_pm_h16(&down, &srow, &sslot, &bexp, &d_topw, &yo, &mut p16, k, nb)
            .unwrap();
        // the f16 values sit packed in the first half of the plane's bytes
        let raw: Vec<f16> = e
            .to_host(&p16)
            .unwrap()
            .iter()
            .flat_map(|v| {
                let b = v.to_bits();
                [f16::from_bits(b as u16), f16::from_bits((b >> 16) as u16)]
            })
            .take(n * k * h)
            .collect();
        let want: Vec<f16> = e
            .to_host(&p32)
            .unwrap()
            .iter()
            .map(|&v| f16::from_f32(v.clamp(-65504.0, 65504.0)))
            .collect();
        let bad = raw
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            bad, 0,
            "{n} tokens: {bad} f16 partials are not the f32 ones rounded"
        );

        // the fold: init over the widened partials, then the gated add
        let x = det(n * h, 41);
        let s: Vec<f32> = det(n, 43).iter().map(|v| v * 6.0).collect();
        let (d_xs, d_s) = (e.to_device(&x).unwrap(), e.to_device(&s).unwrap());
        let wide: Vec<f32> = raw.iter().map(|v| v.to_f32()).collect();
        let d_wide = e.to_device(&wide).unwrap();
        let mut refo = e.to_device(&vec![f32::NAN; n * h]).unwrap();
        e.moe_slot_combine_init(&d_wide, &mut refo, h, k, n)
            .unwrap();
        e.q4x_add_gated_row(&mut refo, &d_xs, &d_s, n, h).unwrap();
        let mut got = e.to_device(&vec![f32::NAN; n * h]).unwrap();
        e.moe_slot_combine_gated_h16(&p16, &d_xs, &d_s, 1, &mut got, h, k, n)
            .unwrap();
        assert_eq!(
            bits(&e.to_host(&refo).unwrap()),
            bits(&e.to_host(&got).unwrap()),
            "{n} tokens: the fused tail parted from combine + gated add"
        );
        eprintln!("f16 tail x {n}: partials rounded, fold bit-identical");
    }
}
