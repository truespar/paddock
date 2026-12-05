//! The expert-major twins of the token-batched Q8_0 routed pair (pack slots
//! 1050-1051) against that pair, bit for bit: the gate|up's fused output per
//! (token, slot), and the down + slot fold's rows. The token-batched pair is
//! the decode tick's kernel class and a speculative verify must land on its
//! bits, so the twins may only change which expert rows are read how often -
//! never a value.
//!
//! Routing is drawn skewed (a handful of hot experts plus a uniform tail), so
//! blocks hold one to eight pairs and the per-block pair loop, the padding
//! tail and the multi-block experts all run. Shapes: Qwen4's (2048 hidden,
//! ff 512, 256 experts, top-8) at 1..64 tokens, and a 1024 / 1024 one (two
//! chunk groups each way).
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

/// `n_expert` experts of [in_dim -> out] rows in the repacked stream
/// (row (e * out + o) * in_dim), random int8 rows and f16 block scales.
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

/// Top-k routing per token, distinct experts per token, a few hot experts.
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
fn expert_major_pair_matches_token_batched() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q8_moe_xm() {
        common::missing("pack has no expert-major Q8_0 MoE twins (slots 1050-1051)");
        return;
    }
    for (h, ff, ne, k) in [(2048usize, 512usize, 256usize, 8usize), (1024, 1024, 12, 3)] {
        let gate = experts(&e, h, ff, ne, 11);
        let up = experts(&e, h, ff, ne, 21);
        let down = experts(&e, ff, h, ne, 31);
        for n in [1usize, 2, 4, 7, 16, 33, 64] {
            let idx = routing(n, k, ne, 100 + n as u64);
            let d_idx = e.to_device_u32(&idx).unwrap();
            let topw: Vec<f32> = det(n * k, 7).iter().map(|v| v + 0.6).collect();
            let d_topw = e.to_device(&topw).unwrap();
            let x = det(n * h, 5 + n as u64);
            let d_x = e.to_device(&x).unwrap();
            let mut xq = e.alloc_i8(n * h).unwrap();
            let mut xs = e.alloc(n * h / 32).unwrap();
            e.quantize_q8(&d_x, &mut xq, &mut xs, n * h).unwrap();

            // token-batched reference
            let mut act_a = e.alloc(n * k * ff).unwrap();
            e.q8_0_moe_gate_up(&gate, &up, &d_idx, &xq, &xs, &mut act_a, k, n)
                .unwrap();
            let mut fq = e.alloc_i8(n * k * ff).unwrap();
            let mut fs = e.alloc(n * k * ff / 32).unwrap();
            e.quantize_q8(&act_a, &mut fq, &mut fs, n * k * ff).unwrap();
            let mut out_a = e.alloc(n * h).unwrap();
            e.q8_0_moe_down(&down, &d_idx, &d_topw, &fq, &fs, &mut out_a, k, n)
                .unwrap();

            // expert-major
            let bm = 8usize;
            // the engine's tight bound: at most one block a pair
            let nb = (n * k + ne * (bm - 1)).div_ceil(bm).min(n * k);
            let mut srow = e.alloc_u32(nb * bm).unwrap();
            let mut sslot = e.alloc_u32(nb * bm).unwrap();
            let mut bexp = e.alloc_u32(nb).unwrap();
            e.moe_align_bm(&d_idx, &mut srow, &mut sslot, &mut bexp, n, k, ne, bm, nb)
                .unwrap();
            let mut act_b = e.to_device(&vec![f32::NAN; n * k * ff]).unwrap();
            e.q8_0_moe_gate_up_xm(
                &gate, &up, &srow, &sslot, &bexp, &xq, &xs, &mut act_b, k, bm, nb, false,
            )
            .unwrap();
            let (a, b) = (e.to_host(&act_a).unwrap(), e.to_host(&act_b).unwrap());
            assert_eq!(
                bits(&a),
                bits(&b),
                "[{h} x {ff}, {ne} experts top-{k}] x {n}: gate|up parted from the token-batched pair"
            );
            let mut part = e.to_device(&vec![f32::NAN; n * k * h]).unwrap();
            e.q8_0_moe_down_xm(
                &down, &srow, &sslot, &bexp, &d_topw, &fq, &fs, &mut part, k, bm, nb,
            )
            .unwrap();
            let mut out_b = e.to_device(&vec![0.0f32; n * h]).unwrap();
            e.moe_slot_combine(&part, &mut out_b, h, k, n).unwrap();
            let (a, b) = (e.to_host(&out_a).unwrap(), e.to_host(&out_b).unwrap());
            assert!(
                b.iter().all(|v| v.is_finite()),
                "a partial was never written"
            );
            assert_eq!(
                bits(&a),
                bits(&b),
                "[{h} x {ff}, {ne} experts top-{k}] x {n}: down + fold parted from the token-batched pair"
            );
            eprintln!("xm [{h} x {ff}, {ne}e top-{k}] x {n}: bit-identical");
        }
    }
}
