//! Slot 1082 against the pipe and the split it retires, bit for bit: a joint
//! per-head [q | gate] Q8_0 projection at Qwen4-35B-A3B's attention geometry
//! (16 heads of 256, hidden 2048) over walk widths that do and do not fill a
//! 128-row tile - the a rows land where `split_qg` puts q, the b rows where it
//! puts the gate.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;

const HEADS: usize = 16;
const HD: usize = 256;
const HIDDEN: usize = 2048;

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn same(what: &str, a: &[f32], b: &[f32]) {
    let bad = a
        .iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits());
    if let Some(i) = bad {
        panic!("{what}: element {i} parted ({} vs {})", a[i], b[i]);
    }
}

#[test]
fn split_landing_pipe_is_the_pipe_then_the_split() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q8_0_gemm_mmq_pipe_2seg() || !e.has_q8_0_gemm_mmq_pipe() {
        common::missing("pack has no split-landing pipe (slot 1082; rebuild packs/cuda)");
        return;
    }
    let out = 2 * HEADS * HD;
    let nb = HIDDEN / 32;
    let q: Vec<u8> = det(HIDDEN * out, 41)
        .iter()
        .map(|v| (v * 254.0) as i8 as u8)
        .collect();
    let sc: Vec<u8> = det(nb * out, 42)
        .iter()
        .flat_map(|v| f16::from_f32(v * 0.02 + 0.011).to_le_bytes())
        .collect();
    let w = paddock_engine::gpu::RepackedQ8 {
        data: e.to_device_u8(&q).unwrap(),
        scale: e.to_device_u8(&sc).unwrap(),
        dims: vec![HIDDEN, out],
    };
    for n in [65usize, 300, 1024] {
        let x = e.to_device(&det(n * HIDDEN, 43 + n as u64)).unwrap();
        let mut yq = e
            .alloc_u8(HIDDEN.div_ceil(128) * n.next_multiple_of(128) * 144)
            .unwrap();
        e.quantize_q8_mmq(&x, &mut yq, HIDDEN, n).unwrap();
        let mut qg = e.alloc(n * out).unwrap();
        e.q8_0_gemm_mmq_pipe_rows(&w, &yq, 0, &mut qg, 0, n)
            .unwrap();
        let mut q1 = e.to_device(&vec![f32::NAN; n * HEADS * HD]).unwrap();
        let mut g1 = e.to_device(&vec![f32::NAN; n * HEADS * HD]).unwrap();
        e.split_qg(&qg, &mut q1, &mut g1, n, HEADS, HD).unwrap();
        let mut q2 = e.to_device(&vec![f32::NAN; n * HEADS * HD]).unwrap();
        let mut g2 = e.to_device(&vec![f32::NAN; n * HEADS * HD]).unwrap();
        e.q8_0_gemm_mmq_pipe_2seg(&w, &yq, &mut q2, &mut g2, HD, n)
            .unwrap();
        same(
            &format!("{n} rows: q"),
            &e.to_host(&q1).unwrap(),
            &e.to_host(&q2).unwrap(),
        );
        same(
            &format!("{n} rows: gate"),
            &e.to_host(&g1).unwrap(),
            &e.to_host(&g2).unwrap(),
        );
        eprintln!("{n} rows: q and gate bit-identical to the pipe + split");
    }
}
