//! Slot 1083 (the hyper-connection up + mix rebuild over an f16 state that
//! also lands its output's mmq rows) against slot 1071 and the quantize pass
//! it retires, bit for bit: the output, and every byte the quantize writes
//! (padded rows included), at Qwen4's shape (low rank 256 -> 4 streams of
//! 2048) over walk widths that do and do not fill a tile.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;
use paddock_engine::gpu::HcPlane;

const HC: usize = 4;
const HIDDEN: usize = 2048;
const LR: usize = 256;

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

#[test]
fn up_mix_lands_the_block_inputs_mmq_rows() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q8_0_gemm_mmq_pipe_hcmix_rn_biq() {
        common::missing("pack has no slot 1083 (rebuild packs/cuda)");
        return;
    }
    let out = HC * HIDDEN;
    let nb = LR / 32;
    let q: Vec<u8> = det(LR * out, 61)
        .iter()
        .map(|v| (v * 254.0) as i8 as u8)
        .collect();
    let sc: Vec<u8> = det(nb * out, 62)
        .iter()
        .flat_map(|v| f16::from_f32(v * 0.02 + 0.011).to_le_bytes())
        .collect();
    let w = paddock_engine::gpu::RepackedQ8 {
        data: e.to_device_u8(&q).unwrap(),
        scale: e.to_device_u8(&sc).unwrap(),
        dims: vec![LR, out],
    };
    for n in [65usize, 300, 1000, 4096] {
        let x = e.to_device(&det(n * LR, 63 + n as u64)).unwrap();
        let mut yq = e
            .alloc_u8(LR.div_ceil(128) * n.next_multiple_of(128) * 144)
            .unwrap();
        e.quantize_q8_mmq(&x, &mut yq, LR, n).unwrap();
        let hb: Vec<f16> = det(n * out, 64 + n as u64)
            .iter()
            .map(|v| f16::from_f32(v * 16.0))
            .collect();
        let d_h = e.f16_to_device(&hb).unwrap();
        let aux: Vec<f32> = det(out, 65)
            .iter()
            .map(|v| 0.3 * v)
            .chain(det(n * HC, 66).iter().map(|v| 0.05 + 0.1 * v.abs()))
            .collect();
        let d_aux = e.to_device(&aux).unwrap();
        let qbytes = HIDDEN.div_ceil(128) * n.next_multiple_of(128) * 144;
        // the reference: slot 1071, then the quantize pass over its output
        let mut o1 = e.to_device(&vec![f32::NAN; n * HIDDEN]).unwrap();
        e.q8_0_gemm_mmq_pipe_hcmix_rn(&w, &yq, HcPlane::F16(&d_h), &d_aux, &mut o1, n, HIDDEN)
            .unwrap();
        let mut q1 = e.to_device_u8(&vec![0xA5u8; qbytes]).unwrap();
        e.quantize_q8_mmq(&o1, &mut q1, HIDDEN, n).unwrap();
        // slot 1083, its rows into a buffer full of other bytes
        let mut o2 = e.to_device(&vec![f32::NAN; n * HIDDEN]).unwrap();
        let mut q2 = e.to_device_u8(&vec![0x5Au8; qbytes]).unwrap();
        e.q8_0_gemm_mmq_pipe_hcmix_rn_biq(&w, &yq, &d_h, &d_aux, &mut o2, &mut q2, n, HIDDEN)
            .unwrap();
        let (a, b) = (e.to_host(&o1).unwrap(), e.to_host(&o2).unwrap());
        if let Some(i) = a
            .iter()
            .zip(&b)
            .position(|(x, y)| x.to_bits() != y.to_bits())
        {
            panic!("{n} rows: output element {i} parted ({} vs {})", a[i], b[i]);
        }
        let (qa, qb) = (
            e.to_host_u8_len(&q1, qbytes).unwrap(),
            e.to_host_u8_len(&q2, qbytes).unwrap(),
        );
        if let Some(i) = qa.iter().zip(&qb).position(|(x, y)| x != y) {
            panic!("{n} rows: mmq byte {i} parted ({} vs {})", qa[i], qb[i]);
        }
        eprintln!("{n} rows: output and its mmq rows bit-identical to slot 1071 + the quantize");
    }
}
