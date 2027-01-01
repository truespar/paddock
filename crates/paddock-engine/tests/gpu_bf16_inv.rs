//! Slot 1091 (`bf16_gemm_inv`): one bf16 association at every row count. A
//! row's output is the same bits in a call of 1 row or of 4096, whichever
//! tile the width elects, whether the plane runs unsplit or - few output rows
//! over a deep K, on the dies that take it - in slabs of 512 columns; and in
//! however many launches a wide call takes. The property a packed prompt walk
//! reads it for. Light (no model).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::bf16;
use paddock_engine::gpu::QuantTensor;
use paddock_models::ggml_type::GgmlType;

/// bf16 values, so that the operands the tensor cores read are these.
fn det(n: usize, seed: u64) -> Vec<bf16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            bf16::from_f32(((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
        })
        .collect()
}

#[test]
fn bf16_rows_are_row_count_invariant() {
    let Some(e) = common::gpu() else { return };
    // Qwen4-35B-A3B's hyper-connection down as a walk reads it, its low-rank
    // rows and its 4 inject rows, then a plane of 512 outputs, one a little
    // wider (never split), and Hy4.1-flash's widths
    const SHAPES: [(usize, usize, usize, usize); 6] = [
        (8192, 260, 0, 256),
        (8192, 260, 256, 4),
        (4096, 512, 0, 512),
        (2048, 640, 0, 640),
        (3072, 512, 0, 512),
        (12288, 324, 320, 4),
    ];
    const ROWS: [usize; 20] = [
        1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 300, 511, 1000, 1024, 1025, 2500, 4096,
    ];
    let full = *ROWS.last().unwrap();
    for (k, rows, first, o) in SHAPES {
        let wh = det(rows * k, 7 + o as u64);
        let w = QuantTensor {
            bytes: e
                .to_device_u8(&wh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .unwrap(),
            ty: GgmlType::Bf16,
            dims: vec![k, rows],
        };
        let xh: Vec<f32> = det(full * k, 11 + k as u64)
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let run = |n: usize| -> Option<Vec<f32>> {
            let x = e.to_device(&xh[..n * k]).unwrap();
            let mut y = e.alloc(n * o).unwrap();
            let took = e.bf16_gemm_inv(&w, first, o, &x, &mut y, n).unwrap();
            took.then(|| e.to_host(&y).unwrap())
        };
        let Some(want) = run(full) else {
            common::missing("pack has no bf16_gemm_mma_inv (slot 1091; rebuild packs/cuda)");
            return;
        };
        for n in ROWS {
            let off = run(n)
                .unwrap()
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                off, 0,
                "[{k} -> {o}] at {n} rows: {off} outputs off the {full}-row call"
            );
        }
        // ...and the right numbers: rows from every launch of the wide call
        for r in [0, 1, 127, 1023, 1024, 2047, 3333, full - 1] {
            let x = &xh[r * k..(r + 1) * k];
            for j in 0..o {
                let wr = &wh[(first + j) * k..(first + j + 1) * k];
                let terms = wr.iter().zip(x).map(|(a, b)| a.to_f64() * *b as f64);
                let (sum, size) = terms.fold((0f64, 0f64), |(s, m), t| (s + t, m + t.abs()));
                let got = want[r * o + j] as f64;
                assert!(
                    (got - sum).abs() <= 1e-6 * size,
                    "[{k} -> {o}] row {r} output {j}: {got} for {sum}"
                );
            }
        }
        eprintln!("[{k} -> {o}]: 1..{full} rows bit-identical and right");
    }
}

/// Slot 1182 (`bf16_gemm_inv16`): the same property off activations narrowed
/// ahead of the call, over the widths where it changes tile and where it
/// changes from slabs in blocks of their own to slabs summed in one block;
/// and a plane's two segments landed by one launch are the bits of theirs.
#[test]
fn narrowed_rows_are_row_count_invariant() {
    let Some(e) = common::gpu() else { return };
    if !e.has_bf16_gemm_inv16() {
        common::missing("pack has no bf16_gemm_inv16 (slot 1182; rebuild packs/cuda)");
        return;
    }
    // (K, first segment, second): Qwen4's planes on one card and on two, its
    // low-rank up, a K that ends inside a slab, then Hy4.1-flash's
    const SHAPES: [(usize, usize, usize); 9] = [
        (8192, 256, 4),
        (2048, 2048, 0),
        (2048, 8192, 0),
        (4096, 2048, 0),
        (512, 2048, 0),
        (256, 8192, 0),
        (1296, 1000, 24),
        (3072, 3072, 1536),
        (12288, 320, 4),
    ];
    const ROWS: [usize; 17] = [
        1, 3, 32, 33, 64, 65, 128, 129, 255, 384, 500, 513, 768, 1024, 1500, 2049, 4096,
    ];
    let full = *ROWS.last().unwrap();
    let xh: Vec<f32> = det(full * 12288, 5).iter().map(|v| v.to_f32()).collect();
    let xf = e.to_device(&xh).unwrap();
    let mut x = e.stream_alloc_bf16(xh.len()).unwrap();
    e.convert_f32_bf16(&xf, &mut x, xh.len()).unwrap();
    for (k, oq, ob) in SHAPES {
        let m = oq + ob;
        let wh = det(m * k, 3 + k as u64);
        let w = QuantTensor {
            bytes: e
                .to_device_u8(&wh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .unwrap(),
            ty: GgmlType::Bf16,
            dims: vec![k, m],
        };
        let two = |n: usize| {
            let (mut a, mut b) = (e.alloc(n * oq).unwrap(), e.alloc(n * ob.max(1)).unwrap());
            let yb = (ob > 0).then_some(&mut b);
            assert!(
                e.bf16_gemm_inv16(&w, (oq, ob), &x, 0, &mut a, yb, n)
                    .unwrap()
            );
            (e.to_host(&a).unwrap(), e.to_host(&b).unwrap())
        };
        let off = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        };
        let (qa, qb) = two(full);
        for n in ROWS {
            let (a, b) = two(n);
            let bad = off(&a, &qa) + off(&b[..n * ob], &qb);
            assert_eq!(
                bad, 0,
                "[{k} -> {oq} + {ob}] at {n} rows: {bad} outputs off"
            );
            // the whole plane as one segment
            let mut y = e.alloc(n * m).unwrap();
            assert!(
                e.bf16_gemm_inv16(&w, (m, 0), &x, 0, &mut y, None, n)
                    .unwrap()
            );
            let y = e.to_host(&y).unwrap();
            for r in 0..n {
                let bad = off(&y[r * m..r * m + oq], &qa[r * oq..])
                    + off(&y[r * m + oq..(r + 1) * m], &qb[r * ob..(r + 1) * ob]);
                assert_eq!(bad, 0, "[{k} -> {m}] row {r} of {n}: {bad} outputs off");
            }
        }
        for r in [0, 1, 127, 1023, 2048, full - 1] {
            let xr = &xh[r * k..(r + 1) * k];
            for j in 0..m {
                let terms = wh[j * k..(j + 1) * k].iter().zip(xr);
                let (sum, size) = terms
                    .map(|(a, b)| a.to_f64() * *b as f64)
                    .fold((0f64, 0f64), |(s, m), t| (s + t, m + t.abs()));
                let got = if j < oq {
                    qa[r * oq + j]
                } else {
                    qb[r * ob + j - oq]
                } as f64;
                assert!(
                    (got - sum).abs() <= 1e-6 * size,
                    "[{k} -> {m}] row {r} output {j}: {got} for {sum}"
                );
            }
        }
        // one slab, or a plane slot 1091 slabs too: its bits
        if k <= 512 || (k % 512 == 0 && k >= 2048 && m <= 512) {
            let mut y = e.alloc(300 * m).unwrap();
            if e.bf16_gemm_inv(&w, 0, m, &xf, &mut y, 300).unwrap()
                && (k <= 512 || e.compute_capability() == (12, 0))
            {
                let y = e.to_host(&y).unwrap();
                let bad: usize = (0..300)
                    .map(|r| off(&y[r * m..r * m + oq], &qa[r * oq..]))
                    .sum();
                assert_eq!(bad, 0, "[{k} -> {m}]: {bad} outputs off slot 1091's");
            }
        }
        eprintln!("[{k} -> {oq} + {ob}]: 1..{full} rows bit-identical and right");
    }
}
