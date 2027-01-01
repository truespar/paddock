//! Slot 1229 (`f16_gemm_inv`): the f16 GEMM in one association at every row
//! count. A row's output is the same bits in a call of 1 row or of 8192,
//! whatever tile the grid elects and wherever in it the row lies - the
//! property a packed prompt walk reads it for, as slot 1091 is read for its
//! bf16 planes. Light (no model).
//!
//! - every row count against the widest call, bit for bit, with the rows
//!   taken from inside it, so they change tile and place;
//! - the widest call against the mathematics in f64 on sampled rows;
//! - the product of a segment of a plane's rows is the plane's, there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;

fn det(n: usize, seed: u64, scale: f32) -> Vec<f16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            f16::from_f32((((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * scale)
        })
        .collect()
}

#[test]
fn f16_rows_are_row_count_invariant() {
    let Some(e) = common::gpu() else { return };
    // Planes like Qwen4's: the recurrence's alpha | beta, a router and the
    // shared expert's gate behind it (of 256 experts as there, and of 512),
    // the shared gate | up, a hyper-connection down, a wide one
    const SHAPES: [(usize, usize); 6] = [
        (2048, 64),
        (2048, 257),
        (2048, 513),
        (2048, 1024),
        (8192, 256),
        (2048, 8192),
    ];
    const ROWS: [usize; 19] = [
        1, 2, 4, 5, 8, 9, 16, 17, 63, 64, 65, 128, 129, 300, 384, 513, 1000, 1536, 2048,
    ];
    // and, at an in-dim of 8192, a whole walk's rows: GB10 takes tiles of its
    // own there, a deep one from 4096 rows on (`pd_f16_blk_deep`), the wide
    // TMA one at 8192 (`pd_f16_wide`)
    const DEEP: [usize; 2] = [4096, 8192];
    for (k, o) in SHAPES {
        let deep = DEEP.iter().filter(|_| k >= 8192);
        let rows: Vec<usize> = ROWS.iter().chain(deep).copied().collect();
        let full = *rows.last().unwrap();
        let (wh, xh) = (det(o * k, 7 + o as u64, 0.1), det(full * k, 11, 6.0));
        let (w, x) = (e.f16_to_device(&wh).unwrap(), e.f16_to_device(&xh).unwrap());
        let mut y = e.to_device(&vec![f32::NAN; full * o]).unwrap();
        if !e.f16_gemm_inv(&w, 0, &x, &mut y, k, o, full, 0.0).unwrap() {
            common::missing("pack has no f16_gemm_inv (slot 1229; rebuild packs/cuda)");
            return;
        }
        let want = e.to_host(&y).unwrap();

        // the mathematics, on rows of every tile
        let mut worst = 0.0f64;
        for r in (0..full).step_by(full / 13).chain([full - 1]) {
            let xr = &xh[r * k..(r + 1) * k];
            for j in (0..o).step_by((o / 97).max(1)).chain([o - 1]) {
                let (mut dot, mut mag) = (0.0f64, 0.0f64);
                for (a, b) in wh[j * k..(j + 1) * k].iter().zip(xr) {
                    let p = f64::from(*a) * f64::from(*b);
                    dot += p;
                    mag += p.abs();
                }
                let d = (f64::from(want[r * o + j]) - dot).abs();
                assert!(
                    d <= 1e-5 * mag + 1e-9,
                    "[{k} -> {o}] row {r} output {j}: {} against {dot}",
                    want[r * o + j]
                );
                worst = worst.max(d / mag.max(1e-30));
            }
        }

        let mut plain_off = 0usize;
        for &n in &rows {
            // rows from inside the walk, so each changes its place in a tile
            for first in [0, (full - n).min(37)] {
                let xs = e.f16_to_device(&xh[first * k..(first + n) * k]).unwrap();
                let mut ys = e.to_device(&vec![f32::NAN; n * o]).unwrap();
                assert!(e.f16_gemm_inv(&w, 0, &xs, &mut ys, k, o, n, 0.0).unwrap());
                let got = e.to_host(&ys).unwrap();
                let off = |got: &[f32]| {
                    got.iter()
                        .zip(&want[first * o..(first + n) * o])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                };
                assert_eq!(
                    off(&got),
                    0,
                    "[{k} -> {o}] at {n} rows from row {first}: outputs off the {full}-row call"
                );
                e.f16_gemm(&w, &xs, &mut ys, k, o, n, 0.0).unwrap();
                plain_off += usize::from(off(&e.to_host(&ys).unwrap()) > 0);
            }
        }

        // a segment of the plane's rows
        let (from, part) = (o / 4, o / 2);
        let mut ys = e.to_device(&vec![f32::NAN; 300 * part]).unwrap();
        assert!(
            e.f16_gemm_inv(&w, from, &x, &mut ys, k, part, 300, 0.0)
                .unwrap()
        );
        let seg = e.to_host(&ys).unwrap();
        for r in 0..300 {
            let a = &seg[r * part..(r + 1) * part];
            let b = &want[r * o + from..r * o + from + part];
            assert!(
                a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()),
                "[{k} -> {o}] row {r}: the segment {from}.. is not the plane's"
            );
        }
        eprintln!(
            "[{k} -> {o}]: 1..{full} rows bit-identical, within {worst:.1e} of the f64 sum's \
             magnitude (the plain entry: {plain_off} of {} calls with other bits)",
            2 * rows.len()
        );
    }
}
