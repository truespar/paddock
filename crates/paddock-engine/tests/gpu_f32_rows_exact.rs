//! The exact walk's f32 matvec (slot 1176, `matvec_f32_rows_exact`): a
//! speculative verify runs the MoE router through it, and every row must be
//! the one-row call's bits (the decode tick's) - top-k reads the router's
//! logits, where a last-ulp change can flip a near tie and with it the
//! experts. Held row for row to `matvec_f32_rows` at one row, at the router's
//! shape (the shared expert's gate row beside it, and alone), GDN's alpha||beta
//! plane, a narrow deep plane, and a K that ends inside the walk's stride
//! (every block width the launcher elects); widths across its tiers, the
//! 15-row chunk the fallback used, and past 32.
//!
//! Gated on: CUDA device + a pack carrying slot 1176.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn f32_exact_rows_are_the_one_row_calls() {
    let Some(e) = common::gpu() else { return };
    // (rows in the plane, first row, rows read, in)
    let shapes = [
        (257usize, 0usize, 256usize, 2048usize),
        (257, 256, 1, 2048),
        (257, 0, 257, 2048),
        (64, 0, 64, 2048),
        (4, 0, 4, 8192),
        (40, 3, 33, 2050),
    ];
    for (rows, first, out, in_dim) in shapes {
        let w = e
            .to_device(&det(rows * in_dim, 0x3c + in_dim as u64))
            .unwrap();
        for batch in [1usize, 2, 3, 4, 5, 8, 9, 12, 15, 16, 17, 24, 32, 40] {
            let x = det(batch * in_dim, 0x5a + batch as u64 + in_dim as u64);
            let d_x = e.to_device(&x).unwrap();
            let mut got = e.to_device(&vec![f32::NAN; batch * out]).unwrap();
            e.matvec_f32_rows_exact(&w, first, in_dim, out, &d_x, &mut got, batch)
                .unwrap();
            let mut want = Vec::with_capacity(batch * out);
            for r in 0..batch {
                let xr = e.to_device(&x[r * in_dim..(r + 1) * in_dim]).unwrap();
                let mut yr = e.to_device(&vec![f32::NAN; out]).unwrap();
                e.matvec_f32_rows(&w, first, in_dim, out, &xr, &mut yr, 1)
                    .unwrap();
                want.extend(e.to_host(&yr).unwrap());
            }
            assert_eq!(
                bits(&e.to_host(&got).unwrap()),
                bits(&want),
                "[{in_dim} -> rows {first}..{}] x {batch}: the exact rows parted from the one-row \
                 calls",
                first + out
            );
        }
        eprintln!(
            "[{in_dim} -> rows {first}..{}]: exact rows bit-identical to the one-row calls",
            first + out
        );
    }
    if !e.has_matvec_f32_rows_exact() {
        common::missing("pack has no matvec_f32_rows_exact (slot 1176): the chunked fallback ran");
    }
}
