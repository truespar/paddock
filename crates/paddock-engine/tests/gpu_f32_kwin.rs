//! Slot 1090 (`matvec_f32_kwin`): one f32 association at every row count. A
//! row's output is the same bits in a call of 1 row or of 4096, across the
//! launcher's narrow form (windows across the grid + the ascending combine)
//! and its wide form (windows inside the tiled GEMM) and every tile rung -
//! the property a packed prompt walk reads it for. Light (no model).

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

#[test]
fn kwin_rows_are_row_count_invariant() {
    let Some(e) = common::gpu() else { return };
    // the GDN alpha/beta planes and the routers of both qwen4exp models
    const SHAPES: [(usize, usize); 4] = [(2560, 96), (2048, 64), (2560, 512), (2048, 256)];
    const ROWS: [usize; 22] = [
        1, 2, 7, 15, 16, 17, 33, 63, 64, 65, 200, 255, 256, 300, 383, 384, 500, 1000, 1500, 2100,
        3000, 4096,
    ];
    let full = *ROWS.last().unwrap();
    for (k, o) in SHAPES {
        let w = e.to_device(&det(o * k, 7 + o as u64)).unwrap();
        let x = e.to_device(&det(full * k, 11 + k as u64)).unwrap();
        let mut y = e.alloc(full * o).unwrap();
        if !e.matvec_f32_kwin(&w, k, o, &x, &mut y, full).unwrap() {
            common::missing("pack has no matvec_f32_kwin (slot 1090; rebuild packs/cuda)");
            return;
        }
        let want = e.to_host(&y).unwrap();
        for &n in &ROWS {
            let xs = e.to_device(&e.to_host(&x).unwrap()[..n * k]).unwrap();
            let mut ys = e.alloc(n * o).unwrap();
            assert!(e.matvec_f32_kwin(&w, k, o, &xs, &mut ys, n).unwrap());
            let got = e.to_host(&ys).unwrap();
            let off = got
                .iter()
                .zip(&want[..n * o])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                off, 0,
                "[{k} -> {o}] at {n} rows: {off} outputs off the {full}-row call"
            );
        }
        // the association is the windowed one, not just a stable one: the
        // first row against a host fold of the same windows
        let (wh, xh) = (det(o * k, 7 + o as u64), det(full * k, 11 + k as u64));
        for j in 0..o {
            let mut tot = 0.0f32;
            for s in 0..k / 256 {
                let mut acc = 0.0f32;
                for i in s * 256..(s + 1) * 256 {
                    acc = xh[i].mul_add(wh[j * k + i], acc);
                }
                tot = if s == 0 { acc } else { tot + acc };
            }
            assert_eq!(
                tot.to_bits(),
                want[j].to_bits(),
                "[{k} -> {o}] output {j} of row 0"
            );
        }
        eprintln!("[{k} -> {o}]: 1..{full} rows bit-identical, the windowed association");
    }
}
