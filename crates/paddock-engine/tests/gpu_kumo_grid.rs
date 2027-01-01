//! Kumo-Tabular past the CUDA grid's 65535 blocks in y and z: the GEMM's M
//! tiles (grid.y) and the attention's batch (grid.z) go in launches of at
//! most 65535. Tables past 65535 rows (context and query), or whose row
//! blocks run past 65535 * 64 = 4,194,240 tokens (rows x (columns + 4)),
//! need that (`paddock_models::kumo::MAX_CONTEXT_ROWS`, `MAX_CELLS`).
//!
//! - The split launches give every row the bits a launch over those rows
//!   alone gives: the GEMM over 65535 * 64 + 200 rows, read at its first
//!   rows, across the split and at its last (64-row tiles on both sides);
//!   the attention over 70,000 batches, likewise.
//! - The whole model at the limits (small-classification): 65,536 context
//!   rows and 1,024 query rows over 4 columns, and 31,744 + 1,024 rows over
//!   128 columns (4,194,304 cells). Each pass runs, learns a one-column rule,
//!   gives a query row predicted alone the bits it has among the others, and
//!   the fused blocks agree with the op-by-op reference blocks to the bit.
//!
//! Gated on: CUDA + a pack with the Kumo lane; the model part also on
//! PADDOCK_HEAVY_TESTS and the Kumo exports (`KUMO_REFERENCE_DIR`, default
//! the checkout's `target/kumo-reference`).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;

use paddock_engine::gpu::KumoEpi;
use paddock_engine::gpu_model::kumo::GpuKumo;
use paddock_models::kumo::Table;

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
fn kumo_gemm_rows_past_65535_tiles_keep_their_bits() {
    let Some(e) = common::gpu() else { return };
    if !e.has_kumo() {
        common::missing("this pack predates the Kumo-Tabular lane");
        return;
    }
    // 64-row tiles above 2048 rows: the rows past 65535 * 64 take a second
    // launch, and this table has 62.5 tiles of them (a ragged last one), so
    // a range straddling the split fits inside it
    let (k, n) = (32usize, 64usize);
    let split = 65535usize * 64;
    let m = split + 4000;
    let x = det(m * k, 0x4b);
    let d_x = e.to_device(&x).unwrap();
    drop(x);
    let d_w = e.to_device(&det(n * k, 0x77)).unwrap();
    let d_b = e.to_device(&det(n, 0x19)).unwrap();
    let mut d_y = e.to_device(&vec![f32::NAN; m * n]).unwrap();
    e.kumo_gemm(
        (&d_x, 0),
        (&d_w, 0),
        Some((&d_b, 0)),
        &mut d_y,
        None,
        (k, n, m),
        KumoEpi::Gelu,
        1,
        (0, 0, 0),
    )
    .unwrap();
    let y = e.to_host(&d_y).unwrap();
    drop(d_y);
    assert!(y.iter().all(|v| v.is_finite()), "every row written");
    // each range is its own launch of 2112 rows (64-row tiles too)
    let rows = 2112usize;
    for first in [0, split - rows / 2, m - rows] {
        let mut d_r = e.to_device(&vec![f32::NAN; rows * n]).unwrap();
        e.kumo_gemm(
            (&d_x, first * k),
            (&d_w, 0),
            Some((&d_b, 0)),
            &mut d_r,
            None,
            (k, n, rows),
            KumoEpi::Gelu,
            1,
            (0, 0, 0),
        )
        .unwrap();
        let want = e.to_host(&d_r).unwrap();
        assert_eq!(
            bits(&y[first * n..(first + rows) * n]),
            bits(&want),
            "rows {first}..{}: the split launch moved a bit",
            first + rows
        );
    }
    eprintln!(
        "kumo_gemm: {m} rows ({} tiles of 64) = the same rows alone",
        m.div_ceil(64)
    );
}

#[test]
fn kumo_attention_past_65535_batches_keeps_its_bits() {
    let Some(e) = common::gpu() else { return };
    if !e.has_kumo() {
        common::missing("this pack predates the Kumo-Tabular lane");
        return;
    }
    // the per-row attention's shape: a batch a table row, a few tokens each
    let (heads, hd, len, kvh) = (2usize, 32usize, 6usize, 2usize);
    let batch = 70_000usize;
    let per_q = len * heads * hd;
    let per_kv = len * kvh * hd;
    let q = det(batch * per_q, 0x21);
    let k = det(batch * per_kv, 0x22);
    let v = det(batch * per_kv, 0x23);
    let run = |b0: usize, nb: usize| {
        let dq = e.to_device(&q[b0 * per_q..(b0 + nb) * per_q]).unwrap();
        let dk = e.to_device(&k[b0 * per_kv..(b0 + nb) * per_kv]).unwrap();
        let dv = e.to_device(&v[b0 * per_kv..(b0 + nb) * per_kv]).unwrap();
        let mut out = e.to_device(&vec![f32::NAN; nb * per_q]).unwrap();
        e.kumo_attention(
            &dq,
            &dk,
            &dv,
            &mut out,
            (heads, hd),
            (nb, len, len, kvh),
            len,
            0,
            (0, len),
        )
        .unwrap();
        e.to_host(&out).unwrap()
    };
    let all = run(0, batch);
    assert!(all.iter().all(|x| x.is_finite()), "every batch written");
    for (b0, nb) in [(0usize, 16usize), (65535 - 8, 16), (batch - 16, 16)] {
        assert_eq!(
            bits(&all[b0 * per_q..(b0 + nb) * per_q]),
            bits(&run(b0, nb)),
            "batches {b0}..{}: the split launch moved a bit",
            b0 + nb
        );
    }
    eprintln!("kumo_attention: {batch} batches = the same batches alone");
}

#[test]
fn kumo_serves_tables_at_the_row_and_cell_limits() {
    if !common::heavy() {
        return;
    }
    let root = std::env::var_os("KUMO_REFERENCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/kumo-reference")
        });
    let dir = root.join("small-classification");
    if !dir.join("model.safetensors").exists() {
        common::missing(&format!("no Kumo export at {}", dir.display()));
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if !exec.has_kumo() {
        common::missing("this pack predates the Kumo-Tabular lane");
        return;
    }
    let mut m = GpuKumo::load(exec, &dir).expect("load the checkpoint");
    use paddock_models::kumo::{MAX_CELLS, MAX_CONTEXT_ROWS, MAX_QUERY_ROWS};
    let shapes = [
        (MAX_CONTEXT_ROWS, MAX_QUERY_ROWS, 4usize),
        (MAX_CELLS / 128 - MAX_QUERY_ROWS, MAX_QUERY_ROWS, 128),
    ];
    for (nc, q, cols) in shapes {
        let rows = nc + q;
        // the label is the sign of column 0; the other columns are noise
        let x = det(rows * cols, 0x5e + cols as u64);
        let y: Vec<f32> = (0..nc).map(|r| f32::from(x[r * cols] > 0.)).collect();
        let cat = vec![false; cols];
        let t = Table {
            x: &x,
            y: &y,
            categorical: &cat,
            query_rows: q,
        };
        let t0 = std::time::Instant::now();
        let out = m.predict(&t).expect("predict at the limit");
        let secs = t0.elapsed().as_secs_f64();
        let per = out.values.len() / q;
        assert_eq!(out.values.len(), q * per, "output length");
        assert!(out.values.iter().all(|v| v.is_finite()), "finite outputs");
        // the rule is learnable from the context: the clear query rows follow it
        let (mut clear, mut right) = (0usize, 0usize);
        for i in 0..q {
            let x0 = x[(nc + i) * cols];
            if x0.abs() < 0.1 {
                continue;
            }
            let o = &out.values[i * per..i * per + 2];
            clear += 1;
            right += usize::from((o[1] > o[0]) == (x0 > 0.));
        }
        let acc = right as f64 / clear.max(1) as f64;
        eprintln!(
            "kumo {nc}+{q} rows x {cols} columns ({} cells): {secs:.1} s, workspace {:.2} GB, \
             {right}/{clear} clear query rows right",
            rows * cols,
            out.workspace_bytes as f64 / 1e9
        );
        assert!(acc > 0.9, "accuracy {acc:.3} on a one-column rule");
        // a query row alone has the bits it has among the others
        for i in [0usize, q - 1] {
            let mut xi = x[..nc * cols].to_vec();
            xi.extend_from_slice(&x[(nc + i) * cols..(nc + i + 1) * cols]);
            let one = m
                .predict(&Table {
                    x: &xi,
                    y: &y,
                    categorical: &cat,
                    query_rows: 1,
                })
                .expect("one query row");
            assert_eq!(
                bits(&one.values),
                bits(&out.values[i * per..(i + 1) * per]),
                "query row {i} alone moved"
            );
        }
        // the op-by-op reference blocks agree with the fused ones
        m.set_reference_path(true);
        let refd = m.predict(&t).expect("reference path at the limit");
        m.set_reference_path(false);
        assert_eq!(
            bits(&refd.values),
            bits(&out.values),
            "fused and reference blocks parted"
        );
    }
}
