//! The bf16 decode GEMVs' multi-row twins, row for row: a speculative verify
//! runs every row of its walk through them, and each row must be the one-row
//! call's bits (the decode tick's). Two pairs, at Qwen4-35B-A3B's bf16 plane
//! shapes (the FP8 checkpoint's dense planes):
//! - `bf16_gemv` / `bf16_gemv_rows` (one 128-thread block a row) against
//!   `bf16_gemv_rows_exact` (slot 1059), whole planes and row segments;
//! - `bf16_gemv_nk` (one warp a row, the wide-out planes) against
//!   `bf16_gemv_nk_mr`.
//!
//! Gated on: CUDA device + a pack carrying slot 1059.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::QuantTensor;
use paddock_models::ggml_type::GgmlType;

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
fn bf16_verify_twins_are_the_one_row_calls() {
    let Some(e) = common::gpu() else { return };
    let probe = QuantTensor {
        bytes: e.to_device_u8(&[0u8; 2 * 128 * 128]).unwrap(),
        ty: GgmlType::Bf16,
        dims: vec![128, 128],
    };
    let x0 = e.to_device(&[0f32; 2 * 128]).unwrap();
    let mut y0 = e.alloc(2 * 128).unwrap();
    if !e
        .bf16_gemv_rows_exact(&probe, 0, 128, &x0, &mut y0, 2)
        .unwrap()
    {
        common::missing("pack has no bf16_gemv_mrow_exact (slot 1059; rebuild packs/cuda)");
        return;
    }
    // (in, out): shared expert gate|up, down, k / v, indexer q|k, q, o / GDN
    // out, GDN qkv, z, hc down (lowrank + inject over the 4-stream state),
    // hc up, a ragged K
    let shapes = [
        (2048usize, 512usize),
        (512, 2048),
        (2048, 640),
        (2048, 8192),
        (4096, 2048),
        (2048, 4096),
        (8192, 260),
        (256, 8192),
        (2080, 700),
    ];
    for (in_dim, out) in shapes {
        let w = QuantTensor {
            bytes: e
                .to_device_u8(
                    &det(out * in_dim, 0x51 + out as u64)
                        .iter()
                        .flat_map(|v| half::bf16::from_f32(v * 0.05).to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap(),
            ty: GgmlType::Bf16,
            dims: vec![in_dim, out],
        };
        for batch in [2usize, 3, 5, 8, 9, 17] {
            let x = det(batch * in_dim, 0x77 + batch as u64 + in_dim as u64);
            let d_x = e.to_device(&x).unwrap();
            // the one-row calls
            let one = |f: &dyn Fn(
                &paddock_engine::gpu::GpuExecutor,
                &cudarc::driver::CudaSlice<f32>,
                &mut cudarc::driver::CudaSlice<f32>,
            ) -> bool,
                       width: usize|
             -> Option<Vec<f32>> {
                let mut out_rows = Vec::with_capacity(batch * width);
                for r in 0..batch {
                    let xr = e.to_device(&x[r * in_dim..(r + 1) * in_dim]).unwrap();
                    let mut yr = e.to_device(&vec![f32::NAN; width]).unwrap();
                    if !f(&e, &xr, &mut yr) {
                        return None;
                    }
                    out_rows.extend(e.to_host(&yr).unwrap());
                }
                Some(out_rows)
            };
            // whole plane: stock GEMV vs the slot-1059 twin
            let want = one(
                &|e, xr, yr| {
                    e.bf16_gemv(&w, None, xr, yr).unwrap();
                    true
                },
                out,
            )
            .unwrap();
            let mut d_y = e.to_device(&vec![f32::NAN; batch * out]).unwrap();
            assert!(
                e.bf16_gemv_rows_exact(&w, 0, out, &d_x, &mut d_y, batch)
                    .unwrap()
            );
            assert_eq!(
                bits(&e.to_host(&d_y).unwrap()),
                bits(&want),
                "[{in_dim} -> {out}] x {batch}: the multi-row twin parted from bf16_gemv"
            );
            // a row segment (the hc down's inject tail, its lowrank head)
            let (r0, seg) = (out / 3, out - out / 3);
            let want = one(
                &|e, xr, yr| {
                    e.bf16_gemv_rows(&w, r0, seg, xr, yr).unwrap();
                    true
                },
                seg,
            )
            .unwrap();
            let mut d_y = e.to_device(&vec![f32::NAN; batch * seg]).unwrap();
            assert!(
                e.bf16_gemv_rows_exact(&w, r0, seg, &d_x, &mut d_y, batch)
                    .unwrap()
            );
            assert_eq!(
                bits(&e.to_host(&d_y).unwrap()),
                bits(&want),
                "[{in_dim} -> {out}] rows {r0}.. x {batch}: the twin parted from bf16_gemv_rows"
            );
            // the narrow-K arm and its multi-row twin
            if let Some(want) = one(&|e, xr, yr| e.bf16_gemv_nk(&w, None, xr, yr).unwrap(), out) {
                let mut d_y = e.to_device(&vec![f32::NAN; batch * out]).unwrap();
                if e.bf16_gemv_nk_mr(&w, &d_x, &mut d_y, batch).unwrap() {
                    assert_eq!(
                        bits(&e.to_host(&d_y).unwrap()),
                        bits(&want),
                        "[{in_dim} -> {out}] x {batch}: bf16_gemv_nk_mr parted from bf16_gemv_nk"
                    );
                }
            }
        }
        eprintln!("[{in_dim} -> {out}]: twins bit-identical to the one-row calls");
    }
}
