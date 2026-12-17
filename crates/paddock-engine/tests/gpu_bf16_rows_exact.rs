//! The bf16 decode GEMVs' multi-row twins, row for row: a speculative verify
//! runs every row of its walk through them, and each row must be the one-row
//! call's bits (the decode tick's). Two pairs, at Qwen4-35B-A3B's bf16 plane
//! shapes (the FP8 checkpoint's dense planes):
//! - `bf16_gemv` / `bf16_gemv_rows` (one 128-thread block a row) against
//!   `bf16_gemv_rows_exact` (slot 1059), whole planes and row segments;
//! - `bf16_gemv_nk` (one warp a row, the wide-out planes) against
//!   `bf16_gemv_nk_mr`.
//!
//! Widths cover each launch shape: the narrow-K twin's staged groups over the
//! deep, wide planes (16 and 24 rows, from 25 to 32 two side-by-side groups of
//! 16 on GB10 and one of 32 elsewhere, full and ragged, past 32 groups of 32),
//! over a plane one step deep the transposed-tail warps from 9 to 16 rows, on
//! GB10 to 32 in two 16-row groups, and the WR groups past them (with
//! PADDOCK_NK_MRT=0 the WR groups from 9 rows on: their 16- and 24-row groups
//! run nowhere else on GB10), and the 8-row groups everywhere else, the exact
//! arm's batch tiers (two 8-row groups at 9..16), and the K walks - a last step
//! that ends inside a stride (the staged groups' too), a K the exact arm's
//! 16-wide step cannot take (its scalar fallback), and one neither vector walk
//! can.
//!
//! And a row segment on the tile (`bf16_gemm_rows_tile`), which is exact in
//! another sense: the plane the segment would be alone, bit for bit.
//!
//! Gated on: CUDA device + a pack carrying slot 1059 (the twins). The wide
//! launches are elected on GB10: on another die PADDOCK_BF16_MR_TWINS=1 puts
//! them under this test, and without it the test holds the kernels that die
//! keeps. The bits are the same whichever launch is elected, so a green run
//! does not say which one ran.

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
    // hc up, then K walks: a last step inside a stride, K % 16 = 8, K % 8 = 4;
    // Flash-Next's hc up (two steps deep: the 8-row groups at every width) and
    // its shared expert's down (those groups with fewer warps a block), and
    // planes shallower than one step (lanes past K idle) whose last warp is
    // ragged, of the sizes that give the transposed-tail arm its smaller blocks
    let shapes = [
        (2048usize, 512usize),
        (512, 2048),
        (2048, 640),
        (2048, 8192),
        (4096, 2048),
        (2048, 4096),
        (8192, 260),
        (256, 8192),
        (2080, 1610),
        (2056, 700),
        (2052, 300),
        (320, 10240),
        (640, 2560),
        (200, 1001),
        (240, 2001),
        (128, 301),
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
        for batch in [2usize, 3, 4, 5, 8, 9, 12, 16, 17, 24, 30, 32, 40] {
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
            // row segments: a plane's tail, and its last 4 rows (the hc
            // down's inject tail, too narrow to fill the die with row blocks)
            for (r0, seg) in [(out / 3, out - out / 3), (out - 4, 4)] {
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
            }
            // the narrow-K arm and its multi-row twin (slots 518 and 522, both
            // older than the exact twin this pack was asked for)
            let want = one(&|e, xr, yr| e.bf16_gemv_nk(&w, None, xr, yr).unwrap(), out)
                .expect("the pack has slot 518");
            let mut d_y = e.to_device(&vec![f32::NAN; batch * out]).unwrap();
            assert!(
                e.bf16_gemv_nk_mr(&w, &d_x, &mut d_y, batch).unwrap(),
                "the pack has slot 522"
            );
            assert_eq!(
                bits(&e.to_host(&d_y).unwrap()),
                bits(&want),
                "[{in_dim} -> {out}] x {batch}: bf16_gemv_nk_mr parted from bf16_gemv_nk"
            );
        }
        eprintln!("[{in_dim} -> {out}]: twins bit-identical to the one-row calls");
    }
}

/// A row segment of a fused plane on the tile, at the widths where it stands
/// in for the multi-row GEMV (2..=8 rows) and one past them: the host's
/// products over the segment's rows, and bit for bit what the tile gives the
/// segment as a plane of its own - so the rows read are the segment's, at the
/// hyper-connection down's two segments and at one inside a plane.
#[test]
fn a_row_segment_on_the_tile_is_the_plane_it_would_be_alone() {
    let Some(e) = common::gpu() else { return };
    // (in, out, the segment's first row, its rows): hc down's lowrank head
    // and its inject tail over the 4-stream state, the middle of k / v
    let shapes = [
        (8192usize, 260usize, 0usize, 256usize),
        (8192, 260, 256, 4),
        (2048, 640, 200, 312),
    ];
    for (in_dim, out, r0, seg) in shapes {
        let w: Vec<f32> = det(out * in_dim, 0x51 + out as u64)
            .iter()
            .map(|v| half::bf16::from_f32(v * 0.05).to_f32())
            .collect();
        let plane = |rows: std::ops::Range<usize>| QuantTensor {
            bytes: e
                .to_device_u8(
                    &w[rows.start * in_dim..rows.end * in_dim]
                        .iter()
                        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap(),
            ty: GgmlType::Bf16,
            dims: vec![in_dim, rows.len()],
        };
        let (whole, alone) = (plane(0..out), plane(r0..r0 + seg));
        for batch in [2usize, 4, 8, 9] {
            let x = det(batch * in_dim, 0x77 + batch as u64 + in_dim as u64);
            let d_x = e.to_device(&x).unwrap();
            let tile = |w: &QuantTensor, first: usize| {
                let mut d_y = e.to_device(&vec![f32::NAN; batch * seg]).unwrap();
                e.bf16_gemm_rows_tile(w, first, seg, &d_x, &mut d_y, batch)
                    .unwrap();
                e.to_host(&d_y).unwrap()
            };
            let got = tile(&whole, r0);
            assert_eq!(
                bits(&got),
                bits(&tile(&alone, 0)),
                "[{in_dim} -> {out}] rows {r0}.. x {batch}: not the segment alone"
            );
            // The tensor-core arm rounds the activations to bf16 where it
            // stages them, the f32 tile of an older pack takes them as they
            // are: the products are over one or the other.
            let host = |round: bool| -> f64 {
                let (mut num, mut den) = (0f64, 0f64);
                for (r, xr) in x.chunks_exact(in_dim).enumerate() {
                    for (o, wr) in w[r0 * in_dim..].chunks_exact(in_dim).take(seg).enumerate() {
                        let want: f64 = wr
                            .iter()
                            .zip(xr)
                            .map(|(w, x)| {
                                let x = if round {
                                    half::bf16::from_f32(*x).to_f32()
                                } else {
                                    *x
                                };
                                f64::from(*w) * f64::from(x)
                            })
                            .sum();
                        num += (f64::from(got[r * seg + o]) - want).powi(2);
                        den += want * want;
                    }
                }
                (num / den).sqrt()
            };
            let err = host(true).min(host(false));
            assert!(
                err < 1e-5,
                "[{in_dim} -> {out}] rows {r0}.. x {batch}: {err:e} off the host's products"
            );
        }
        eprintln!(
            "[{in_dim} -> {out}] rows {r0}..{}: the tile's segment is the plane alone",
            r0 + seg
        );
    }
}

/// Slot 1175: the exact twin's two row segments in one launch - the
/// hyper-connection down's low-rank rows (through `q4x_scale_silu`'s scale +
/// silu) and its inject rows - row for row the one-row segment calls, and
/// the silu rows what `q4x_scale_silu` makes of them.
#[test]
fn bf16_exact_two_segments_are_the_one_row_segment_calls() {
    let Some(e) = common::gpu() else { return };
    // (in, out, split): the hc down (lowrank 256 + 4 inject rows), a split
    // inside a block of 8 rows, a narrow tail, and a K the 16-wide walk ends
    // inside a stride of
    let shapes = [
        (8192usize, 260usize, 256usize),
        (2048, 700, 645),
        (2048, 130, 2),
        (2080, 300, 296),
    ];
    for (in_dim, out, split) in shapes {
        let ob = out - split;
        let w = QuantTensor {
            bytes: e
                .to_device_u8(
                    &det(out * in_dim, 0x2b + out as u64)
                        .iter()
                        .flat_map(|v| half::bf16::from_f32(v * 0.05).to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap(),
            ty: GgmlType::Bf16,
            dims: vec![in_dim, out],
        };
        for batch in [1usize, 2, 3, 4, 5, 8, 9, 16, 17, 32, 40] {
            let x = det(batch * in_dim, 0x91 + batch as u64 + in_dim as u64);
            let d_x = e.to_device(&x).unwrap();
            for silu in [None, Some(0.25f32)] {
                let mut ya = e.to_device(&vec![f32::NAN; batch * split]).unwrap();
                let mut yb = e.to_device(&vec![f32::NAN; batch * ob]).unwrap();
                if !e
                    .bf16_gemv_rows_exact_2seg(&w, split, ob, &d_x, &mut ya, &mut yb, batch, silu)
                    .unwrap()
                {
                    common::missing("pack has no bf16_gemv_mrow_exact_2seg_f32 (slot 1175)");
                    return;
                }
                // the one-row segment calls, row by row, then the silu
                let mut wa = Vec::with_capacity(batch * split);
                let mut wb = Vec::with_capacity(batch * ob);
                for r in 0..batch {
                    let xr = e.to_device(&x[r * in_dim..(r + 1) * in_dim]).unwrap();
                    let mut a = e.to_device(&vec![f32::NAN; split]).unwrap();
                    let mut b = e.to_device(&vec![f32::NAN; ob]).unwrap();
                    e.bf16_gemv_rows(&w, 0, split, &xr, &mut a).unwrap();
                    e.bf16_gemv_rows(&w, split, ob, &xr, &mut b).unwrap();
                    wa.extend(e.to_host(&a).unwrap());
                    wb.extend(e.to_host(&b).unwrap());
                }
                if let Some(inv) = silu {
                    let mut d = e.to_device(&wa).unwrap();
                    e.q4x_scale_silu(&mut d, batch * split, inv).unwrap();
                    wa = e.to_host(&d).unwrap();
                }
                assert_eq!(
                    bits(&e.to_host(&ya).unwrap()),
                    bits(&wa),
                    "[{in_dim} -> {out}] rows ..{split} x {batch} (silu {silu:?}): the two-segment \
                     launch parted from the one-row calls"
                );
                assert_eq!(
                    bits(&e.to_host(&yb).unwrap()),
                    bits(&wb),
                    "[{in_dim} -> {out}] rows {split}.. x {batch}: the two-segment launch's tail \
                     parted from the one-row calls"
                );
            }
        }
        eprintln!(
            "[{in_dim} -> {out}] split {split}: two segments bit-identical to the one-row calls"
        );
    }
}
