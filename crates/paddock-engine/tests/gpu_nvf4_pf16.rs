//! The W4A16 prefill route: an NVFP4 checkpoint plane decoded exactly to
//! bf16 (slot 1100), then the bf16 prefill tile with the global scale on its
//! landing (slot 1101).
//!
//! - the decode must be exact: every bf16 weight equal to the f32 dequant of
//!   the same plane at scale2 = 1;
//! - on lattice inputs (power-of-two scales, small-integer rows: every sum
//!   exact in any order) the route must equal the scalar W4A16 GEMV bit for
//!   bit;
//! - on gaussian rows it must equal the tensor-core W4A16 tile bit for bit
//!   (same exact weights, same bf16 rows, same k order, one scaling) - the
//!   route moves time, not numbers.
//!
//! `MUSE_PF16_BENCH=1` also times the two lanes at Muse Glimmer 1.5's
//! attention shapes across prefill widths (the route's election floor).
//! Light: synthetic planes, no checkpoint.

mod common;

use std::time::Instant;

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

fn bytes(n: usize, seed: u64, f: impl Fn(u8) -> u8) -> Vec<u8> {
    let mut s = seed.max(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            f((s >> 33) as u8)
        })
        .collect()
}

#[test]
fn nvf4_pf16_route_is_the_tc_tile() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_nvf4_pf16() || !exec.has_nvf4_gemm_tc() {
        common::missing("pack has no nvf4 prefill route (slots 1100/1101) - rebuild packs/cuda");
        return;
    }
    // ragged against every tile: 4232 rows of 2624 (a 64-wide K tail)
    let (n, k) = (4232usize, 2624usize);
    let codes = bytes(n * k / 2, 3, |b| b);
    // realistic e4m3 block scales (0x28..0x47 = 0.25 .. ~3.75)
    let scales = bytes(n * k / 16, 5, |b| 0x28 + (b % 0x20));
    let plane = |s2: f32| exec.nvf4_upload(&codes, &scales, s2, n, k).expect("plane");

    // 1. the decode is exact: codes x block scales, no rounding at all (the
    //    f32 dequant of the same plane at scale2 = 1 is the same numbers)
    let unit = plane(1.0);
    let mut d_f32 = exec.alloc(n * k).expect("f32");
    exec.nvf4_dequant_f32(&unit, &mut d_f32)
        .expect("f32 dequant");
    let mut d_w16 = exec.stream_alloc_bf16(n * k + 64).expect("w16");
    exec.nvf4_dequant_bf16(&plane(0.37), &mut d_w16)
        .expect("bf16 dequant");
    let want = exec.to_host(&d_f32).expect("f32 host");
    let have = exec.stream.clone_dtoh(&d_w16).expect("w16 host");
    let diff = want
        .iter()
        .zip(&have)
        .filter(|(a, b)| a.to_bits() != b.to_f32().to_bits())
        .count();
    assert_eq!(diff, 0, "{diff} of {} decoded weights inexact", n * k);

    // 2. lattice: power-of-two block scales, small-integer rows - every sum
    //    is exact in f32 in any order, so the route must equal the scalar
    //    W4A16 GEMV bit for bit (a decode or landing bug is a whole wrong
    //    value here, never rounding noise)
    let lat = exec
        .nvf4_upload(
            &codes,
            &bytes(n * k / 16, 9, |b| 0x28 + 8 * (b % 5)),
            0.5,
            n,
            k,
        )
        .expect("lattice plane");
    exec.nvf4_dequant_bf16(&lat, &mut d_w16)
        .expect("lattice decode");
    for rows in [9usize, 1100] {
        let xs: Vec<f32> = bytes(rows * k, 13 + rows as u64, |b| b % 9)
            .into_iter()
            .map(|b| b as f32 - 4.0)
            .collect();
        let d_x = exec.to_device(&xs).expect("x");
        let mut x16 = exec.stream_alloc_bf16(rows * k).expect("x16");
        exec.convert_f32_bf16(&d_x, &mut x16, rows * k)
            .expect("narrow");
        let mut d_ref = exec.alloc(rows * n).expect("ref");
        let mut d_pf = exec.alloc(rows * n).expect("pf");
        exec.nvf4_gemv_batch(&lat, &d_x, &mut d_ref, None, rows)
            .expect("scalar");
        exec.bf16_gemm_pf_sc(&d_w16, (k, n), 0.5, &x16, &mut d_pf, rows)
            .expect("route");
        let (a, b) = (
            exec.to_host(&d_ref).expect("ref host"),
            exec.to_host(&d_pf).expect("pf host"),
        );
        let diff = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(diff, 0, "lattice rows {rows}: {diff} outputs differ");
    }

    // 3. gaussian rows: the route against the tensor-core W4A16 tile. Both
    //    multiply the same exact weights by the same bf16 rows in the same
    //    k16 order and scale the sums once, so they agree BIT FOR BIT - on
    //    the one-shot tc kernel (k 2624) and its persistent twin (k % 128
    //    == 0), and on both prefill tiles (128x256 takes k >= 4096 from 1024
    //    rows); on GB10 the route rides the f16 rings on bf16 operands, and
    //    Muse's q plane (6656 -> 4096) at 1100 rows takes the wide TMA tile
    for (n, k) in [(n, k), (520usize, 4224usize), (4096usize, 6656usize)] {
        let real = exec
            .nvf4_upload(
                &bytes(n * k / 2, 17, |b| b),
                &bytes(n * k / 16, 19, |b| 0x28 + (b % 0x20)),
                0.37,
                n,
                k,
            )
            .expect("plane");
        let mut d_w16 = exec.stream_alloc_bf16(n * k).expect("w16");
        exec.nvf4_dequant_bf16(&real, &mut d_w16).expect("decode");
        for rows in [256usize, 1100] {
            let d_x = exec.to_device(&det(rows * k, 47 + rows as u64)).expect("x");
            let mut x16 = exec.stream_alloc_bf16(rows * k).expect("x16");
            exec.convert_f32_bf16(&d_x, &mut x16, rows * k)
                .expect("narrow");
            let mut d_tc = exec.alloc(rows * n).expect("tc");
            let mut d_pf = exec.alloc(rows * n).expect("pf");
            exec.nvf4_gemm_tc(&real, &d_x, &mut d_tc, None, rows)
                .expect("tc");
            exec.bf16_gemm_pf_sc(&d_w16, (k, n), real.scale2, &x16, &mut d_pf, rows)
                .expect("route");
            let (tc, pf) = (
                exec.to_host(&d_tc).expect("tc host"),
                exec.to_host(&d_pf).expect("pf host"),
            );
            let diff = tc
                .iter()
                .zip(&pf)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                diff, 0,
                "[{k} -> {n}] x {rows}: {diff} outputs differ from the tc tile"
            );
        }
    }

    if std::env::var_os("MUSE_PF16_BENCH").is_none() {
        return;
    }
    // Muse Glimmer 1.5: q / gate 6656 -> 4096, k / v 6656 -> 256, o 4096 -> 6656
    for (k, n) in [(6656usize, 4096usize), (6656, 256), (4096, 6656)] {
        let plane = exec
            .nvf4_upload(
                &bytes(n * k / 2, 7, |b| b),
                &bytes(n * k / 16, 9, |b| 0x28 + (b % 0x20)),
                0.01,
                n,
                k,
            )
            .expect("plane");
        let mut w16 = exec.stream_alloc_bf16(n * k).expect("w16");
        for rows in [256usize, 512, 1024, 2048, 4096, 8192] {
            let d_x = exec.to_device(&det(rows * k, 11)).expect("x");
            let mut x16 = exec.stream_alloc_bf16(rows * k).expect("x16");
            let mut y = exec.alloc(rows * n).expect("y");
            let time = |f: &mut dyn FnMut()| {
                f();
                exec.synchronize().expect("sync");
                let t = Instant::now();
                for _ in 0..10 {
                    f();
                }
                exec.synchronize().expect("sync");
                t.elapsed().as_secs_f64() * 100.0
            };
            let tc = time(&mut || exec.nvf4_gemm_tc(&plane, &d_x, &mut y, None, rows).unwrap());
            let cv = time(&mut || exec.convert_f32_bf16(&d_x, &mut x16, rows * k).unwrap());
            let dq = time(&mut || exec.nvf4_dequant_bf16(&plane, &mut w16).unwrap());
            let gm = time(&mut || {
                exec.bf16_gemm_pf_sc(&w16, (k, n), 0.01, &x16, &mut y, rows)
                    .unwrap()
            });
            let tf = |ms: f64| 2.0 * (rows * k * n) as f64 / ms / 1e9;
            println!(
                "{k:>5} -> {n:>5} x {rows:>5}: tc {tc:.3} ms ({:.1} TF/s) | route {:.3} ms = \
                 dequant {dq:.3} + gemm {gm:.3} ({:.1} TF/s) [+ x16 {cv:.3}]",
                tf(tc),
                dq + gm,
                tf(gm)
            );
        }
    }
}
