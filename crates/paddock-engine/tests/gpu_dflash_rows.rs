//! The DFlash2 drafter's projection classes at draft-round widths.
//!
//! A draft round runs every warm slot's block as one batch of `n * rows`
//! rows, so each drafter plane sees r = 2..128. Every row of a batched
//! product must be the product of that row alone: this gate checks each row
//! of the batched call against the one-row call on the same input, over the
//! two classes the 1.5 assistant ships (NVFP4 W4A16 planes and BF16 planes)
//! at its shapes, across the widths a round can take. The bar is a broken
//! row, not rounding: past 8 rows the W4A16 planes take the tensor-core tile,
//! whose bf16 activations sit ~1.5e-3 (relative) off the f32-row GEMV on
//! every row alike.
//!
//! Light: synthetic planes, no checkpoint. Gated on a CUDA device + built pack.

mod common;

use paddock_engine::gpu::QuantTensor;
use paddock_models::ggml_type::GgmlType;

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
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

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

const WIDTHS: [usize; 9] = [2, 8, 12, 20, 24, 32, 40, 64, 128];

#[test]
fn drafter_planes_are_row_invariant() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_nvf4_gemm_tc() {
        common::missing("pack has no nvf4 tensor-core GEMM - rebuild packs/cuda");
        return;
    }
    let mut bad = Vec::new();

    // NVFP4 W4A16: q / k|v / o / MLP up and down at the assistant's geometry
    for (n, k) in [
        (4096usize, 6656usize),
        (1024, 6656),
        (6656, 4096),
        (19968, 6656),
        (6656, 19968),
    ] {
        let codes = bytes(n * k / 2, 3 + n as u64, |b| b);
        let scales = bytes(n * k / 16, 5 + k as u64, |b| 0x28 + (b % 0x20));
        let plane = exec
            .nvf4_upload(&codes, &scales, 0.37, n, k)
            .expect("plane");
        for &r in &WIDTHS {
            let x = det(r * k, (n * 31 + r) as u64);
            let d_x = exec.to_device(&x).expect("x");
            let mut d_y = exec.alloc(r * n).expect("y");
            if r <= 8 {
                exec.nvf4_gemv_batch(&plane, &d_x, &mut d_y, None, r)
                    .expect("gemv batch");
            } else {
                exec.nvf4_gemm_tc(&plane, &d_x, &mut d_y, None, r)
                    .expect("gemm tc");
            }
            let y = exec.to_host(&d_y).expect("y host");
            for i in 0..r {
                let d_xi = exec.to_device(&x[i * k..(i + 1) * k]).expect("xi");
                let mut d_yi = exec.alloc(n).expect("yi");
                exec.nvf4_gemv(&plane, &d_xi, &mut d_yi, None)
                    .expect("gemv");
                let yi = exec.to_host(&d_yi).expect("yi host");
                let e = rel_err(&y[i * n..(i + 1) * n], &yi);
                if e > 1e-2 {
                    bad.push(format!("nvf4 {n}x{k} r={r} row {i}: rel {e:.3e}"));
                }
            }
        }
    }

    // BF16: the conv kernel projections (6656 -> 2*taps*groups) and the
    // selector's hidden projection (6656 -> rank)
    for (n, k) in [(1664usize, 6656usize), (256, 6656)] {
        let w: Vec<u16> = det(n * k, 7 + n as u64)
            .iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect();
        let wb: Vec<u8> = w.iter().flat_map(|h| h.to_le_bytes()).collect();
        let plane = QuantTensor {
            bytes: exec.stream.clone_htod(&wb).expect("bf16 bytes"),
            ty: GgmlType::Bf16,
            dims: vec![k, n],
        };
        for &r in &WIDTHS {
            let x = det(r * k, (n * 17 + r) as u64);
            let d_x = exec.to_device(&x).expect("x");
            let mut d_y = exec.alloc(r * n).expect("y");
            exec.bf16_gemm(&plane, None, &d_x, &mut d_y, r)
                .expect("bf16 gemm");
            let y = exec.to_host(&d_y).expect("y host");
            for i in 0..r {
                let d_xi = exec.to_device(&x[i * k..(i + 1) * k]).expect("xi");
                let mut d_yi = exec.alloc(n).expect("yi");
                exec.bf16_gemv(&plane, None, &d_xi, &mut d_yi)
                    .expect("bf16 gemv");
                let yi = exec.to_host(&d_yi).expect("yi host");
                let e = rel_err(&y[i * n..(i + 1) * n], &yi);
                if e > 1e-2 {
                    bad.push(format!("bf16 {n}x{k} r={r} row {i}: rel {e:.3e}"));
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} rows off:\n{}",
        bad.len(),
        bad[..bad.len().min(40)].join("\n")
    );
}

/// The fragment layout (Muse Glimmer 1.5's W4A16 planes) against the row
/// layout on the same codes: slot 1106's bf16 decode lands slot 1100's bits,
/// and the fragment tile's unsplit sums are the row tile's at every width -
/// split widths within the f32 regroup class. Ragged rows (out % 128) ride
/// the plane's zero-padded tile.
#[test]
fn fragment_planes_are_the_row_planes() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_nvf4_tf() || !exec.has_nvf4_dequant_bf16(paddock_engine::gpu::Nvf4Layout::Frag) {
        common::missing("pack has no fragment lane / slot 1106 - rebuild packs/cuda");
        return;
    }
    for (n, k) in [
        (4096usize, 6656usize),
        (256, 6656),
        (6656, 4096),
        (1000, 768),
    ] {
        let codes = bytes(n * k / 2, 21 + n as u64, |b| b);
        let scales = bytes(n * k / 16, 23 + k as u64, |b| 0x28 + (b % 0x20));
        let row = exec.nvf4_upload(&codes, &scales, 0.37, n, k).expect("row");
        let frag = exec
            .nvf4_upload_frag(&codes, &scales, 0.37, n, k)
            .expect("frag");
        let mut a16 = exec.stream_alloc_bf16(n * k + 64).expect("a16");
        let mut b16 = exec.stream_alloc_bf16(n * k + 64).expect("b16");
        exec.nvf4_dequant_bf16(&row, &mut a16).expect("row decode");
        exec.nvf4_dequant_bf16(&frag, &mut b16)
            .expect("frag decode");
        let (a, b) = (
            exec.stream.clone_dtoh(&a16).unwrap(),
            exec.stream.clone_dtoh(&b16).unwrap(),
        );
        let d = a[..n * k]
            .iter()
            .zip(&b[..n * k])
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(d, 0, "{n}x{k}: {d} decoded weights differ between layouts");
        for r in [2usize, 8, 16, 32, 48, 64, 96, 128, 200] {
            let x = det(r * k, (n + r) as u64);
            let d_x = exec.to_device(&x).expect("x");
            let mut ya = exec.alloc(r * n).expect("ya");
            let mut yb = exec.alloc(r * n).expect("yb");
            exec.nvf4_gemm_tc(&row, &d_x, &mut ya, None, r)
                .expect("row tile");
            exec.nvf4_gemm_tc(&frag, &d_x, &mut yb, None, r)
                .expect("frag tile");
            let (a, b) = (exec.to_host(&ya).unwrap(), exec.to_host(&yb).unwrap());
            let e = rel_err(&b, &a);
            assert!(
                e < 1e-5,
                "{n}x{k} r={r}: fragment tile rel {e:.3e} off the row tile"
            );
            // slot 1107 over the bf16 copy of the same rows: the f32 entry's
            // bits exactly where both elect the same arm (to 32 rows - the
            // same rounding, one stage earlier); past 32 rows it takes the
            // 64 / 128-column split arms, whose partials fold in another
            // order - the split class's bound
            if exec.has_nvf4_gemm_tc16() {
                let mut x16 = exec.stream_alloc_bf16(r * k).expect("x16");
                exec.convert_f32_bf16(&d_x, &mut x16, r * k)
                    .expect("x16 stage");
                exec.nvf4_gemm_tc16(&frag, &x16, &mut ya, r)
                    .expect("bf16 tile");
                let c = exec.to_host(&ya).unwrap();
                if r <= 32 {
                    let d = b
                        .iter()
                        .zip(&c)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(d, 0, "{n}x{k} r={r}: {d} bf16-activation outputs differ");
                } else {
                    let e = rel_err(&c, &b);
                    assert!(e < 1e-5, "{n}x{k} r={r}: bf16-activation tile rel {e:.3e}");
                }
            }
        }
    }
}

/// `MUSE_W4A16_BENCH=1`: the W4A16 classes' time at verify widths on Muse
/// Glimmer 1.5's attention / head shapes - the multi-row GEMV twin (one
/// weight pass per 16 rows) against the tensor-core tile.
#[test]
fn w4a16_verify_width_bench() {
    if std::env::var_os("MUSE_W4A16_BENCH").is_none() {
        return;
    }
    let Some(exec) = common::gpu() else { return };
    let time = |f: &mut dyn FnMut()| {
        f();
        exec.stream.synchronize().unwrap();
        let mut v: Vec<f64> = (0..15)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                exec.stream.synchronize().unwrap();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[7]
    };
    for (n, k) in [
        (4096usize, 6656usize),
        (256, 6656),
        (6656, 4096),
        (19968, 6656),
        (202048, 6656),
    ] {
        let codes = bytes(n * k / 2, 11, |b| b);
        let scales = bytes(n * k / 16, 13, |b| 0x28 + (b % 0x20));
        // enough copies to rotate past the 24 MB L2 (cold, as in serving)
        let nc = (200usize << 20).div_ceil(n * k * 9 / 16).max(2);
        let planes: Vec<_> = (0..nc)
            .map(|_| {
                exec.nvf4_upload(&codes, &scales, 0.37, n, k)
                    .expect("plane")
            })
            .collect();
        let frags: Vec<_> = (0..nc)
            .map(|_| {
                exec.nvf4_upload_frag(&codes, &scales, 0.37, n, k)
                    .expect("frag plane")
            })
            .collect();
        let turn = std::cell::Cell::new(0usize);
        let next = || {
            turn.set(turn.get() + 1);
            &planes[turn.get() % nc]
        };
        let next_f = || {
            turn.set(turn.get() + 1);
            &frags[turn.get() % nc]
        };
        for r in [1usize, 2, 8, 9, 16, 17, 24, 32, 48, 64, 128] {
            let d_x = exec.to_device(&det(r * k, 3)).expect("x");
            let mut d_y = exec.alloc(r * n).expect("y");
            let mr = time(&mut || {
                exec.nvf4_gemv_batch(next(), &d_x, &mut d_y, None, r)
                    .unwrap()
            });
            let tc = if r >= 2 {
                time(&mut || exec.nvf4_gemm_tc(next(), &d_x, &mut d_y, None, r).unwrap())
            } else {
                f64::NAN
            };
            let fmr = time(&mut || {
                exec.nvf4_gemv_batch(next_f(), &d_x, &mut d_y, None, r)
                    .unwrap()
            });
            let ftc = time(&mut || {
                exec.nvf4_gemm_tc(next_f(), &d_x, &mut d_y, None, r)
                    .unwrap()
            });
            // slot 1107: the same tile over a bf16 copy staged once
            let mut d_x16 = exec.stream_alloc_bf16(r * k).expect("x16");
            exec.convert_f32_bf16(&d_x, &mut d_x16, r * k).unwrap();
            let f16 = if exec.has_nvf4_gemm_tc16() {
                time(&mut || exec.nvf4_gemm_tc16(next_f(), &d_x16, &mut d_y, r).unwrap())
            } else {
                f64::NAN
            };
            // the frag tile's sums against the row-major tile's, bit for bit
            let same = if r >= 2 {
                let mut ya = exec.alloc(r * n).expect("ya");
                exec.nvf4_gemm_tc(&planes[0], &d_x, &mut ya, None, r)
                    .unwrap();
                exec.nvf4_gemm_tc(&frags[0], &d_x, &mut d_y, None, r)
                    .unwrap();
                let (a, b) = (exec.to_host(&ya).unwrap(), exec.to_host(&d_y).unwrap());
                a.iter()
                    .zip(&b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count()
            } else {
                0
            };
            let gb = (n * k) as f64 * 0.5625 / 1e3;
            eprintln!(
                "{n:6}x{k} r={r:3}: row mr {mr:8.1} tc {tc:8.1} | frag mr {fmr:8.1} tc {ftc:8.1} x16 {f16:8.1} us ({:5.0} GB/s best) diff {same}",
                gb / mr.min(tc).min(fmr).min(ftc).min(f16)
            );
        }
    }
}

/// `MUSE_W4A16_PF_BENCH=1`: Muse's W4A16 attention planes at prompt widths -
/// the prefill route (the plane decoded to bf16, slot 1106, under the bf16
/// tile, slot 1101) against the fragment tile over staged bf16 activations
/// (slot 1107), which decodes in its k loop.
#[test]
fn w4a16_prefill_width_bench() {
    if std::env::var_os("MUSE_W4A16_PF_BENCH").is_none() {
        return;
    }
    let Some(exec) = common::gpu() else { return };
    let time = |f: &mut dyn FnMut()| {
        f();
        exec.stream.synchronize().unwrap();
        let mut v: Vec<f64> = (0..7)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                exec.stream.synchronize().unwrap();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[3]
    };
    for (n, k) in [(4096usize, 6656usize), (6656, 4096), (256, 6656)] {
        let codes = bytes(n * k / 2, 11, |b| b);
        let scales = bytes(n * k / 16, 13, |b| 0x28 + (b % 0x20));
        let nc = 4;
        let frags: Vec<_> = (0..nc)
            .map(|_| {
                exec.nvf4_upload_frag(&codes, &scales, 0.37, n, k)
                    .expect("frag plane")
            })
            .collect();
        let mut w16 = exec.stream_alloc_bf16(n * k).expect("w16");
        let turn = std::cell::Cell::new(0usize);
        let next = || {
            turn.set(turn.get() + 1);
            &frags[turn.get() % nc]
        };
        for r in [512usize, 1024, 2048, 4096, 8192] {
            let d_x = exec.to_device(&det(r * k, 3)).expect("x");
            let mut x16 = exec.stream_alloc_bf16(r * k).expect("x16");
            exec.convert_f32_bf16(&d_x, &mut x16, r * k).unwrap();
            let mut d_y = exec.alloc(r * n).expect("y");
            let pf = time(&mut || {
                let p = next();
                exec.nvf4_dequant_bf16(p, &mut w16).unwrap();
                exec.bf16_gemm_pf_sc(&w16, (k, n), p.scale2, &x16, &mut d_y, r)
                    .unwrap();
            });
            let tc = time(&mut || exec.nvf4_gemm_tc16(next(), &x16, &mut d_y, r).unwrap());
            let tf = 2.0 * (n * k * r) as f64 / 1e6;
            eprintln!(
                "{n:5}x{k} r={r:5}: prefill route {pf:9.1} us ({:5.1} TF/s) | fragment tile {tc:9.1} us ({:5.1} TF/s)",
                tf / pf,
                tf / tc
            );
        }
    }
}
