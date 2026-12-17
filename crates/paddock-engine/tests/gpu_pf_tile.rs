//! The dense planes of a prompt walk in s8 on both sides (slots 1241 - 1244)
//! against their own sums on the host: the codes are integers, so every value
//! has one right answer, bit for bit. Inside the class a row's values hold
//! whatever rows lie beside it, and a plane's whatever planes share its launch
//! and however few tiles a block of it takes (`lane_share`, beside a decode
//! lane).
//!
//! Gated on: CUDA device + a pack that elects the kernel there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;
use paddock_engine::gpu::{GpuExecutor, S8Land, S8Plane, S8Rows, s8_top};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

/// Bell-shaped halves, every 1777th far above the rest, 128 columns of a row
/// of one size and the next of another.
fn halves(seed: u64, len: usize, sd: f32) -> Vec<f16> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    let mut unit = || lcg(&mut s) as f32 / (1u64 << 31) as f32;
    (0..len)
        .map(|i| {
            let size = sd * 2f32.powi(-((i / 128 * 7 % 11) as i32));
            let v = (unit() + unit() + unit() + unit() - 2.0) * 1.7 * size;
            f16::from_f32(if i % 1777 == 5 { v * 40.0 } else { v })
        })
        .collect()
}

fn rms(v: impl Iterator<Item = f64>) -> f64 {
    let (n, s) = v.fold((0usize, 0f64), |(n, s), v| (n + 1, s + v * v));
    (s / n as f64).sqrt()
}

/// The device, where it reads planes over each of `widths` so.
fn gpu(widths: &[usize]) -> Option<GpuExecutor> {
    let e = common::gpu()?;
    if widths.iter().any(|&k| e.pf_tile_seg(k).is_none()) {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the tiles
        let in_pack = e.kernels().is_ok_and(|k| {
            k.pf_tile.is_some()
                && k.pf_tile_seg.is_some()
                && k.f16_to_s8_rows.is_some()
                && k.f16_to_s8_plane.is_some()
        });
        if in_pack {
            common::gb10_only(&e, "the prompt tiles in s8 (slot 1242)");
        } else {
            common::missing(
                "pack has no prompt tiles in s8 (slots 1241 - 1244; rebuild packs/cuda)",
            );
        }
        return None;
    }
    Some(e)
}

fn plane(e: &GpuExecutor, seed: u64, (out, k): (usize, usize)) -> S8Plane {
    let w = e.f16_to_device(&halves(seed, out * k, 0.02)).unwrap();
    e.f16_to_s8_plane(&w, (out, k)).unwrap()
}

/// `x` `[n, k]` in s8, each row under its own top.
fn rows(e: &GpuExecutor, x: &[f16], (n, k): (usize, usize)) -> S8Rows {
    let mut x8 = e.s8_rows(n, k).unwrap();
    e.f16_to_s8_rows(&e.f16_to_device(x).unwrap(), &mut x8, n, k, None)
        .unwrap();
    x8
}

/// One plane over `n` rows, in f32.
fn wide(e: &GpuExecutor, p: &S8Plane, x: &S8Rows, n: usize) -> Vec<f32> {
    let mut y = e.alloc(n * p.stride()).unwrap();
    e.pf_tile(x, [S8Land::F32(p, &mut y)], n).unwrap();
    e.to_host(&y).unwrap()
}

#[test]
fn a_value_is_the_sum_of_its_codes() {
    let Some(e) = gpu(&[256, 512, 1024, 2048, 4096]) else {
        return;
    };
    assert_eq!(e.pf_tile_seg(2000), None);
    assert_eq!(e.pf_tile_seg(4096 + 256), None);
    // (planes of 256 and 512 columns: a tile has fewer chunks than its runs,
    // and what the next tile has no stretch for is landed apart). The last
    // number is the shape's floor in dB, three under where the class lies on
    // these halves. Where it lies is the data's doing, a far value in a row
    // that is read here, and not the kernel's: its sums are held to their
    // bits before the floor is asked.
    for (i, (out, k, n, floor)) in [
        (8192, 2048, 1000, 30.0),
        (2048, 4096, 513, 40.0),
        (1024, 1024, 4096, 49.0),
        (1024, 256, 1000, 38.0),
        (2048, 512, 600, 23.0),
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("[{out}, {k}]");
        let seg = e.pf_tile_seg(k).unwrap();
        let w = halves(3 + i as u64, out * k, 0.02);
        let p = e
            .f16_to_s8_plane(&e.f16_to_device(&w).unwrap(), (out, k))
            .unwrap();
        let (wc, ws) = (
            e.to_host_i8(&p.codes).unwrap(),
            e.to_host(&p.scale).unwrap(),
        );
        for ((row, c), s) in w.chunks_exact(k).zip(wc.chunks_exact(k)).zip(&ws) {
            assert_eq!(c.iter().map(|c| c.unsigned_abs()).max(), Some(127));
            for (v, c) in row.iter().zip(c) {
                assert!((v.to_f32() - f32::from(*c) * s).abs() <= 0.501 * s);
            }
        }

        let x = halves(70 + i as u64, n * k, 1.0);
        let x8 = rows(&e, &x, (n, k));
        let (xc, units) = (
            e.to_host_i8(&x8.codes).unwrap(),
            e.to_host_i8(&x8.units).unwrap(),
        );
        let unit = |r: usize, g: usize| i32::from(units[g * n.next_multiple_of(16) + r]);
        // a stretch's unit is the least that holds it, but for the room the
        // row's sums need
        let room = if k <= 2048 { 6 } else { 5 };
        let own = |v: &[f16]| s8_top(v.iter().fold(0f32, |m, v| m.max(v.to_f32().abs())));
        for (r, (row, c)) in x.chunks_exact(k).zip(xc.chunks_exact(k)).enumerate() {
            let top = row.chunks_exact(seg).map(own).max().unwrap();
            for (g, (v, c)) in row.chunks_exact(seg).zip(c.chunks_exact(seg)).enumerate() {
                let u = unit(r, g);
                assert_eq!(u, own(v).max(top - room), "{name}: row {r}, stretch {g}");
                let s = 2f32.powi(u);
                for (v, c) in v.iter().zip(c) {
                    assert!((v.to_f32() - f32::from(*c) * s).abs() <= 0.5 * s);
                }
            }
        }

        // ...of the row's top, or of one known ahead
        let ahead = own(&x) + 1;
        let mut under = e.s8_rows(n, k).unwrap();
        let x16 = e.f16_to_device(&x).unwrap();
        e.f16_to_s8_rows(&x16, &mut under, n, k, Some(ahead))
            .unwrap();
        let held = e.to_host_i8(&under.units).unwrap();
        for (r, row) in x.chunks_exact(k).enumerate() {
            for (g, v) in row.chunks_exact(seg).enumerate() {
                let u = i32::from(held[g * n.next_multiple_of(16) + r]);
                assert_eq!(u, own(v).max(ahead - room), "{name}: row {r}, stretch {g}");
            }
        }

        // a value is the sum of its products in 32 bits, shifted into the next
        // stretch's unit between two, over the two scales
        let full = wide(&e, &p, &x8, n);
        let (mut off, mut exact) = (Vec::new(), Vec::new());
        for r in (0..n).step_by(n / 24) {
            for o in (r % 7..out).step_by(61) {
                let (wr, xr) = (&wc[o * k..(o + 1) * k], &xc[r * k..(r + 1) * k]);
                let mut sum = 0i64;
                for (g, (w, x)) in wr.chunks_exact(seg).zip(xr.chunks_exact(seg)).enumerate() {
                    if g > 0 {
                        let by = unit(r, g - 1) - unit(r, g);
                        sum = if by >= 0 { sum << by } else { sum >> -by };
                    }
                    let products = w.iter().zip(x).map(|(w, x)| i32::from(*w) * i32::from(*x));
                    sum += i64::from(products.sum::<i32>());
                    let held = i64::from(sum as i32);
                    assert_eq!(sum, held, "{name}: [{r}, {o}] past 32 bits");
                }
                let want = sum as i32 as f32 * (ws[o] * 2f32.powi(unit(r, k / seg - 1)));
                let got = full[r * out + o];
                let (a, b) = (got.to_bits(), want.to_bits());
                assert_eq!(a, b, "{name}: [{r}, {o}] is {got} for {want}");
                let products = w[o * k..(o + 1) * k].iter().zip(&x[r * k..]);
                let true_sum: f64 = products.map(|(w, x)| w.to_f64() * x.to_f64()).sum();
                exact.push(true_sum);
                off.push(f64::from(got) - true_sum);
            }
        }
        let db = 20.0 * (rms(exact.into_iter()) / rms(off.into_iter())).log10();
        println!("{name} over {n} rows: {db:.1} dB under the halves' products");
        assert!(
            db > floor,
            "{name}: {db:.1} dB under the halves' products, its floor is {floor}"
        );

        // landed in halves: each value rounded
        let mut h = e.alloc_f16(n * out).unwrap();
        e.pf_tile(&x8, [S8Land::F16(&p, &mut h)], n).unwrap();
        let h = e.to_host_f16_len(&h, n * out).unwrap();
        let rounded = |(h, v): (&f16, &f32)| h.to_bits() == f16::from_f32(*v).to_bits();
        assert!(h.iter().zip(&full).all(rounded), "{name}: not rounded");

        // a row's bits, whatever tile it lies in and whatever lies beside it
        for (r0, m) in [(0usize, 1usize), (5, 130), (n - 77, 77)] {
            let part = rows(&e, &x[r0 * k..(r0 + m) * k], (m, k));
            let got = wide(&e, &p, &part, m);
            let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
            assert!(
                got.iter().zip(&full[r0 * out..]).all(same),
                "{name}: rows {r0}..{} alone are not the {n}-row walk's",
                r0 + m
            );
        }
    }
}

/// A row that holds a value which is no number lands none, wherever the value
/// stands in it, and the rows beside it land what they did: whoever looks for
/// such rows behind a walk finds them, as behind products of halves.
#[test]
fn a_row_that_is_no_number_stays_none() {
    let Some(e) = gpu(&[2048, 4096]) else { return };
    let (out, n) = (1024usize, 200usize);
    for k in [2048usize, 4096] {
        let p = plane(&e, 5, (out, k));
        let x = halves(6, n * k, 1.0);
        let want = wide(&e, &p, &rows(&e, &x, (n, k)), n);
        let bad = [
            (3, 0, f16::NAN),
            (70, k / 2, f16::NEG_INFINITY),
            (131, k - 1, f16::INFINITY),
        ];
        let mut x = x;
        for (r, at, v) in bad {
            x[r * k + at] = v;
        }
        let got = wide(&e, &p, &rows(&e, &x, (n, k)), n);
        for (r, (got, want)) in got
            .chunks_exact(out)
            .zip(want.chunks_exact(out))
            .enumerate()
        {
            if bad.iter().any(|b| b.0 == r) {
                assert!(got.iter().all(|v| !v.is_finite()), "k {k}: row {r}");
            } else {
                let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
                assert!(got.iter().zip(want).all(same), "k {k}: row {r}");
            }
        }
    }
}

/// Two planes of one shape, the first one's gate over the second: `silu(g) * u`
/// of the values each lands alone, rounded to halves, whatever rows share a
/// tile.
#[test]
fn a_gate_over_a_second_plane() {
    let Some(e) = gpu(&[256, 512, 1024, 2048]) else {
        return;
    };
    for (i, (out, k, n)) in [
        (512usize, 2048usize, 1000usize),
        (768, 1024, 4096),
        (512, 256, 1000),
        (768, 512, 600),
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("2 x [{out}, {k}]");
        let [gate, up] = [5, 6].map(|seed| plane(&e, seed + 10 * i as u64, (out, k)));
        let x = halves(90 + i as u64, n * k, 1.0);
        let x8 = rows(&e, &x, (n, k));
        let [g, u] = [&gate, &up].map(|p| wide(&e, p, &x8, n));
        let gated = |x8: &S8Rows, m: usize| {
            let mut y = e.alloc_f16(m * out).unwrap();
            e.pf_tile(x8, [S8Land::Gated(&gate, &up, &mut y)], m)
                .unwrap();
            e.to_host_f16_len(&y, m * out).unwrap()
        };
        let full = gated(&x8, n);
        for (j, ((h, g), u)) in full.iter().zip(&g).zip(&u).enumerate() {
            let want = f64::from(*g) / (1.0 + (-f64::from(*g)).exp()) * f64::from(*u);
            // half a step of the value's binade, and the f32 arithmetic's own
            let step = 2f64.powi(want.abs().max(2f64.powi(-14)).log2().floor() as i32 - 10);
            assert!(
                (h.to_f64() - want).abs() <= 0.5 * step + 1e-6 * want.abs(),
                "{name}: [{}, {}] is {h} for {want}",
                j / out,
                j % out
            );
        }
        for (r0, m) in [(0usize, 1usize), (5, 130), (n - 77, 77)] {
            let part = gated(&rows(&e, &x[r0 * k..(r0 + m) * k], (m, k)), m);
            let same = |(a, b): (&f16, &f16)| a.to_bits() == b.to_bits();
            assert!(
                part.iter().zip(&full[r0 * out..]).all(same),
                "{name}: rows {r0}..{} alone are not the {n}-row walk's",
                r0 + m
            );
        }
    }
}

/// How a plane lands in a launch.
#[derive(Clone, Copy, Debug)]
enum Land {
    F32,
    F16,
    /// over the plane behind it
    Gated,
}

/// What no launch writes.
const NOBODY: f32 = 77.25;

/// `planes` in one launch over `n` rows: the bits of each one's, and nothing
/// behind its last. (What pads a row is undefined, and left out.)
fn together(
    e: &GpuExecutor,
    x8: &S8Rows,
    planes: &[(Land, &[S8Plane])],
    n: usize,
) -> Vec<Vec<u32>> {
    let len = |p: &[S8Plane]| (n + 1) * p[0].stride();
    let mut f32s: Vec<_> = planes
        .iter()
        .map(|(_, p)| e.to_device(&vec![NOBODY; len(p)]).unwrap())
        .collect();
    let mut f16s: Vec<_> = planes
        .iter()
        .map(|(_, p)| {
            e.f16_to_device(&vec![f16::from_f32(NOBODY); len(p)])
                .unwrap()
        })
        .collect();
    let lands = planes.iter().zip(&mut f32s).zip(&mut f16s);
    let lands = lands.map(|(((land, p), y32), y16)| match land {
        Land::F32 => S8Land::F32(&p[0], y32),
        Land::F16 => S8Land::F16(&p[0], y16),
        Land::Gated => S8Land::Gated(&p[0], &p[1], y16),
    });
    e.pf_tile(x8, lands, n).unwrap();
    let got = planes.iter().zip(&f32s).zip(&f16s);
    got.map(|(((land, p), y32), y16)| {
        let all: Vec<f32> = match land {
            Land::F32 => e.to_host(y32).unwrap(),
            _ => {
                let y = e.to_host_f16_len(y16, len(p)).unwrap();
                y.into_iter().map(f16::to_f32).collect()
            }
        };
        let (y, behind) = all.split_at(n * p[0].stride());
        let name = format!("{land:?} [{}] over {n} rows", p[0].out_dim);
        assert!(behind.iter().all(|v| *v == NOBODY), "{name}: one row more");
        y.chunks_exact(p[0].stride())
            .flat_map(|row| row[..p[0].out_dim].iter().map(|v| v.to_bits()))
            .collect()
    })
    .collect()
}

/// A layer's planes over the same rows in one launch leave what a launch each
/// does: the linear attention's, an attention layer's keys, values and index,
/// the shared expert's beside the router, and a third of any few rows alone.
#[test]
fn planes_that_share_a_launch() {
    let Some(e) = gpu(&[2048]) else { return };
    let k = 2048usize;
    let p = |seed: u64, outs: &[usize]| -> Vec<S8Plane> {
        let planes = outs.iter().zip(seed..);
        planes.map(|(&out, s)| plane(&e, s, (out, k))).collect()
    };
    for (i, set) in [
        vec![
            (Land::F16, p(21, &[4096])),
            (Land::F16, p(22, &[8192])),
            (Land::F32, p(23, &[64])),
        ],
        vec![
            (Land::F32, p(31, &[512])),
            (Land::F32, p(32, &[512])),
            (Land::F32, p(33, &[640])),
        ],
        vec![
            (Land::Gated, p(41, &[512, 512])),
            (Land::F32, p(43, &[257])),
        ],
        vec![(Land::F16, p(51, &[2048])), (Land::F32, p(52, &[512]))],
        vec![(Land::F32, p(61, &[3]))],
    ]
    .into_iter()
    .enumerate()
    {
        let set: Vec<(Land, &[S8Plane])> = set.iter().map(|(l, p)| (*l, &p[..])).collect();
        for n in [4096usize, 1000, 257, 16, 1] {
            let x8 = rows(&e, &halves(80 + n as u64, n * k, 1.0), (n, k));
            let alone: Vec<_> = set
                .iter()
                .flat_map(|plane| together(&e, &x8, &[*plane], n))
                .collect();
            for stay in [0usize, 1, 3] {
                e.lane_share(0, stay, false).unwrap();
                let got = together(&e, &x8, &set, n);
                e.lane_share(0, 0, false).unwrap();
                for (j, (got, alone)) in got.iter().zip(&alone).enumerate() {
                    assert!(
                        got == alone,
                        "set {i}, plane {j}: {n} rows, {stay} tiles a block"
                    );
                }
            }
        }
    }
}

/// A plane of any few rows lands what it would with zeros behind them.
#[test]
fn a_plane_is_filled_to_whole_tiles() {
    let Some(e) = gpu(&[2048]) else { return };
    let (k, n) = (2048usize, 130usize);
    let x8 = rows(&e, &halves(71, n * k, 1.0), (n, k));
    for few in [1usize, 64, 257, 640] {
        let w = halves(72, few * k, 0.02);
        let p = |out: usize| {
            let mut w = w.clone();
            w.resize(out * k, f16::ZERO);
            e.f16_to_s8_plane(&e.f16_to_device(&w).unwrap(), (out, k))
                .unwrap()
        };
        let (narrow, whole) = (p(few), p(few.next_multiple_of(256)));
        assert_eq!(narrow.scale.len(), whole.scale.len());
        let (got, want) = (wide(&e, &narrow, &x8, n), wide(&e, &whole, &x8, n));
        let rows = got
            .chunks_exact(narrow.stride())
            .zip(want.chunks_exact(whole.stride()));
        for (r, (got, want)) in rows.enumerate() {
            let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
            assert!(
                got[..few].iter().zip(want).all(same),
                "{few} rows: token {r}"
            );
        }
    }
}
