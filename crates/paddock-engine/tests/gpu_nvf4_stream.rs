//! The dense NVFP4 and B8 planes of a decode walk off a stream of their words
//! (slots 1184, 1185 and 1186) against the kernel they stand in for, the B8
//! ones against the host's sums. It is a class of its own - its products are
//! the tensor cores' over f16 rows, their sums in f32 - so either is a
//! reference to a tolerance. What has to hold bit for bit is inside the class:
//! a row's values whatever rows run beside it (a decode tick's row is a verify
//! row's), whatever planes share its launch and however many SMs it has.
//!
//! Gated on: CUDA device + a pack that elects the kernel there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use paddock_engine::gpu::{
    B8Plane, GpuExecutor, Nvf4Plane, PlaneWords, StreamPlane, StreamRooms, b8_to_bf16,
};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..len).map(|_| lcg(&mut s) as u8).collect()
}

/// Rows with a few elements far above the rest, as a hidden state's are.
fn rows(seed: u64, n: usize, width: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n * width)
        .map(|i| {
            let v = (lcg(&mut s) as f32 / (1u64 << 30) as f32) - 1.0;
            if i % 1777 == 0 { v * 400.0 } else { v }
        })
        .collect()
}

fn plane(e: &GpuExecutor, seed: u64, out: usize, k: usize, scale2: f32) -> Nvf4Plane {
    // scales over a few binades, as a quantized plane's blocks carry
    let scales: Vec<u8> = bytes(seed + 1, out * k / 16)
        .iter()
        .map(|b| 0x28 + (b % 0x20))
        .collect();
    e.nvf4_upload(&bytes(seed, out * k / 2), &scales, scale2, out, k)
        .unwrap()
}

/// A B8 plane and its numbers: integers over the whole range, mostly small,
/// and exponents over a few binades with the ends of their range among them.
fn plane8(e: &GpuExecutor, seed: u64, out: usize, k: usize, scale2: f32) -> (B8Plane, Vec<f32>) {
    let codes: Vec<u8> = bytes(seed, out * k)
        .iter()
        .enumerate()
        .map(|(i, &b)| match i % 61 {
            7 => b.max(1),
            _ => 96 + b % 65,
        })
        .collect();
    let exps: Vec<u8> = bytes(seed + 1, out * k / 32)
        .iter()
        .enumerate()
        .map(|(i, b)| match i % 401 {
            5 => 1,
            300 => 20,
            _ => 10 + b % 6,
        })
        .collect();
    let w = b8_to_bf16(&codes, &exps, scale2)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes(*c).to_f32())
        .collect();
    (e.b8_upload(&codes, &exps, scale2, out, k).unwrap(), w)
}

/// `n` rows through a launch over `planes`, each read to its first rows.
fn streamed(
    e: &GpuExecutor,
    rooms: &mut StreamRooms,
    planes: &[(PlaneWords<'_>, usize)],
    x: &[f32],
    n: usize,
) -> Vec<Vec<f32>> {
    let x = e.to_device(x).unwrap();
    let mut ys: Vec<CudaSlice<f32>> = planes
        .iter()
        .map(|(_, rows)| e.to_device(&vec![f32::NAN; n * rows]).unwrap())
        .collect();
    let mut list: Vec<StreamPlane<'_>> = planes
        .iter()
        .zip(&mut ys)
        .map(|(&(plane, rows), y)| StreamPlane { plane, rows, y })
        .collect();
    e.nvf4_gemm_stream(&mut list, &x, n, rooms).unwrap();
    ys.iter().map(|y| e.to_host(y).unwrap()).collect()
}

/// Why a stream took no plane: a pack without slots 1184 - 1186 is missing
/// them; one with them is on a device that does not elect the launch.
fn declined(e: &GpuExecutor) {
    let in_pack = e.kernels().is_ok_and(|k| {
        k.nvf4_gemm_stream.is_some()
            && k.nvf4_gemm_stream_takes.is_some()
            && k.nvf4_gemm_stream_room.is_some()
    });
    if in_pack {
        common::gb10_only(e, "the streamed dense planes (slot 1185)");
    } else {
        common::missing(
            "pack has no streamed dense planes (slots 1184 - 1186; rebuild packs/cuda)",
        );
    }
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// `got` against a reference, to the class's tolerance.
fn near(got: &[f32], want: &[f64], what: &str) {
    let rms = (want.iter().map(|v| v.powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    let off = got
        .iter()
        .zip(want)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0.0, f64::max);
    assert!(
        got.iter().all(|v| v.is_finite()) && off < 5e-3 * rms,
        "{what}: {off:.1e} off, rms {rms:.1e}"
    );
}

/// The rows of the checks here.
const N: usize = 70;

/// `full`, the `[N, out]` of `x` through the `[out, k]` plane `p`, row by row
/// whatever is beside a row - at every tile, past a launch's rows - with the
/// plane's first rows alone, and on a share of the SMs.
fn alone(
    e: &GpuExecutor,
    rooms: &mut StreamRooms,
    p: PlaneWords<'_>,
    (out, k): (usize, usize),
    x: &[f32],
    full: &[f32],
    name: &str,
) {
    for (r0, n) in [
        (0, 1),
        (69, 1),
        (5, 2),
        (1, 7),
        (9, 16),
        (20, 17),
        (30, 32),
        (3, 33),
        (2, 41),
        (11, 56),
        (6, 64),
    ] {
        let got = streamed(e, rooms, &[(p, out)], &x[r0 * k..(r0 + n) * k], n).remove(0);
        assert!(
            same(&got, &full[r0 * out..(r0 + n) * out]),
            "{name}: rows {r0}..{} alone are not the {N}-row walk's",
            r0 + n
        );
    }
    // (a launch takes no fewer than 512 of them)
    let first = (out / 2).max(512);
    let got = streamed(e, rooms, &[(p, first)], &x[..5 * k], 5).remove(0);
    for r in 0..5 {
        assert!(
            same(&got[r * first..][..first], &full[r * out..][..first]),
            "{name}: its first {first} rows are not the plane's (row {r})"
        );
    }
    // the share that a walk has beside a prompt's, and less
    for sms in [1, 5, 24] {
        e.lane_share(sms, 0, false).unwrap();
        let got = [N, 9].map(|n| streamed(e, rooms, &[(p, out)], &x[..n * k], n).remove(0));
        e.lane_share(0, 0, false).unwrap();
        assert!(
            got.iter().all(|got| same(got, &full[..got.len()])),
            "{name}: {sms} SMs give other sums"
        );
    }
}

#[test]
fn dense_planes_off_a_stream() {
    let Some(e) = common::gpu() else { return };
    // the linear attention's q | k | v and z, an output projection of 4096
    let (qkv, z) = (
        plane(&e, 1, 8192, 2048, 1.0 / 64.0),
        plane(&e, 3, 4096, 2048, 1.0 / 32.0),
    );
    let o = plane(&e, 5, 2048, 4096, 1.0 / 64.0);
    if !e.gemm_stream_takes(qkv.in_dim, qkv.out_dim) {
        declined(&e);
        return;
    }
    assert!(
        e.nvf4_gemm_stream_takes(z.words().unwrap())
            && e.nvf4_gemm_stream_takes(o.words().unwrap())
    );
    // a hyper-connection's 256-wide plane is a launch's latency, no stream,
    // and so are the linear attention's 64 gates; K comes in one, two or four
    // parts of 1024, or half of one, and a plane's rows in tiles
    for (k, out) in [(256, 8192), (2048, 64), (2048, 1000)] {
        assert!(!e.gemm_stream_takes(k, out), "[{out}, {k}]");
    }
    for k in [0, 768, 1280, 1536, 1792, 3072, 5120, 8192] {
        assert!(!e.gemm_stream_takes(k, 2048), "rows of {k}");
    }
    let mut rooms = e.stream_rooms().unwrap();

    // a shared expert's two, attention's keys
    let (down, keys) = (
        plane(&e, 7, 2048, 512, 1.0 / 32.0),
        plane(&e, 9, 512, 2048, 1.0 / 64.0),
    );
    for (p, name) in [
        (&qkv, "q|k|v"),
        (&z, "z"),
        (&o, "o"),
        (&down, "shared down"),
        (&keys, "keys"),
    ] {
        let (w, out) = (p.in_dim, p.out_dim);
        let x = rows(11, N, w);
        let words = p.words().unwrap();
        let full = streamed(&e, &mut rooms, &[(words, out)], &x, N).remove(0);

        // against the kernel it stands in for
        let mut y = e.alloc(N * out).unwrap();
        e.nvf4_gemv_batch(p, &e.to_device(&x).unwrap(), &mut y, None, N)
            .unwrap();
        let want = e.to_host(&y).unwrap();
        for r in 0..N {
            let want: Vec<f64> = want[r * out..][..out].iter().map(|&v| v.into()).collect();
            near(&full[r * out..][..out], &want, &format!("{name} row {r}"));
        }
        alone(&e, &mut rooms, words, (out, w), &x, &full, name);
    }

    // two planes over the same rows in one launch
    let x = rows(13, 9, 2048);
    let (qkv, z) = ((qkv.words().unwrap(), 8192), (z.words().unwrap(), 4096));
    let both = streamed(&e, &mut rooms, &[qkv, z], &x, 9);
    let alone = [
        streamed(&e, &mut rooms, &[qkv], &x, 9).remove(0),
        streamed(&e, &mut rooms, &[z], &x, 9).remove(0),
    ];
    assert!(
        same(&both[0], &alone[0]) && same(&both[1], &alone[1]),
        "two planes in a launch are not the two alone"
    );
}

/// The same of B8 planes, against the host's sums.
#[test]
fn b8_planes_off_a_stream() {
    let Some(e) = common::gpu() else { return };
    if !e.gemm_stream_takes(2048, 8192) {
        declined(&e);
        return;
    }
    let mut rooms = e.stream_rooms().unwrap();
    for (i, (out, k)) in [(8192, 2048), (2048, 4096), (1056, 2048), (2048, 512)]
        .into_iter()
        .enumerate()
    {
        let name = format!("[{out}, {k}]");
        let (p, w) = plane8(&e, 50 + 2 * i as u64, out, k, 1.0 / 1024.0);
        let x = rows(17, N, k);
        let full = streamed(&e, &mut rooms, &[(p.words(), out)], &x, N).remove(0);
        for r in [0, 13, N - 1] {
            let x = &x[r * k..][..k];
            for (o, (w, got)) in w.chunks_exact(k).zip(&full[r * out..]).enumerate() {
                // the sum and the size of its terms: the rows' eleven bits
                // cost a share of that
                let (mut want, mut terms) = (0.0, 0.0);
                for (w, x) in w.iter().zip(x) {
                    let t = f64::from(*w) * f64::from(*x);
                    want += t;
                    terms += t * t;
                }
                let (off, terms) = ((f64::from(*got) - want).abs(), terms.sqrt());
                assert!(
                    off < 1e-3 * terms,
                    "{name} row {r} output {o}: {off:.1e} off, its terms {terms:.1e}"
                );
            }
        }
        alone(&e, &mut rooms, p.words(), (out, k), &x, &full, &name);
    }
}

/// Launch on launch with nothing between them, each starting while the one
/// before it runs, a plane's rows the next one's x: the bits of a launch at a
/// time.
#[test]
fn a_run_of_streamed_planes() {
    let Some(e) = common::gpu() else { return };
    if !e.gemm_stream_takes(2048, 2048) {
        declined(&e);
        return;
    }
    // of both formats (scales that keep a row's size over the run)
    let four = [20, 24].map(|seed| plane(&e, seed, 2048, 2048, 1.0 / 224.0));
    let (eight, _) = plane8(&e, 22, 2048, 2048, 1.0 / 2048.0);
    let planes = [
        four[0].words().unwrap(),
        eight.words(),
        four[1].words().unwrap(),
    ];
    let mut rooms = e.stream_rooms().unwrap();
    let n = 4;
    let x = rows(31, n, 2048);
    let mut run = |wait: bool| {
        let mut at = [e.to_device(&x).unwrap(), e.alloc(n * 2048).unwrap()];
        for i in 0..60 {
            let [a, b] = &mut at;
            let (x, y) = if i % 2 == 0 { (a, b) } else { (b, a) };
            let mut one = [StreamPlane {
                plane: planes[i % 3],
                rows: 2048,
                y,
            }];
            e.nvf4_gemm_stream(&mut one, x, n, &mut rooms).unwrap();
            if wait {
                e.synchronize().unwrap();
            }
        }
        e.to_host(&at[0]).unwrap()
    };
    let alone = run(true);
    assert!(alone.iter().all(|v| v.is_finite()) && alone.iter().any(|v| *v != 0.0));
    for _ in 0..8 {
        assert!(
            same(&run(false), &alone),
            "sixty planes in a row are not the sixty one by one"
        );
    }
}
