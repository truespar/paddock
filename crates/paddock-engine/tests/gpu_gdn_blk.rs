//! The GDN prompt walk in blocks of 16 tokens (slot 1183). A run's rows, state
//! and in-walk cut states are its own bits: the same alone, packed beside
//! others, and walked in spans that meet on a page. And it is the segment
//! walk's recurrence (slot 1078): the two differ by f16 rounding only, on keys
//! drawn at random and on keys that resemble each other, where a chunk's
//! triangular system is far from diagonal.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use paddock_engine::gpu::{GdnBlkPart, GdnRuns, GpuExecutor};
use paddock_kernels::abi::gdn_blk_scratch;

const HV: usize = 16;
const D: usize = 128;
const ST: usize = HV * D * D;
const SLOTS: usize = 4;

fn det(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * scale
        })
        .collect()
}

/// (slot, rows, local cut rows)
const RUNS: [(usize, usize, &[usize]); 4] = [
    (2, 700, &[64, 304, 688]),
    (0, 257, &[256, 257]),
    (3, 1, &[]),
    (1, 47, &[16]),
];

struct Planes {
    n: usize,
    q: Vec<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    gp: CudaSlice<f32>,
}

/// Rows with the records slot 1060 writes: {exp(g), beta, rn_q / sqrt(D), rn_k}.
fn planes(e: &GpuExecutor, alike: bool) -> Planes {
    let n: usize = RUNS.iter().map(|r| r.1).sum();
    let common = det(D, 5, if alike { 6.0 } else { 0.0 });
    let keys = |seed| -> Vec<f32> {
        let own = det(n * HV * D, seed, 2.0);
        own.iter()
            .enumerate()
            .map(|(i, x)| x + common[i % D])
            .collect()
    };
    let (q, k, v) = (keys(31), keys(32), det(n * HV * D, 33, 2.0));
    let norm = |x: &[f32]| 1.0 / x.iter().map(|a| a * a).sum::<f32>().sqrt();
    let r = det(n * HV * 2, 34, 1.0);
    let gp: Vec<f32> = (0..n * HV)
        .flat_map(|i| {
            let row = i * D..(i + 1) * D;
            [
                0.97 + 0.05 * r[2 * i],
                0.6 + 0.7 * r[2 * i + 1],
                norm(&q[row.clone()]) / (D as f32).sqrt(),
                norm(&k[row]),
            ]
        })
        .collect();
    Planes {
        n,
        k: e.to_device(&k).unwrap(),
        v: e.to_device(&v).unwrap(),
        gp: e.to_device(&gp).unwrap(),
        q,
    }
}

fn same(what: &str, a: &[f32], b: &[f32]) {
    let bad = a
        .iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits());
    if let Some(i) = bad {
        panic!("{what}: element {i} parted ({} vs {})", a[i], b[i]);
    }
}

fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut m) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += f64::from(x - y).powi(2);
        m += f64::from(*x).powi(2);
    }
    (d / m).sqrt()
}

#[test]
fn a_run_walks_its_own_bits_and_the_segment_walks_recurrence() {
    // SAFETY: the only test in this binary, before any thread reads it
    unsafe { std::env::set_var("PADDOCK_DN_STATE_F16", "1") };
    let Some(e) = common::gpu() else { return };
    if !e.has_gated_delta_recurrent_blk() || !e.has_q4x_gdn_runs() {
        common::missing("pack has no block GDN walk (slot 1183; rebuild packs/cuda)");
        return;
    }
    let u = |v: Vec<u32>| {
        let mut d = e.alloc_u32(v.len()).unwrap();
        e.upload_u32(&v, &mut d).unwrap();
        d
    };
    let offs: Vec<usize> = RUNS
        .iter()
        .scan(0, |at, r| Some(std::mem::replace(at, *at + r.1)))
        .collect();
    let run_off = u(offs.iter().map(|&o| o as u32).collect());
    let run_len = u(RUNS.iter().map(|r| r.1 as u32).collect());
    let run_slot = u(RUNS.iter().map(|r| r.0 as u32).collect());
    let mut cut_row = vec![u32::MAX; 3 * RUNS.len()];
    let mut cut_blob = vec![0u32; 3 * RUNS.len()];
    let mut cuts = Vec::new();
    for (i, r) in RUNS.iter().enumerate() {
        for (j, &c) in r.2.iter().enumerate() {
            cut_row[3 * i + j] = c as u32;
            cut_blob[3 * i + j] = cuts.len() as u32;
            cuts.push((i, c));
        }
    }
    let (d_cut_row, d_cut_blob) = (u(cut_row), u(cut_blob));
    // f32 words an f16 state takes
    let words = ST / 2;
    let (stride, snap_off) = (words + 4096, 1024);
    let state0 = common::state_plane(&det(SLOTS * ST, 35, 0.02));

    for alike in [false, true] {
        let p = planes(&e, alike);
        let packed = |blk: bool| {
            let mut q = e.to_device(&p.q).unwrap();
            let mut st = e.to_device(&state0).unwrap();
            let mut out = e.to_device(&vec![f32::NAN; p.n * HV * D]).unwrap();
            let mut snap = e
                .to_device(&vec![0f32; cuts.len() * stride + snap_off])
                .unwrap();
            let c = Some((&d_cut_row, &d_cut_blob, &mut snap, stride, snap_off));
            if blk {
                let mut cf = e.alloc(gdn_blk_scratch(p.n, RUNS.len(), HV)).unwrap();
                let runs = GdnRuns::Many {
                    tables: (&run_off, &run_len, &run_slot),
                    runs: RUNS.len(),
                    rows: p.n,
                    longest: 700,
                };
                e.gated_delta_recurrent_blk(
                    (&mut q, &p.k, &p.v, &p.gp),
                    (&mut st, 0),
                    &mut out,
                    runs,
                    HV,
                    c,
                    &mut cf,
                    GdnBlkPart::Both,
                )
                .unwrap();
            } else {
                e.gated_delta_recurrent_seg_gp_runs(
                    (&q, &p.k, &p.v, &p.gp),
                    &mut st,
                    &mut out,
                    (&run_off, &run_len, &run_slot, RUNS.len()),
                    HV,
                    D,
                    c,
                )
                .unwrap();
            }
            [&st, &out, &snap].map(|x| e.to_host(x).unwrap())
        };
        let [st, out, snap] = packed(true);
        // each run on its own, in spans that end at its cuts
        for (i, &(slot, len, _)) in RUNS.iter().enumerate() {
            let mut q = e.to_device(&p.q).unwrap();
            let mut s1 = e.to_device(&state0).unwrap();
            let mut o1 = e.to_device(&vec![f32::NAN; p.n * HV * D]).unwrap();
            let mut cf = e.alloc(gdn_blk_scratch(len, 1, HV)).unwrap();
            let mut from = 0;
            let ends = cuts.iter().enumerate().filter(|(_, c)| c.0 == i);
            let ends = ends.map(|(b, c)| (c.1, Some(b))).chain([(len, None)]);
            for (to, blob) in ends {
                if to > from {
                    let runs = GdnRuns::One {
                        from: offs[i] + from,
                        len: to - from,
                    };
                    e.gated_delta_recurrent_blk(
                        (&mut q, &p.k, &p.v, &p.gp),
                        (&mut s1, slot * ST),
                        &mut o1,
                        runs,
                        HV,
                        None,
                        &mut cf,
                        GdnBlkPart::Both,
                    )
                    .unwrap();
                    from = to;
                }
                if let Some(b) = blob {
                    let now = e.to_host(&s1).unwrap();
                    let at = b * stride + snap_off;
                    let what = format!("run {i}, the state at its cut {to}");
                    same(&what, &snap[at..at + words], &now[slot * words..][..words]);
                }
            }
            let rows = offs[i] * HV * D..(offs[i] + len) * HV * D;
            let o1 = e.to_host(&o1).unwrap();
            same(&format!("run {i}, rows"), &out[rows.clone()], &o1[rows]);
            let s1 = e.to_host(&s1).unwrap();
            let at = slot * words;
            same(
                &format!("run {i}, state"),
                &st[at..at + words],
                &s1[at..at + words],
            );
        }
        let [_, seg, _] = packed(false);
        let far = apart(&seg, &out);
        eprintln!("keys alike {alike}: {far:.2e} from the segment walk's rows");
        assert!(
            far < 1e-3,
            "keys alike {alike}: {far:.2e} from the segment walk"
        );
    }
}
