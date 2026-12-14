//! The GDN segment walk's staged form against the direct one, bit for bit:
//! the single-sequence lane (slot 1061) on a walk long enough to take the
//! staged walk, split in two the way a walk is continued, and the runs lane
//! (slot 1078) with in-walk cuts - state, output rows and stored cut states.
//! `PADDOCK_GDN_SEG_DIRECT=1` puts the launchers on the direct walk; it is
//! the only test in this binary, so the switch flips no other test's walk.
//! Qwen4-35B-A3B's geometry (32 value heads of 128).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

const HV: usize = 32;
const D: usize = 128;
const ST: usize = HV * D * D;
const SLOTS: usize = 3;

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

fn same(what: &str, a: &[f32], b: &[f32]) {
    let bad = a
        .iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits());
    if let Some(i) = bad {
        panic!("{what}: element {i} parted ({} vs {})", a[i], b[i]);
    }
}

fn direct(on: bool) {
    // SAFETY: the only test in this binary; nothing else reads the switch
    // while it flips
    unsafe {
        if on {
            std::env::set_var("PADDOCK_GDN_SEG_DIRECT", "1");
        } else {
            std::env::remove_var("PADDOCK_GDN_SEG_DIRECT");
        }
    }
}

/// (slot, rows, local cut rows)
const RUNS: [(usize, usize, &[usize]); 3] =
    [(2, 700, &[64, 300, 699]), (0, 257, &[100]), (1, 2, &[])];

#[test]
fn staged_segment_walk_is_the_direct_walk() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q4x_gdn_runs() {
        common::missing("pack has no runs GDN lane (slot 1078; rebuild packs/cuda)");
        return;
    }
    let n = 1000usize;
    let q = det(n * HV * D, 31, 2.0);
    let k = det(n * HV * D, 32, 2.0);
    let v = det(n * HV * D, 33, 2.0);
    // {exp(g), beta, rn_q / sqrt(D), rn_k} a (token, head), as slot 1060 writes them
    let gp: Vec<f32> = det(n * HV * 4, 34, 1.0)
        .chunks(4)
        .flat_map(|c| {
            [
                0.95 + 0.09 * c[0],
                0.5 + 0.9 * c[1],
                0.004 * (1.5 + c[2]),
                0.03 * (1.5 + c[3]),
            ]
        })
        .collect();
    let state0 = common::state_plane(&det(SLOTS * ST, 35, 0.02));
    let (dq, dk, dv, dgp) = (
        e.to_device(&q).unwrap(),
        e.to_device(&k).unwrap(),
        e.to_device(&v).unwrap(),
        e.to_device(&gp).unwrap(),
    );

    // one sequence: the whole walk, then the same rows continued at row 300
    let single = |split: bool| {
        let mut st = e.to_device(&state0).unwrap();
        let mut out = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
        let spans: &[(usize, usize)] = if split {
            &[(0, 300), (300, 700)]
        } else {
            &[(0, n)]
        };
        for &(row0, len) in spans {
            e.gated_delta_recurrent_seg_gp_rows(
                &dq, &dk, &dv, &dgp, &mut st, ST, &mut out, row0, len, HV, D,
            )
            .unwrap();
        }
        (e.to_host(&st).unwrap(), e.to_host(&out).unwrap())
    };
    for split in [false, true] {
        direct(true);
        let (st_d, out_d) = single(split);
        direct(false);
        let (st_s, out_s) = single(split);
        same(&format!("single walk (split {split}) state"), &st_d, &st_s);
        same(
            &format!("single walk (split {split}) output"),
            &out_d,
            &out_s,
        );
    }

    // the runs lane with in-walk cuts
    let u = |v: Vec<u32>| {
        let mut d = e.alloc_u32(v.len()).unwrap();
        e.upload_u32(&v, &mut d).unwrap();
        d
    };
    let mut offs = Vec::new();
    let mut off = 0u32;
    for r in RUNS {
        offs.push(off);
        off += r.1 as u32;
    }
    let run_off = u(offs);
    let run_len = u(RUNS.iter().map(|r| r.1 as u32).collect());
    let run_slot = u(RUNS.iter().map(|r| r.0 as u32).collect());
    let mut cut_row = vec![u32::MAX; 3 * RUNS.len()];
    let mut cut_blob = vec![0u32; 3 * RUNS.len()];
    let mut blobs = 0u32;
    for (i, r) in RUNS.iter().enumerate() {
        for (j, &c) in r.2.iter().enumerate() {
            cut_row[3 * i + j] = c as u32;
            cut_blob[3 * i + j] = blobs;
            blobs += 1;
        }
    }
    let (d_cut_row, d_cut_blob) = (u(cut_row), u(cut_blob));
    let (stride, snap_off) = (ST + 4096, 1024);
    let runs = || {
        let mut st = e.to_device(&state0).unwrap();
        let mut out = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
        let mut snap = e
            .to_device(&vec![f32::NAN; blobs as usize * stride + snap_off])
            .unwrap();
        e.gated_delta_recurrent_seg_gp_runs(
            (&dq, &dk, &dv, &dgp),
            &mut st,
            &mut out,
            (&run_off, &run_len, &run_slot, RUNS.len()),
            HV,
            D,
            Some((&d_cut_row, &d_cut_blob, &mut snap, stride, snap_off)),
        )
        .unwrap();
        (
            e.to_host(&st).unwrap(),
            e.to_host(&out).unwrap(),
            e.to_host(&snap).unwrap(),
        )
    };
    direct(true);
    let (st_d, out_d, snap_d) = runs();
    direct(false);
    let (st_s, out_s, snap_s) = runs();
    same("runs walk state", &st_d, &st_s);
    same("runs walk output", &out_d, &out_s);
    same("runs walk cut states", &snap_d, &snap_s);
    eprintln!(
        "staged GDN walk: single (whole + split) and runs with cuts bit-identical to the direct walk"
    );
}
