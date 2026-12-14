//! The runs walk's GDN lane (slots 1077 / 1078) against the single-sequence
//! one (slots 1060 / 1061) run by run, bit for bit: a runs walk packing a
//! fresh prompt, a continued one and a two-row continuation (shorter than the
//! conv window) gives each run the q / k / v, records, output rows and
//! carried state its own walk gives it, and the state stored at each in-walk
//! cut is the state a walk split at that row carries. Both head orders, at
//! Qwen4-35B-A3B's geometry (16 key / 32 value heads of 128, conv 4).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

const HK: usize = 16;
const HV: usize = 32;
const D: usize = 128;
const TAPS: usize = 4;
const KM1: usize = TAPS - 1;
const R: usize = 2 * HK * D + HV * D;
const SLOTS: usize = 3;
const ST: usize = HV * D * D;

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

/// (slot, rows, continues, local cut rows) - cuts on page boundaries from
/// the run's first row, as a walk takes them (a narrow state class also
/// settles there, so a split anywhere else is not a cut the walk would take)
const RUNS: [(usize, usize, bool, &[usize]); 3] = [
    (2, 300, false, &[64, 160, 288]),
    (0, 257, true, &[112]),
    (1, 2, true, &[]),
];

#[test]
fn gdn_runs_walk_each_run_as_its_own_walk() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q4x_gdn_runs() || !e.has_q4x_gdn_inpass() {
        common::missing("pack has no runs GDN lane (slots 1077-1078; rebuild packs/cuda)");
        return;
    }
    let n: usize = RUNS.iter().map(|r| r.1).sum();
    let qkv = det(n * R, 21, 2.0);
    let w = det(R * TAPS, 22, 0.8);
    let win = det(SLOTS * KM1 * R, 23, 2.0);
    let g: Vec<f32> = det(n * HV, 24, 1.0)
        .iter()
        .map(|x| -0.05 - x.abs())
        .collect();
    let beta: Vec<f32> = det(n * HV, 25, 1.0)
        .iter()
        .map(|x| 0.5 + 0.45 * x)
        .collect();
    let state0 = common::state_plane(&det(SLOTS * ST, 26, 0.02));
    // a slot's state in host words (kernel offsets stay in elements)
    let stw = common::state_words(ST);
    let d_qkv = e.to_device(&qkv).unwrap();
    let d_w = e.to_device(&w).unwrap();
    let d_win = e.to_device(&win).unwrap();
    let d_g = e.to_device(&g).unwrap();
    let d_beta = e.to_device(&beta).unwrap();

    // the run table and the cut tables
    let mut offs = Vec::new();
    let mut off = 0;
    for r in RUNS {
        offs.push(off);
        off += r.1;
    }
    let u = |v: Vec<u32>| {
        let mut d = e.alloc_u32(v.len()).unwrap();
        e.upload_u32(&v, &mut d).unwrap();
        d
    };
    let run_off = u(offs.iter().map(|&o| o as u32).collect());
    let run_len = u(RUNS.iter().map(|r| r.1 as u32).collect());
    let run_slot = u(RUNS.iter().map(|r| r.0 as u32).collect());
    let run_cont = u(RUNS.iter().map(|r| u32::from(r.2)).collect());
    let mut cut_row = vec![u32::MAX; 3 * RUNS.len()];
    let mut cut_blob = vec![0u32; 3 * RUNS.len()];
    let mut blobs = Vec::new(); // (run, local cut)
    for (i, r) in RUNS.iter().enumerate() {
        for (j, &c) in r.3.iter().enumerate() {
            cut_row[3 * i + j] = c as u32;
            cut_blob[3 * i + j] = blobs.len() as u32;
            blobs.push((i, c));
        }
    }
    let (d_cut_row, d_cut_blob) = (u(cut_row), u(cut_blob));
    // blobs a little apart and the layer's place inside them off zero, as
    // the staging pool has them
    let (stride, snap_off) = (ST + 4096, 1024);

    for tiled in [true, false] {
        // the runs walk
        let mut q2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
        let mut k2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
        let mut v2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
        let mut gp2 = e.to_device(&vec![f32::NAN; n * HV * 4]).unwrap();
        assert!(
            e.q4x_gdn_inpass_runs(
                &d_qkv,
                &d_w,
                &d_win,
                (&run_off, &run_slot, &run_cont, RUNS.len()),
                &d_g,
                &d_beta,
                (&mut q2, &mut k2, &mut v2, &mut gp2),
                n,
                TAPS,
                (HK, HV, D, D),
                tiled,
            )
            .unwrap()
        );
        let mut st2 = e.to_device(&state0).unwrap();
        let mut out2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
        let mut snap = e
            .to_device(&vec![f32::NAN; blobs.len() * stride + snap_off])
            .unwrap();
        e.gated_delta_recurrent_seg_gp_runs(
            (&q2, &k2, &v2, &gp2),
            &mut st2,
            &mut out2,
            (&run_off, &run_len, &run_slot, RUNS.len()),
            HV,
            D,
            Some((&d_cut_row, &d_cut_blob, &mut snap, stride, snap_off)),
        )
        .unwrap();
        let (hq2, hk2, hv2, hgp2) = (
            e.to_host(&q2).unwrap(),
            e.to_host(&k2).unwrap(),
            e.to_host(&v2).unwrap(),
            e.to_host(&gp2).unwrap(),
        );
        let (hout2, hst2, hsnap) = (
            e.to_host(&out2).unwrap(),
            e.to_host(&st2).unwrap(),
            e.to_host(&snap).unwrap(),
        );

        // each run through the single-sequence lane alone, its walk split
        // at its cuts
        for (i, &(slot, len, cont, cuts)) in RUNS.iter().enumerate() {
            let o = offs[i];
            let what = format!("tiled {tiled}, run {i} (slot {slot}, {len} rows)");
            let d_rows = e.to_device(&qkv[o * R..(o + len) * R]).unwrap();
            let d_rg = e.to_device(&g[o * HV..(o + len) * HV]).unwrap();
            let d_rb = e.to_device(&beta[o * HV..(o + len) * HV]).unwrap();
            let mut q1 = e.alloc(len * HV * D).unwrap();
            let mut k1 = e.alloc(len * HV * D).unwrap();
            let mut v1 = e.alloc(len * HV * D).unwrap();
            let mut gp1 = e.alloc(len * HV * 4).unwrap();
            assert!(
                e.q4x_gdn_inpass(
                    &d_rows,
                    &d_w,
                    cont.then_some((&d_win, slot * KM1 * R)),
                    &d_rg,
                    &d_rb,
                    &mut q1,
                    &mut k1,
                    &mut v1,
                    &mut gp1,
                    len,
                    TAPS,
                    (HK, HV, D, D),
                    tiled,
                )
                .unwrap()
            );
            let mut st1 = e.to_device(&state0).unwrap();
            let mut out1 = e.alloc(len * HV * D).unwrap();
            let mut from = 0;
            for (j, &c) in cuts.iter().chain(std::iter::once(&len)).enumerate() {
                e.gated_delta_recurrent_seg_gp_rows(
                    &q1,
                    &k1,
                    &v1,
                    &gp1,
                    &mut st1,
                    slot * ST,
                    &mut out1,
                    from,
                    c - from,
                    HV,
                    D,
                )
                .unwrap();
                from = c;
                if j < cuts.len() {
                    let b = blobs.iter().position(|&x| x == (i, c)).unwrap();
                    let at = e.to_host(&st1).unwrap()[slot * stw..(slot + 1) * stw].to_vec();
                    let got = &hsnap[b * stride + snap_off..b * stride + snap_off + stw];
                    same(&format!("{what}: the state at cut {c}"), &at, got);
                }
            }
            let rows = o * HV..(o + len) * HV;
            same(
                &format!("{what}: q"),
                &e.to_host(&q1).unwrap(),
                &hq2[rows.start * D..rows.end * D],
            );
            same(
                &format!("{what}: k"),
                &e.to_host(&k1).unwrap(),
                &hk2[rows.start * D..rows.end * D],
            );
            same(
                &format!("{what}: v"),
                &e.to_host(&v1).unwrap(),
                &hv2[rows.start * D..rows.end * D],
            );
            same(
                &format!("{what}: records"),
                &e.to_host(&gp1).unwrap(),
                &hgp2[rows.start * 4..rows.end * 4],
            );
            same(
                &format!("{what}: output"),
                &e.to_host(&out1).unwrap(),
                &hout2[rows.start * D..rows.end * D],
            );
            same(
                &format!("{what}: carried state"),
                &e.to_host(&st1).unwrap()[slot * stw..(slot + 1) * stw],
                &hst2[slot * stw..(slot + 1) * stw],
            );
            eprintln!(
                "{what}: q/k/v, records, output, state and {} cut states bit-identical",
                cuts.len()
            );
        }
    }
}
