//! The GDN prefill input pass (slot 1060) and its walk (slot 1061) against the
//! chain they replace - causal conv1d + SiLU (with a continued span's first
//! k-1 rows over the carried window), the widening split, and slot 604's
//! prep + walk - bit for bit: q / k / v, then the walk's output plane and
//! carried state. Both head orders (the GGUF lane's tiled one, the
//! checkpoint's interleaved one), a fresh span and a continued one, at
//! Qwen4-35B-A3B's geometry (16 key / 32 value heads of 128, conv 4).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

const HK: usize = 16;
const HV: usize = 32;
const D: usize = 128;
const TAPS: usize = 4;
const R: usize = 2 * HK * D + HV * D;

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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn gdn_inpass_is_the_conv_split_prep_chain() {
    let Some(e) = common::gpu() else { return };
    if !e.has_q4x_gdn_inpass() || !e.has_gated_delta_recurrent_seg() {
        common::missing("pack has no GDN input pass (slots 1060-1061; rebuild packs/cuda)");
        return;
    }
    let n = 300usize;
    let qkv = det(n * R, 11, 2.0);
    let w = det(R * TAPS, 12, 0.8);
    let win = det((TAPS - 1) * R, 13, 2.0);
    // g a log decay (negative), beta a sigmoid output
    let g: Vec<f32> = det(n * HV, 14, 1.0)
        .iter()
        .map(|x| -0.05 - x.abs())
        .collect();
    let beta: Vec<f32> = det(n * HV, 15, 1.0)
        .iter()
        .map(|x| 0.5 + 0.45 * x)
        .collect();
    let state0 = det(HV * D * D, 16, 0.02);
    let d_qkv = e.to_device(&qkv).unwrap();
    let d_w = e.to_device(&w).unwrap();
    let d_win = e.to_device(&win).unwrap();
    let d_g = e.to_device(&g).unwrap();
    let d_beta = e.to_device(&beta).unwrap();
    for tiled in [true, false] {
        for continued in [false, true] {
            // the chain: conv (a continued span over [window ; rows]), split
            let conv_in = if continued {
                let mut full = win.clone();
                full.extend_from_slice(&qkv);
                full
            } else {
                qkv.clone()
            };
            let rows_in = conv_in.len() / R;
            let d_in = e.to_device(&conv_in).unwrap();
            let mut d_conv = e.alloc(rows_in * R).unwrap();
            e.causal_conv1d_silu(&d_in, &d_w, &mut d_conv, rows_in, R, TAPS)
                .unwrap();
            let conv: Vec<f32> = e.to_host(&d_conv).unwrap()[(rows_in - n) * R..].to_vec();
            let d_conv = e.to_device(&conv).unwrap();
            let mut q1 = e.alloc(n * HV * D).unwrap();
            let mut k1 = e.alloc(n * HV * D).unwrap();
            let mut v1 = e.alloc(n * HV * D).unwrap();
            if tiled {
                e.q4x_gdn_split_widen_tiled(&d_conv, &mut q1, &mut k1, &mut v1, n, HK, HV, D, D)
                    .unwrap();
            } else {
                e.q4x_gdn_split_widen(&d_conv, &mut q1, &mut k1, &mut v1, n, HK, HV, D, D)
                    .unwrap();
            }
            let mut st1 = e.to_device(&state0).unwrap();
            let mut out1 = e.alloc(n * HV * D).unwrap();
            let mut gates = e.alloc(n * HV * 4).unwrap();
            e.gated_delta_recurrent_seg_rows(
                &q1, &k1, &v1, &d_g, &d_beta, &mut st1, 0, &mut out1, &mut gates, 0, n, HV, D,
            )
            .unwrap();

            // the pass and its walk
            let mut q2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
            let mut k2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
            let mut v2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
            let mut gp = e.to_device(&vec![f32::NAN; n * HV * 4]).unwrap();
            assert!(
                e.q4x_gdn_inpass(
                    &d_qkv,
                    &d_w,
                    continued.then_some((&d_win, 0)),
                    &d_g,
                    &d_beta,
                    &mut q2,
                    &mut k2,
                    &mut v2,
                    &mut gp,
                    n,
                    TAPS,
                    (HK, HV, D, D),
                    tiled,
                )
                .unwrap()
            );
            let mut st2 = e.to_device(&state0).unwrap();
            let mut out2 = e.to_device(&vec![f32::NAN; n * HV * D]).unwrap();
            e.gated_delta_recurrent_seg_gp_rows(
                &q2, &k2, &v2, &gp, &mut st2, 0, &mut out2, 0, n, HV, D,
            )
            .unwrap();

            let what = format!("tiled {tiled}, continued {continued}");
            for (name, a, b) in [("q", &q1, &q2), ("k", &k1, &k2), ("v", &v1, &v2)] {
                let (ha, hb) = (e.to_host(a).unwrap(), e.to_host(b).unwrap());
                let bad: Vec<usize> = (0..ha.len())
                    .filter(|&i| ha[i].to_bits() != hb[i].to_bits())
                    .collect();
                if !bad.is_empty() {
                    let rows: std::collections::BTreeSet<usize> =
                        bad.iter().map(|i| i / (HV * D)).collect();
                    eprintln!(
                        "{what} {name}: {} differ, rows {:?}.., first {} {} vs {}",
                        bad.len(),
                        rows.iter().take(8).collect::<Vec<_>>(),
                        bad[0],
                        ha[bad[0]],
                        hb[bad[0]]
                    );
                }
                assert_eq!(
                    bits(&e.to_host(a).unwrap()),
                    bits(&e.to_host(b).unwrap()),
                    "{what}: {name} parted from the split"
                );
            }
            assert_eq!(
                bits(&e.to_host(&gates).unwrap()),
                bits(&e.to_host(&gp).unwrap()),
                "{what}: the records parted from the prep pass"
            );
            assert_eq!(
                bits(&e.to_host(&out1).unwrap()),
                bits(&e.to_host(&out2).unwrap()),
                "{what}: the walk's output parted"
            );
            assert_eq!(
                bits(&e.to_host(&st1).unwrap()),
                bits(&e.to_host(&st2).unwrap()),
                "{what}: the carried state parted"
            );
            eprintln!("{what}: q/k/v, records, output and state bit-identical over {n} rows");
        }
    }
}
