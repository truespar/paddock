//! Multi-row decode projections (two to four independent rows) against the
//! singleton walk, bit for bit, and (ignored) their cost on cold weights.
//!
//! Every multi-row kernel must give each row exactly what q4a_mvx_o1u4 gives
//! it alone (the batch-invariance contract: a neighbour never changes a
//! row's arithmetic). The timing half prices each schedule on the decode
//! shapes, with enough distinct weight copies that every launch streams
//! from DRAM as it does in a real step.

use crate::device::MetalDevice;
use crate::weights::Weight;

use super::affine;

/// (kernel, rows per grid row, columns per SIMD, threads, prepared input).
const VARIANTS: &[(&str, usize, usize, usize, bool)] = &[
    ("q4a_mvx_s2c2f", 2, 2, 128, false),
    ("q4a_mvx_s4c1f", 4, 1, 128, false),
    ("q4a_mvx_s4c2f", 4, 2, 128, false),
    ("q4a_mvx_s4c4f", 4, 4, 128, false),
    ("q4a_mvx_p4c2f", 4, 2, 64, true),
    ("q4a_mvx_p4c4f", 4, 4, 64, true),
    ("q4a_mvx_s4c2u4", 4, 2, 128, false),
    ("q4a_mvx_s4c1u4", 4, 1, 128, false),
    ("q4a_mvx_t4c2", 4, 2, 256, false),
    ("q4a_mvx_t4c4", 4, 4, 256, false),
    ("q4a_mvx_m4c2", 4, 2, 128, false),
    ("q4a_mvx_m2c2", 2, 2, 128, false),
    ("q4a_mvx_m4c1", 4, 1, 128, false),
    ("q4a_mvx_w4c4", 4, 4, 128, false),
    ("q4a_mvx_w4c8", 4, 8, 128, false),
    ("q4a_mvx_w2c4", 2, 4, 128, false),
    ("q4a_mvx_w2c8", 2, 8, 128, false),
    ("q4a_mvx_w4c4", 4, 4, 64, false),
    ("q4a_mvx_w4c8", 4, 8, 64, false),
    ("q4a_mvx_v4c4", 4, 4, 128, false),
    ("q4a_mvx_v4c2", 4, 2, 128, false),
    ("q4a_mvx_v2c8", 2, 8, 128, false),
    ("q4a_mvx_v2c4", 2, 4, 128, false),
    ("q4a_mvx_q4c4", 4, 4, 128, true),
    ("q4a_mvx_q4c2", 4, 2, 128, true),
    ("q4a_mvx_q2c8", 2, 8, 128, true),
    ("q4a_mvx_q2c4", 2, 4, 128, true),
    ("q4a_mvx_q4c4", 4, 4, 64, true),
    ("q4a_mvx_probe1", 4, 4, 64, true),
];

fn weights(d: &MetalDevice, k: usize, n: usize, copies: usize) -> Vec<Weight> {
    (0..copies)
        .map(|c| {
            let mut data = (0..k * n / 2)
                .map(|j| ((j * 2654435761usize + c * 97) >> 7) as u8)
                .collect::<Vec<_>>();
            for bias in [false, true] {
                data.extend((0..k * n / 64).flat_map(|j| {
                    let v = if bias {
                        ((j * 31 + c) % 41) as f32 * 0.003 - 0.06
                    } else {
                        0.004 + ((j * 17 + c) % 23) as f32 * 0.0007
                    };
                    half::bf16::from_f32(v).to_le_bytes()
                }));
            }
            Weight {
                buffer: d.upload(&data).unwrap(),
                k,
                n,
                ty: affine::A4G64,
            }
        })
        .collect()
}

fn rows_kernels(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    if !d.tensor_accelerated() {
        return;
    }
    let only = std::env::var("QWEN4_ROWS_KERNEL").ok();
    // QWEN4_ROWS_HEAD adds the vocabulary head (one 280 MB plane).
    let mut shapes = vec![(2048usize, 12288usize), (4096, 2048), (2048, 8192)];
    if std::env::var_os("QWEN4_ROWS_HEAD").is_some() {
        shapes.push((2048, 248320));
    }
    for (k, n) in shapes {
        let bytes = k * n / 2 + k * n / 16;
        let copies = if measure { (400 << 20) / bytes + 1 } else { 1 };
        // QWEN4_ROWS_HOT: one weight copy launched `copies` times (cache-warm),
        // which separates ALU/latency limits from DRAM streaming.
        let hot = std::env::var_os("QWEN4_ROWS_HOT").is_some();
        let ws = weights(&d, k, n, if hot { 1 } else { copies });
        let ws = (0..copies).map(|i| &ws[i % ws.len()]).collect::<Vec<_>>();
        for rows in [4usize, 3, 2] {
            let x = d
                .upload(
                    &(0..k * rows)
                        .flat_map(|i| {
                            half::bf16::from_f32(
                                ((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 5),
                            )
                            .to_f32()
                            .to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let y = d.alloc(n * rows * 4).unwrap();
            let (a, sums) = (
                d.alloc(k * rows * 4).unwrap(),
                d.alloc(k / 16 * rows * 4).unwrap(),
            );
            // Reference: each row alone on the singleton walk.
            let cmd = d.begin().unwrap();
            for r in 0..rows {
                cmd.dispatch(
                    "q4a_mvx_o1u4",
                    &[&ws[0].buffer, &x, &y],
                    &[k as u32, n as u32, 1, 4, 64, 1, r as u32],
                    [n / 4, 1, 1],
                    128,
                );
            }
            cmd.finish().unwrap();
            let expected = unsafe { y.read_u32(n * rows) };
            let mut line = Vec::new();
            for &(name, r, c, threads, prepared) in VARIANTS {
                if only.as_deref().is_some_and(|o| !name.contains(o)) && name != "q4a_mvx_s2c2f" {
                    continue;
                }
                let sgs = threads / 32;
                let mut times = Vec::new();
                for round in 0..if measure { 7 } else { 1 } {
                    unsafe { y.write_u32(&vec![f32::NAN.to_bits(); n * rows]) };
                    let cmd = d.begin().unwrap();
                    for w in ws.iter().take(if round == 0 { 1 } else { copies }) {
                        if prepared {
                            cmd.dispatch(
                                "q4a_mvx_prep",
                                &[&x, &a, &sums],
                                &[k as u32, rows as u32],
                                [(k / 16 * rows).div_ceil(64), 1, 1],
                                64,
                            );
                            cmd.dispatch(
                                name,
                                &[&w.buffer, &a, &sums, &y],
                                &[k as u32, n as u32, rows as u32, 4, 64, 1, 0],
                                [n.div_ceil(c * sgs), rows.div_ceil(r), 1],
                                threads,
                            );
                        } else {
                            cmd.dispatch(
                                name,
                                &[&w.buffer, &x, &y],
                                &[k as u32, n as u32, rows as u32, 4, 64, 1, 0],
                                [n.div_ceil(c * sgs), rows.div_ceil(r), 1],
                                threads,
                            );
                        }
                    }
                    let gpu = cmd.finish().unwrap();
                    if round == 0 && !name.contains("probe") {
                        let got = unsafe { y.read_u32(n * rows) };
                        assert!(
                            got == expected,
                            "{name} k={k} n={n} rows={rows} changed bits"
                        );
                    } else {
                        times.push(gpu / copies as f64 * 1e6);
                    }
                }
                if measure {
                    times.sort_by(f64::total_cmp);
                    let us = times[times.len() / 2];
                    line.push(format!(
                        "{}={us:.2}us/{:.0}GB/s",
                        name.trim_start_matches("q4a_mvx_"),
                        bytes as f64 / us / 1e3
                    ));
                }
            }
            if measure {
                eprintln!("QWEN4_ROWS k={k} n={n} rows={rows} {}", line.join(" "));
            }
        }
    }
}

#[test]
fn qwen4_rows_kernels_are_exact() {
    rows_kernels(false);
}

#[test]
#[ignore = "multi-row decode projection timing"]
fn qwen4_rows_kernels_cost() {
    rows_kernels(true);
}
