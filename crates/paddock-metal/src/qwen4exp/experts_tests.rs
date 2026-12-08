//! Prompt experts below the matrix threshold on expert segments
//! (qwen4exp_experts.metal) against the production ordered routes, bit for
//! bit, and (ignored) their cost. Every entry must get exactly the singleton
//! contract's value, whichever neighbours share its expert's segment.

use crate::device::{Buffer, MetalDevice};

const K: usize = 2048;
const FF: usize = 512;
const EXPERTS: usize = 256;
const ACTIVE: usize = 8;

/// One routed plane: `experts * n` output rows of K-wide affine 4-bit codes,
/// then BF16 scales and biases per 64-value group.
fn plane(d: &MetalDevice, k: usize, n: usize, salt: usize) -> Buffer {
    let size = k * n * EXPERTS;
    let mut raw = (0..size / 2)
        .map(|i| ((i * 2654435761usize + salt * 977) >> 11) as u8)
        .collect::<Vec<_>>();
    for bias in [false, true] {
        raw.extend((0..size / 64).flat_map(|i| {
            half::bf16::from_f32(if bias {
                -0.03 + ((i * 7 + salt) % 41) as f32 * 0.0015
            } else {
                0.001 + ((i * 13 + salt) % 37) as f32 * 0.00003
            })
            .to_le_bytes()
        }));
    }
    d.upload(&raw).unwrap()
}

fn routes(rows: usize, mode: usize) -> Vec<u32> {
    (0..rows * ACTIVE)
        .map(|i| {
            let (row, slot) = (i / ACTIVE, i % ACTIVE);
            match mode {
                // spread: eight distinct experts per row over all experts
                0 => ((row * 37 + slot * 29) % EXPERTS) as u32,
                // concentrated: long runs on few experts
                1 => ((row % 3 + slot * 2) % 16) as u32,
                // invalid routes mixed in
                _ if i % 9 == 4 => u32::MAX,
                _ => ((row * 11 + slot * 31) % 64) as u32,
            }
        })
        .collect()
}

/// (kernel, entries per segment, columns per SIMD); every shape is timed at
/// each of THREADS.
const GATE_UP: &[(&str, usize, usize)] = &[
    ("q4a_expert_gu_slice1c2", 1, 2),
    ("q4a_expert_gu_slice1c4", 1, 4),
    ("q4a_expert_gu_slice1c8", 1, 8),
    ("q4a_expert_gu_slice2c4", 2, 4),
    ("q4a_expert_gu_slice2c2", 2, 2),
];
const DOWN: &[(&str, usize, usize)] = &[
    ("q4a_expert_slice1c4", 1, 4),
    ("q4a_expert_slice1c8", 1, 8),
    ("q4a_expert_slice1c16", 1, 16),
    ("q4a_expert_slice2c4", 2, 4),
    ("q4a_expert_slice2c8", 2, 8),
    ("q4a_expert_slice2c16", 2, 16),
];
const THREADS: &[usize] = &[128];

fn segment_bound(entries: usize, per: usize) -> usize {
    if per == 1 {
        entries
    } else {
        entries.min(EXPERTS + entries.div_ceil(per))
    }
}

fn expert_segments(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(2 << 30), 2 << 30).unwrap();
    let (gate, up, down) = (
        plane(&d, K, FF, 1),
        plane(&d, K, FF, 2),
        plane(&d, FF, K, 3),
    );
    let rows_list: &[usize] = if measure {
        &[8, 16, 32, 75, 150, 300]
    } else {
        &[7, 13, 75, 300, 500]
    };
    for &rows in rows_list {
        for mode in 0..if measure { 1 } else { 3 } {
            let entries = rows * ACTIVE;
            let ids = d
                .upload(
                    &routes(rows, mode)
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let x = d
                .upload(
                    &(0..rows * K)
                        .flat_map(|i| {
                            half::bf16::from_f32(((i * 7919) % 211) as f32 / 151.0 - 0.7)
                                .to_f32()
                                .to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let order = d.alloc(entries * 4).unwrap();
            let segs = d.alloc((1 + 2 * entries) * 4).unwrap();
            let acts = [
                d.alloc((entries * FF + 32) * 4).unwrap(),
                d.alloc((entries * FF + 32) * 4).unwrap(),
            ];
            let outs = [
                d.alloc((entries * K + 32) * 4).unwrap(),
                d.alloc((entries * K + 32) * 4).unwrap(),
            ];
            let cmd = d.begin().unwrap();
            cmd.dispatch(
                if entries > 2048 {
                    "q4a_expert_order4k"
                } else {
                    "q4a_expert_order"
                },
                &[&ids, &order],
                &[entries as u32],
                [1, 1, 1],
                if entries > 2048 { 1024 } else { 256 },
            );
            cmd.finish().unwrap();
            let reference_gu = |cmd: &crate::device::Commands<'_>| {
                cmd.dispatch(
                    "q4a_expert_gate_up_ordered_pair4",
                    &[&gate, &up, &gate, &up, &x, &ids, &acts[0], &acts[0], &order],
                    &[K as u32, FF as u32, rows as u32, EXPERTS as u32],
                    [FF.div_ceil(8) * 4, entries.div_ceil(8), 1],
                    64,
                );
            };
            let reference_down = |cmd: &crate::device::Commands<'_>| {
                cmd.dispatch(
                    "q4a_expert4_fast_ordered",
                    &[&down, &acts[0], &ids, &outs[0], &order],
                    &[FF as u32, K as u32, entries as u32, 1, EXPERTS as u32],
                    [K.div_ceil(16) * 8, entries.div_ceil(8), 1],
                    128,
                );
            };
            let segments = |cmd: &crate::device::Commands<'_>, per: usize| {
                cmd.dispatch(
                    "q4a_expert_segments",
                    &[&ids, &order, &segs],
                    &[entries as u32, per as u32],
                    [1, 1, 1],
                    EXPERTS,
                );
            };
            let slice_gu = |cmd: &crate::device::Commands<'_>,
                            (name, per, c): (&str, usize, usize),
                            threads: usize| {
                cmd.dispatch(
                    name,
                    &[&gate, &up, &x, &ids, &order, &segs, &acts[1]],
                    &[K as u32, FF as u32, entries as u32, 0],
                    [
                        FF.div_ceil(threads / 32 * c),
                        segment_bound(entries, per),
                        1,
                    ],
                    threads,
                );
            };
            let slice_down = |cmd: &crate::device::Commands<'_>,
                              (name, per, c): (&str, usize, usize),
                              threads: usize| {
                cmd.dispatch(
                    name,
                    &[&down, &acts[0], &ids, &order, &segs, &outs[1]],
                    &[FF as u32, K as u32, entries as u32, 1],
                    [K.div_ceil(threads / 32 * c), segment_bound(entries, per), 1],
                    threads,
                );
            };
            for buffer in acts.iter().chain(&outs) {
                unsafe { buffer.write_u32(&vec![f32::NAN.to_bits(); buffer.len() / 4]) };
            }
            let cmd = d.begin().unwrap();
            reference_gu(&cmd);
            reference_down(&cmd);
            cmd.finish().unwrap();
            let expected_act = unsafe { acts[0].read_u32(entries * FF) };
            let expected_out = unsafe { outs[0].read_u32(entries * K) };
            for &variant in GATE_UP {
                unsafe { acts[1].write_u32(&vec![f32::NAN.to_bits(); acts[1].len() / 4]) };
                let cmd = d.begin().unwrap();
                if variant.1 > 1 {
                    segments(&cmd, variant.1);
                }
                slice_gu(&cmd, variant, 64 << (variant.2 % 3));
                cmd.finish().unwrap();
                let actual = unsafe { acts[1].read_u32(entries * FF) };
                let wrong = actual
                    .iter()
                    .zip(&expected_act)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    wrong, 0,
                    "{} rows={rows} mode={mode}: {wrong} activations differ",
                    variant.0
                );
            }
            for &variant in DOWN {
                unsafe { outs[1].write_u32(&vec![f32::NAN.to_bits(); outs[1].len() / 4]) };
                let cmd = d.begin().unwrap();
                if variant.1 > 1 {
                    segments(&cmd, variant.1);
                }
                slice_down(&cmd, variant, 64 << (variant.2 % 3));
                cmd.finish().unwrap();
                let actual = unsafe { outs[1].read_u32(entries * K) };
                let wrong = actual
                    .iter()
                    .zip(&expected_out)
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    wrong, 0,
                    "{} rows={rows} mode={mode}: {wrong} outputs differ",
                    variant.0
                );
            }
            if !measure {
                continue;
            }
            // 39 dispatches per command, like a pass's layers (one weight
            // set: hot-ish, the joint pass reads each expert ~9 times anyway).
            let time = |f: &dyn Fn(&crate::device::Commands<'_>)| {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let cmd = d.begin().unwrap();
                    for _ in 0..39 {
                        f(&cmd);
                    }
                    best = best.min(cmd.finish().unwrap());
                }
                best * 1e6 / 39.0
            };
            let mut line = format!(
                "QWEN4_EXPERT_SLICES rows={rows} gu_pair4={:.0}us down_fast_ordered={:.0}us",
                time(&|c| reference_gu(c)),
                time(&|c| reference_down(c))
            );
            for &variant in GATE_UP {
                for &threads in THREADS {
                    line += &format!(
                        " {}/{threads}={:.0}us",
                        variant.0,
                        time(&|c| {
                            if variant.1 > 1 {
                                segments(c, variant.1);
                            }
                            slice_gu(c, variant, threads)
                        })
                    );
                }
            }
            for &variant in DOWN {
                for &threads in THREADS {
                    line += &format!(
                        " {}/{threads}={:.0}us",
                        variant.0,
                        time(&|c| {
                            if variant.1 > 1 {
                                segments(c, variant.1);
                            }
                            slice_down(c, variant, threads)
                        })
                    );
                }
            }
            eprintln!("{line}");
        }
    }
}

#[test]
fn qwen4_expert_slices_are_exact() {
    expert_segments(false);
}

#[test]
#[ignore = "isolated prompt-expert timing"]
fn qwen4_expert_slices_cost() {
    expert_segments(true);
}
