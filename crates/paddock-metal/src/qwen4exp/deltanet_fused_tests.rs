use super::geometry::Geometry;
use crate::device::{Buffer, MetalDevice};

fn floats(d: &MetalDevice, values: &[f32]) -> Buffer {
    d.upload(
        &values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
fn integers(d: &MetalDevice, values: &[u32]) -> Buffer {
    d.upload(
        &values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
fn signal(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            half::bf16::from_f32(((s >> 8) as f32 / 8388608. - 1.) * scale).to_f32()
        })
        .collect()
}

#[test]
fn qwen4_fused_recurrent_decode_preserves_state_and_checkpoints() {
    fused_decode(false, false);
    fused_decode(false, true);
}

#[test]
#[ignore = "rotated GPU execution timing; not a serving benchmark"]
fn qwen4_fused_recurrent_decode_cost() {
    fused_decode(true, false);
    fused_decode(true, true);
}

fn fused_decode(measure: bool, projections: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(256 << 20), 256 << 20).unwrap();
    let g = Geometry::QWEN4;
    for rows in [1, 4, 8] {
        let slots = rows * 2 + 1;
        let x = floats(&d, &signal(rows * g.conv(), 17, 1.));
        let cw = floats(&d, &signal(g.conv() * 4, 29, 0.3));
        let z = floats(&d, &signal(rows * g.value(), 41, 2.));
        let input = floats(&d, &signal(rows * g.width, 7, 0.3));
        let weight = |seed: usize| {
            let mut raw = (0..g.width * g.value_heads / 2)
                .map(|i| (i * 37 + i / 127 + seed) as u8)
                .collect::<Vec<_>>();
            for bias in [false, true] {
                raw.extend((0..g.width * g.value_heads / 64).flat_map(|i| {
                    half::bf16::from_f32(if bias {
                        -0.07
                    } else {
                        0.008 + (i % 7) as f32 * 0.001
                    })
                    .to_le_bytes()
                }));
            }
            crate::weights::Weight {
                buffer: d.upload(&raw).unwrap(),
                k: g.width,
                n: g.value_heads,
                ty: super::affine::A4G64,
            }
        };
        let alpha_w = weight(29);
        let beta_w = weight(103);
        let alpha = floats(&d, &signal(rows * g.value_heads, 53, 2.));
        let beta = floats(&d, &signal(rows * g.value_heads, 67, 2.));
        let a = floats(&d, &vec![-0.7; g.value_heads]);
        let dt = floats(&d, &signal(g.value_heads, 79, 0.2));
        let norm = floats(&d, &signal(128, 83, 1.));
        let state_seed = signal(slots * g.cells() + 32, 97, 0.1);
        let history_seed = signal(slots * g.conv() * 3 + 32, 101, 0.2);
        let state = floats(&d, &state_seed);
        let history = floats(&d, &history_seed);
        let convolved = floats(&d, &vec![12345.; rows * g.conv() + 32]);
        let gates = floats(&d, &vec![12345.; rows * g.value_heads * 2 + 32]);
        let out = floats(&d, &vec![12345.; rows * g.value() + 32]);
        let spans = integers(
            &d,
            &(0..rows)
                .flat_map(|r| [r as u32, 1, (2 * (rows - r - 1)) as u32, 0])
                .collect::<Vec<_>>(),
        );
        let bounds = integers(
            &d,
            &(0..rows)
                .flat_map(|r| [r as u32, r as u32 + 1])
                .collect::<Vec<_>>(),
        );
        let checkpoints = integers(
            &d,
            &(0..rows).map(|r| (r * 2 + 2) as u32).collect::<Vec<_>>(),
        );
        let snapshot_spans = integers(
            &d,
            &(0..rows)
                .flat_map(|r| [r as u32, (r * 2 + 2) as u32, 0, 0])
                .collect::<Vec<_>>(),
        );
        let p = [
            16,
            g.value_heads as u32,
            g.conv() as u32,
            rows as u32,
            slots as u32,
            0,
            1e-6f32.to_bits(),
            u32::from(projections),
        ];
        for warm in [false, true] {
            let meta = integers(
                &d,
                &(0..rows)
                    .flat_map(|r| {
                        [
                            (2 * (rows - r - 1)) as u32,
                            if warm { 37 + r as u32 } else { 0 },
                        ]
                    })
                    .collect::<Vec<_>>(),
            );
            let mut times: [Vec<f64>; 2] = Default::default();
            for round in 0..if measure { 7 } else { 1 } {
                let mut expected: Option<[Vec<u32>; 5]> = None;
                for index in 0..2 {
                    let route = (round + index) % 2;
                    unsafe {
                        for buffer in [&convolved, &gates, &out] {
                            buffer.write_u32(&vec![12345f32.to_bits(); buffer.len() / 4]);
                        }
                        state
                            .write_u32(&state_seed.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                        history.write_u32(
                            &history_seed.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        );
                    }
                    let cmd = d.begin().unwrap().with_independent_rows(true);
                    let repeat = if measure { 16 } else { 1 };
                    for _ in 0..repeat {
                        if route == 0 && projections {
                            super::affine::project(&cmd, &alpha_w, &input, &alpha, rows);
                            super::affine::project(&cmd, &beta_w, &input, &beta, rows);
                        }
                        if route == 0 {
                            cmd.dispatch(
                                "mlx_dn_conv",
                                &[&x, &cw, &history, &meta, &bounds, &convolved],
                                &p,
                                [(rows * g.conv()).div_ceil(256), 1, 1],
                                256,
                            );
                            cmd.dispatch("q4b_dn_qk_norm", &[&convolved], &p, [32, rows, 1], 32);
                            cmd.dispatch(
                                "mlx_dn_gates",
                                &[&alpha, &beta, &a, &dt, &gates],
                                &p,
                                [(rows * g.value_heads).div_ceil(256), 1, 1],
                                256,
                            );
                            cmd.dispatch(
                                "mlx_dn_recurrent",
                                &[
                                    &convolved,
                                    &gates,
                                    &state,
                                    &spans,
                                    &meta,
                                    &out,
                                    &checkpoints,
                                ],
                                &p,
                                [32, g.value_heads, rows],
                                128,
                            );
                            cmd.dispatch(
                                "q4b_dn_gated_norm",
                                &[&out, &z, &norm],
                                &p,
                                [g.value_heads, rows, 1],
                                32,
                            );
                        } else {
                            cmd.dispatch(
                                "q4b_dn_decode",
                                &[
                                    &x,
                                    &cw,
                                    &history,
                                    &meta,
                                    &z,
                                    &alpha,
                                    &beta,
                                    &a,
                                    &dt,
                                    &norm,
                                    &state,
                                    &spans,
                                    &checkpoints,
                                    &out,
                                    &convolved,
                                    &gates,
                                    &input,
                                    &alpha_w.buffer,
                                    &beta_w.buffer,
                                ],
                                &p,
                                [g.value_heads, rows, 1],
                                512,
                            );
                        }
                        cmd.dispatch(
                            "dn_conv_commit",
                            &[&x, &history, &spans, &meta, &snapshot_spans],
                            &p,
                            [g.conv().div_ceil(256), rows, 1],
                            256,
                        );
                    }
                    let elapsed = cmd.finish().unwrap() / repeat as f64;
                    let got = [&convolved, &gates, &out, &state, &history]
                        .map(|b| unsafe { b.read_u32(b.len() / 4) });
                    if let Some(expected) = &expected {
                        for (i, (actual, wanted)) in got.iter().zip(expected).enumerate() {
                            let mismatch = actual.iter().zip(wanted).position(|(a, b)| a != b);
                            assert_eq!(
                                mismatch, None,
                                "rows={rows} warm={warm} route={route} buffer={i}"
                            );
                        }
                    } else {
                        expected = Some(got);
                    }
                    if round > 0 {
                        times[route].push(elapsed);
                    }
                }
            }
            if measure {
                eprintln!(
                    "QWEN4_FUSED_DN {}",
                    serde_json::json!({"rows":rows,"warm":warm,"projections":projections,"gpu_seconds":times,"exact":true})
                );
            }
        }
    }
}

#[test]
fn qwen4_bf16_recurrence_is_exact() {
    bf16_recurrence(false);
}

#[test]
#[ignore = "alternating GPU execution timing of the prefill recurrence; not a serving benchmark"]
fn qwen4_bf16_recurrence_cost() {
    bf16_recurrence(true);
}

/// mlx_dn_recurrent_packed_bf (BF16 rows) against mlx_dn_recurrent_packed: outputs,
/// the live state and every checkpoint, bit for bit, over cold and warm
/// spans, ragged tails and checkpoint rows.
fn bf16_recurrence(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 256 << 20).unwrap();
    let g = Geometry::QWEN4;
    let cases: [&[usize]; 3] = [&[1024], &[1024, 1024, 1024, 1024], &[37, 5, 300, 1]];
    for lengths in cases {
        let n: usize = lengths.iter().sum();
        let spans_n = lengths.len();
        // One live slot per span, then one checkpoint slot per span.
        let slots = spans_n * 2;
        // BF16-exact values, as the convolution writes them.
        let qkv_values = signal(n * g.conv() + 32, 13, 0.3)
            .iter()
            .map(|&x| half::bf16::from_f32(x).to_f32())
            .collect::<Vec<_>>();
        let qkv = floats(&d, &qkv_values);
        let qkv_bf = d
            .upload(
                &qkv_values
                    .iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let raw = signal(n * g.value_heads * 2, 31, 1.);
        let gates = floats(
            &d,
            &raw.chunks(2)
                .flat_map(|c| [-0.05 * c[0].abs(), 0.5 + 0.45 * c[1]])
                .collect::<Vec<_>>(),
        );
        let state_seed = signal(slots * g.cells() + 32, 97, 0.1);
        let state = floats(&d, &state_seed);
        let out = floats(&d, &vec![12345.; n * g.value() + 32]);
        let mut first = 0;
        let mut spans = Vec::new();
        let mut marks = vec![0u32; n];
        for (s, &len) in lengths.iter().enumerate() {
            spans.extend([first as u32, len as u32, s as u32, 0]);
            // Snapshot into the span's checkpoint slot mid-span and at its end.
            marks[first + len / 2] = (spans_n + s + 1) as u32;
            if len > 2 {
                marks[first + len - 1] = (spans_n + s + 1) as u32;
            }
            first += len;
        }
        let spans_buf = integers(&d, &spans);
        let checkpoints = integers(&d, &marks);
        let p = [
            16,
            g.value_heads as u32,
            g.conv() as u32,
            n as u32,
            slots as u32,
            0,
            1e-6f32.to_bits(),
            0,
        ];
        for warm in [false, true] {
            let mut meta = vec![0u32; n * 2];
            let mut at = 0;
            for &len in lengths {
                meta[at * 2 + 1] = if warm { 41 } else { 0 };
                at += len;
            }
            let meta = integers(&d, &meta);
            // (kernel, groups per head).
            let routes = [
                ("mlx_dn_recurrent_packed", 4),
                ("mlx_dn_recurrent_packed_bf", 8),
            ];
            let mut times = [0.; 2];
            let mut expected: Option<[Vec<u32>; 2]> = None;
            for round in 0..if measure { 5 } else { 1 } {
                for i in 0..routes.len() {
                    let route = (round + i) % routes.len();
                    unsafe {
                        out.write_u32(&vec![12345f32.to_bits(); out.len() / 4]);
                        state
                            .write_u32(&state_seed.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                    }
                    let cmd = d.begin().unwrap();
                    let reps = if measure { 8 } else { 1 };
                    for _ in 0..reps {
                        cmd.dispatch(
                            routes[route].0,
                            &[
                                if route == 1 { &qkv_bf } else { &qkv },
                                &gates,
                                &state,
                                &spans_buf,
                                &meta,
                                &out,
                                &checkpoints,
                            ],
                            &p,
                            [routes[route].1, g.value_heads, spans_n],
                            512 / routes[route].1,
                        );
                    }
                    times[route] += cmd.finish().unwrap() / reps as f64;
                    let got = [&out, &state].map(|b| unsafe { b.read_u32(b.len() / 4) });
                    match &expected {
                        None => expected = Some(got),
                        Some(wanted) => {
                            for (k, (a, b)) in got.iter().zip(wanted).enumerate() {
                                let at = a.iter().zip(b).position(|(x, y)| x != y);
                                assert_eq!(
                                    at, None,
                                    "lengths={lengths:?} warm={warm} {} buffer={k}",
                                    routes[route].0
                                );
                            }
                        }
                    }
                }
            }
            if measure {
                eprintln!(
                    "QWEN4_BF16_RECURRENCE lengths={lengths:?} warm={warm} {}",
                    routes
                        .iter()
                        .zip(times)
                        .map(|(r, t)| format!("{}={:.1}us", r.0, t * 1e6 / 5.))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
    }
}
