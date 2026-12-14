use super::*;
use paddock_engine::generator::{Generator, RowSample};

#[test]
fn qwen4_geometry_reservation_matches_allocations() {
    let d = MetalDevice::new_qwen4_planned(Some(1024 << 20), 1024 << 20).unwrap();
    for (context, batch, rows) in [(129, 1, 1), (1025, 4, 64)] {
        let baseline = d.allocated_bytes();
        let (cache, scratch) =
            FlashNext::mlx_memory_rows_for(Geometry::QWEN4, context, batch, rows).unwrap();
        let ws = Scratch::new_mlx(&d, context, batch, rows).unwrap();
        let dn = (0..30)
            .map(|_| deltanet::Cache::new(&d, batch).unwrap())
            .collect::<Vec<_>>();
        let qsa = (0..10)
            .map(|_| qsa::Cache::new(&d, batch, context.div_ceil(BLOCK_TOKENS)).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(d.allocated_bytes() - baseline, cache + scratch);
        let prefix = prefix::PrefixCache::new(&d, context, 2).unwrap();
        assert_eq!(
            d.allocated_bytes() - baseline,
            cache + scratch + prefix::PrefixCache::bytes_for(Geometry::QWEN4, context, 2)
        );
        drop((ws, dn, qsa, prefix));
        assert_eq!(d.allocated_bytes(), baseline);
    }
}

fn greedy(logits: &[f32]) -> u32 {
    assert!(logits.iter().all(|v| v.is_finite()));
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap()
        .0 as u32
}

#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL and PADDOCK_QWEN4_REFERENCE; full checkpoint GPU parity"]
fn qwen4_mlx_complete_generation() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let reference: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("PADDOCK_QWEN4_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    let cases = reference["cases"].as_array().unwrap();
    let ids = |case: &serde_json::Value, key: &str| {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect::<Vec<_>>()
    };
    let prompts = cases
        .iter()
        .map(|c| ids(c, "prompt_ids"))
        .collect::<Vec<_>>();
    let expected = cases
        .iter()
        .map(|c| ids(c, "token_ids"))
        .collect::<Vec<_>>();
    let context = (prompts.iter().map(Vec::len).max().unwrap() + 512).next_multiple_of(1024);
    let mut m = FlashNext::load(Path::new(&path), context, 4, None).unwrap();
    let tokenizer = paddock_tokenizer::GgufTokenizer::from_hf_dir(Path::new(&path)).unwrap();
    let mut matched = 0;
    let mut serial = Vec::new();
    const LIMIT: usize = 384;
    for (i, prompt) in prompts.iter().enumerate() {
        m.reset();
        let start = std::time::Instant::now();
        let mut logits = m.prefill(0, prompt).unwrap();
        let prefill = start.elapsed();
        let decode = std::time::Instant::now();
        let mut actual = vec![];
        for step in 0..LIMIT {
            let token = greedy(&logits);
            if expected[i].get(step).is_some_and(|&wanted| wanted != token)
                && actual == expected[i][..step]
            {
                let wanted = expected[i][step];
                eprintln!(
                    "QWEN4_FIRST_DIVERGENCE {}",
                    serde_json::json!({
                        "case": i, "step": step, "selected": token, "expected": wanted,
                        "selected_logit": logits[token as usize], "expected_logit": logits[wanted as usize],
                        "margin": logits[token as usize] - logits[wanted as usize]
                    })
                );
            }
            actual.push(token);
            if [248046, 248044].contains(&token) || step + 1 == LIMIT {
                break;
            }
            logits = m.forward(token).unwrap();
        }
        let same = actual == expected[i];
        matched += usize::from(same);
        eprintln!(
            "QWEN4_CASE {}",
            serde_json::json!({"case":i,"exact":same,"prompt_tokens":prompt.len(),"generated":actual.len(),"prefill_ms":prefill.as_secs_f64()*1000.,"decode_ms":decode.elapsed().as_secs_f64()*1000.,"tokens":actual,"text":tokenizer.decode(&actual,false).unwrap()})
        );
        serial.push(actual);
        // Complete recurrent, PLE and QSA restoration must preserve the next
        // logits, not merely report a prefix hit. Compare with a fresh pass.
        if prompt.len() > 1024 {
            m.reset();
            let restored = m.prefill(0, prompt).unwrap();
            assert!(m.take_prefill_reused(0) > 0);
            let saved = std::mem::take(&mut m.prefix);
            m.reset();
            let fresh = m.prefill(0, prompt).unwrap();
            m.prefix = saved;
            assert_eq!(restored, fresh, "restored full logits, case {i}");
        }
    }
    let mut batch_matched = 0;
    for group in (0..cases.len()).step_by(4) {
        m.reset();
        let count = (cases.len() - group).min(4);
        for slot in 0..count {
            m.prefill_begin(slot, prompts[group + slot].clone())
                .unwrap();
        }
        let mut actual = vec![Vec::<u32>::new(); count];
        let mut ready = vec![false; count];
        let start = std::time::Instant::now();
        let mut ttft = vec![0.; count];
        let mut last = vec![0.; count];
        let mut gaps = Vec::new();
        for _ in 0..2048 {
            let rows = (0..count)
                .filter(|&s| {
                    ready[s]
                        && actual[s].len() < LIMIT
                        && actual[s]
                            .last()
                            .is_none_or(|t| ![248046, 248044].contains(t))
                })
                .map(|s| (s, *actual[s].last().unwrap(), m.slots[s].length as u32))
                .collect::<Vec<_>>();
            let (out, complete) = m.forward_mixed(&rows, m.chunk).unwrap();
            let elapsed = start.elapsed().as_secs_f64();
            for (i, &(s, _, _)) in rows.iter().enumerate() {
                actual[s].push(greedy(&out[i * VOCAB..(i + 1) * VOCAB]));
                gaps.push(elapsed - last[s]);
                last[s] = elapsed;
            }
            for (s, out, _) in complete {
                ready[s] = true;
                ttft[s] = elapsed;
                last[s] = elapsed;
                actual[s].push(greedy(&out));
            }
            if m.pending.is_empty()
                && (0..count).all(|s| {
                    actual[s].len() >= LIMIT
                        || actual[s]
                            .last()
                            .is_some_and(|t| [248046, 248044].contains(t))
                })
            {
                break;
            }
        }
        gaps.sort_by(f64::total_cmp);
        let exact = (0..count)
            .map(|s| actual[s] == expected[group + s])
            .collect::<Vec<_>>();
        for slot in 0..count {
            assert_eq!(
                actual[slot],
                serial[group + slot],
                "batch-dependent generation for case {}",
                group + slot
            );
        }
        batch_matched += exact.iter().filter(|&&b| b).count();
        eprintln!(
            "QWEN4_BATCH {}",
            serde_json::json!({"first_case":group,"exact":exact,"ttft_s":ttft,"seconds":start.elapsed().as_secs_f64(),"p99_gap_ms":gaps.get(gaps.len().saturating_sub(1)*99/100).map(|s|s*1000.),"generated":actual.iter().map(Vec::len).collect::<Vec<_>>(),"tokens":actual})
        );
    }
    assert_eq!(matched, cases.len(), "singleton reference generations");
    assert_eq!(
        batch_matched,
        cases.len(),
        "concurrent reference generations"
    );
}

#[test]
fn qwen4_affine_paths_preserve_contracts_and_guards() {
    use super::super::affine;
    let d = MetalDevice::new_qwen4_planned(Some(256 << 20), 256 << 20).unwrap();
    let scratch = d.alloc(affine::workspace_bytes(256)).unwrap();
    for (k, n) in [
        (8192, 4),
        (8192, 256),
        (256, 8192),
        (2048, 32),
        (2048, 512),
        (2048, 8192),
        (4096, 2048),
    ] {
        let mut raw = (0..k * n / 2)
            .map(|i| (i * 37 + i / 137 + 19) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            raw.extend((0..k * n / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    -0.04 + (i % 17) as f32 * 0.001
                } else {
                    0.002 + (i % 31) as f32 * 0.00002
                })
                .to_le_bytes()
            }));
        }
        let w = Weight {
            buffer: d.upload(&raw).unwrap(),
            ty: affine::A4G64,
            k,
            n,
        };
        for rows in [1, 2, 3, 4, 7, 8, 12, 13, 35, 64, 129] {
            for independent in [false, true] {
                let start = 3;
                let x = d
                    .upload(
                        &(0..(start + rows) * k)
                            .flat_map(|i| {
                                half::bf16::from_f32((i % 137) as f32 / 97. - 0.7)
                                    .to_f32()
                                    .to_le_bytes()
                            })
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                let count = (start + rows) * n + 32;
                let actual = d.alloc(count * 4).unwrap();
                let expected = d.alloc(count * 4).unwrap();
                unsafe {
                    actual.write_u32(&vec![f32::NAN.to_bits(); count]);
                    expected.write_u32(&vec![f32::NAN.to_bits(); count]);
                }
                let cmd = d
                    .begin()
                    .unwrap()
                    .with_projection_workspace(&scratch)
                    .with_independent_rows(independent);
                let (kind, parts) =
                    affine::contraction(k, n, w.ty, if independent { 1 } else { rows });
                let (kernel, cols, tile, threads) = match kind {
                    0 => ("q4a_mv", 16, 1, 128),
                    1 => ("q4a_wide", 8, 1, 64),
                    _ => ("q4a_mm", 32, 32, 128),
                };
                cmd.dispatch(
                    kernel,
                    &[&w.buffer, &x, &expected],
                    &[
                        k as u32,
                        n as u32,
                        rows as u32,
                        4,
                        64,
                        parts as u32,
                        start as u32,
                    ],
                    [n.div_ceil(cols), rows.div_ceil(tile), 1],
                    threads,
                );
                affine::project_span(&cmd, &w, &x, &actual, rows, start, rows);
                cmd.finish().unwrap();
                let a = unsafe { actual.read_u32(count) };
                let b = unsafe { expected.read_u32(count) };
                let mismatch = a.iter().zip(&b).position(|(a, b)| a != b);
                assert!(
                    mismatch.is_none(),
                    "Qwen4 packed contraction k={k} n={n} rows={rows} independent={independent}, first mismatch {mismatch:?}"
                );
                assert!(
                    a[..start * n]
                        .iter()
                        .chain(&a[(start + rows) * n..])
                        .all(|&v| v == f32::NAN.to_bits())
                );
                assert!(
                    a[start * n..(start + rows) * n]
                        .iter()
                        .all(|&v| f32::from_bits(v).is_finite())
                );
            }
        }
    }
}

#[test]
fn qwen4_router_row_reuse_preserves_scalar_contract_and_guards() {
    qwen4_router_reuse(false);
}

#[test]
#[ignore = "isolated router GPU cost, not serving performance"]
fn qwen4_router_reuse_execution_cost() {
    qwen4_router_reuse(true);
}

fn qwen4_router_reuse(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(64 << 20), 64 << 20).unwrap();
    let (k, n) = (2048, 256);
    // Varied BF16 exponents exercise F32 rounding as well as row tails.
    // Compare the retained independent vector reduction without tolerance.
    let data = (0..k * n)
        .flat_map(|i| {
            half::bf16::from_f32(((i * 19 % 29) as f32 - 14.) * 2f32.powi((i % 13) as i32 - 6))
                .to_f32()
                .to_le_bytes()
        })
        .collect::<Vec<_>>();
    let w = Weight {
        buffer: d.upload(&data).unwrap(),
        ty: super::super::mlx::BF16_MATRIX,
        k,
        n,
    };
    for count in if measure {
        vec![0usize, 1, 3, 127, 1023, 2047]
    } else {
        vec![0usize, 1, 3, 7, 8, 31, 32, 65, 129]
    } {
        let rows = count + 1;
        let x = d
            .upload(
                &(0..rows * k)
                    .flat_map(|i| {
                        half::bf16::from_f32(
                            ((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 8),
                        )
                        .to_f32()
                        .to_le_bytes()
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let a = d.alloc((rows * n + 32) * 4).unwrap();
        let b = d.alloc((rows * n + 32) * 4).unwrap();
        unsafe {
            a.write_u32(&vec![f32::NAN.to_bits(); rows * n + 32]);
            b.write_u32(&vec![f32::NAN.to_bits(); rows * n + 32]);
        }
        let spans = if count == 0 {
            vec![(0, 1, 1)]
        } else {
            vec![(0, 1, 1), (1, count, count.max(32))]
        };
        let cmd = d.begin().unwrap().with_projection_rows(&spans);
        residual::project(&cmd, &w, &x, &a, rows);
        cmd.finish().unwrap();
        let cmd = d.begin().unwrap().with_independent_rows(true);
        cmd.dispatch(
            "linear",
            &[&w.buffer, &x, &b],
            &[k as u32, n as u32, rows as u32, 0, 1f32.to_bits()],
            [n.div_ceil(4), rows, 1],
            128,
        );
        cmd.dispatch(
            "q4b_round",
            &[&b],
            &[(rows * n) as u32],
            [(rows * n).div_ceil(256), 1, 1],
            256,
        );
        cmd.finish().unwrap();
        let expected = unsafe { b.read_u32(rows * n + 32) };
        assert_eq!(
            unsafe { a.read_u32(rows * n + 32) },
            expected,
            "router rows {rows}"
        );
        let modes = [
            ("q4b_router_r8", 8, 1),
            ("q4b_router_r4c4", 4, 4),
            ("q4b_router_r8c4", 8, 4),
            ("q4b_router_r16c2", 16, 2),
            ("q4b_router_r16c4", 16, 4),
            ("q4b_router_r2c4", 2, 4),
            ("q4b_router_r2c8", 2, 8),
            ("q4b_router_r1c8", 1, 8),
            ("q4b_router_r4c2", 4, 2),
            ("q4b_router_r1", 1, 1),
            ("q4b_router_r4", 4, 1),
            ("q4b_router_b1c1u16", 1, 1),
            ("q4b_router_b1c1u8", 1, 1),
            ("q4b_router_b2c1u16", 2, 1),
            ("q4b_router_b4c1u8", 4, 1),
            ("q4b_router_b4c1u16", 4, 1),
            ("q4b_router_b4c2u8", 4, 2),
            ("q4b_router_b4c4u4", 4, 4),
            ("q4b_router_b4c4u8", 4, 4),
            ("q4b_router_b8c4u4", 8, 4),
            ("q4b_router_b8c8u2", 8, 8),
            ("q4b_router_b8c8u4", 8, 8),
        ];
        let mut times = vec![Vec::<f64>::new(); modes.len()];
        for round in 0..if measure { 7 } else { 1 } {
            for i in 0..modes.len() {
                let mode = (i + round) % modes.len();
                let (name, reuse, cols) = modes[mode];
                unsafe {
                    a.write_u32(&vec![f32::NAN.to_bits(); rows * n + 32]);
                }
                let cmd = d.begin().unwrap();
                let repeats = if measure { 32 } else { 1 };
                for _ in 0..repeats {
                    cmd.dispatch(
                        name,
                        &[&w.buffer, &x, &a],
                        &[k as u32, n as u32, rows as u32],
                        [n.div_ceil(4 * cols), rows.div_ceil(reuse), 1],
                        128,
                    );
                }
                let gpu = cmd.finish().unwrap();
                let got = unsafe { a.read_u32(rows * n + 32) };
                let mismatch = got.iter().zip(&expected).position(|(a, b)| a != b);
                assert!(
                    mismatch.is_none(),
                    "router {name} rows={rows} first mismatch={mismatch:?}"
                );
                if round > 0 {
                    times[mode].push(gpu / repeats as f64);
                }
            }
        }
        if measure {
            eprintln!(
                "QWEN4_ROUTER_COST {}",
                serde_json::json!({"rows":rows,"modes":modes,"gpu_seconds":times})
            );
        }
    }
}

#[test]
fn qwen4_router_matrix_tracks_vector_and_masks() {
    qwen4_router_matrix(false);
}

#[test]
#[ignore = "isolated router GPU cost, not serving performance"]
fn qwen4_router_matrix_cost() {
    qwen4_router_matrix(true);
}

/// q4b_router_mm (sequential-K matmul2d) against the lane-walk router: the
/// two contractions round to the same BF16 logit almost everywhere and never
/// more than one BF16 step apart; unmasked rows are never written.
fn qwen4_router_matrix(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(256 << 20), 256 << 20).unwrap();
    let (k, n) = (2048usize, 256usize);
    let mut seed = 0x2545_f491u32;
    let mut normal = move |scale: f32| {
        let mut sum = 0.;
        for _ in 0..4 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            sum += (seed >> 8) as f32 / 16777216. - 0.5;
        }
        half::bf16::from_f32(sum * scale).to_f32()
    };
    let w = d
        .upload(
            &(0..k * n)
                .flat_map(|_| normal(0.1).to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    for rows in if measure {
        vec![1024usize, 2048]
    } else {
        vec![37, 1024]
    } {
        let x = d
            .upload(
                &(0..rows * k)
                    .flat_map(|_| normal(2.).to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let vector = d.alloc(rows * n * 4).unwrap();
        let matrix = d.alloc(rows * n * 4).unwrap();
        // Every third row stays vector-class: the matrix kernel must skip it.
        let mut p = vec![k as u32, n as u32, rows as u32];
        p.extend((0..rows.div_ceil(32)).map(|w| {
            (0..32)
                .filter(|b| (w * 32 + b) % 3 != 0)
                .fold(0u32, |m, b| m | 1 << b)
        }));
        let reps = if measure { 16 } else { 1 };
        let mut times = [0f64; 2];
        for round in 0..if measure { 5 } else { 1 } {
            unsafe { matrix.write_u32(&vec![f32::NAN.to_bits(); rows * n]) };
            let cmd = d.begin().unwrap();
            for _ in 0..reps {
                cmd.dispatch(
                    "q4b_router_b8c4u4",
                    &[&w, &x, &vector],
                    &[k as u32, n as u32, rows as u32],
                    [n.div_ceil(16), rows.div_ceil(8), 1],
                    128,
                );
            }
            let t0 = cmd.finish().unwrap();
            let cmd = d.begin().unwrap();
            for _ in 0..reps {
                cmd.dispatch(
                    "q4b_router_mm",
                    &[&w, &x, &matrix],
                    &p,
                    [n / 64, rows.div_ceil(32), 1],
                    128,
                );
            }
            let t1 = cmd.finish().unwrap();
            if round > 0 {
                times[0] += t0 / reps as f64;
                times[1] += t1 / reps as f64;
            }
        }
        let a = unsafe { vector.read_f32(0, rows * n) };
        let b = unsafe { matrix.read_f32(0, rows * n) };
        let (mut differ, mut compared) = (0usize, 0usize);
        for r in 0..rows {
            for c in 0..n {
                let (u, v) = (a[r * n + c], b[r * n + c]);
                if r % 3 == 0 {
                    assert!(v.is_nan(), "vector-class row {r} written");
                    continue;
                }
                compared += 1;
                if u.to_bits() != v.to_bits() {
                    differ += 1;
                    let step = (half::bf16::from_f32(u).to_bits() as i32
                        - half::bf16::from_f32(v).to_bits() as i32)
                        .abs();
                    // Near-cancelling logits may differ by more than one
                    // step of their own (tiny) magnitude.
                    assert!(
                        step <= 1 || (u - v).abs() < 1e-3,
                        "row {r} col {c}: {u} vs {v}"
                    );
                }
            }
        }
        assert!(
            differ * 50 < compared,
            "{differ} of {compared} logits differ"
        );
        eprintln!(
            "QWEN4_ROUTER_MATRIX rows={rows} differ={differ}/{compared}{}",
            if measure {
                format!(
                    " vector={:.1}us matrix={:.1}us",
                    times[0] * 1e6 / 4.,
                    times[1] * 1e6 / 4.
                )
            } else {
                String::new()
            }
        );
    }
}

#[test]
fn qwen4_joined_qkv_z_preserves_offsets_tails_and_decode_contract() {
    use super::super::affine;
    let d = MetalDevice::new_qwen4_planned(Some(256 << 20), 256 << 20).unwrap();
    let scratch = d.alloc(affine::workspace_bytes(1024)).unwrap();
    let weights = [8192, 4096].map(|n| {
        let k = 2048;
        let mut bytes = (0..k * n / 2)
            .map(|i| (i * 37 + i / 137 + 19) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            bytes.extend((0..k * n / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    -0.04 + (i % 17) as f32 * 0.001
                } else {
                    0.002 + (i % 31) as f32 * 0.00002
                })
                .to_le_bytes()
            }));
        }
        Weight {
            buffer: d.upload(&bytes).unwrap(),
            ty: affine::A4G64,
            k,
            n,
        }
    });
    for rows in [65, 130, 513, 1024] {
        let x = d
            .upload(
                &(0..rows * 2048)
                    .flat_map(|i| {
                        half::bf16::from_f32((i % 137) as f32 / 97. - 0.7)
                            .to_f32()
                            .to_le_bytes()
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let actual = weights
            .each_ref()
            .map(|w| d.alloc((rows * w.n + 32) * 4).unwrap());
        let expected = weights
            .each_ref()
            .map(|w| d.alloc((rows * w.n + 32) * 4).unwrap());
        for (i, w) in weights.iter().enumerate() {
            unsafe {
                actual[i].write_u32(&vec![f32::NAN.to_bits(); rows * w.n + 32]);
                expected[i].write_u32(&vec![f32::NAN.to_bits(); rows * w.n + 32]);
            }
        }
        // Decode remains vector while prompt rows use their logical plan,
        // including a physical tail that does not fill the tensor tile.
        let spans = [(0, 1, 1), (1, rows - 1, 1024)];
        let cmd = d
            .begin()
            .unwrap()
            .with_projection_workspace(&scratch)
            .with_projection_rows(&spans);
        affine::project_group(
            &cmd,
            &[(&weights[0], &actual[0]), (&weights[1], &actual[1])],
            &x,
            rows,
        );
        cmd.finish().unwrap();
        let cmd = d
            .begin()
            .unwrap()
            .with_projection_workspace(&scratch)
            .with_projection_rows(&spans);
        for (w, y) in weights.iter().zip(&expected) {
            affine::project(&cmd, w, &x, y, rows);
        }
        cmd.finish().unwrap();
        for (i, w) in weights.iter().enumerate() {
            let a = unsafe { actual[i].read_u32(rows * w.n + 32) };
            let b = unsafe { expected[i].read_u32(rows * w.n + 32) };
            let mismatch = a.iter().zip(&b).position(|(a, b)| a != b);
            assert!(
                mismatch.is_none(),
                "joined projection {i}, rows {rows}, first mismatch {mismatch:?}"
            );
        }
    }
}

#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL and PADDOCK_QWEN4_REFERENCE; full checkpoint expert-fusion diagnostic"]
fn qwen4_expert_prefill_fusion_matches_full_logits() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let reference: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("PADDOCK_QWEN4_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    for case in [1, 6] {
        let tokens = reference["cases"][case]["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect::<Vec<_>>();
        let mut baseline = Vec::new();
        for mode in [0, 1, 2, 0, 1, 2] {
            m.reset();
            m.prefix = prefix::PrefixCache::default();
            super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(mode));
            let start = std::time::Instant::now();
            let mut logits = m.prefill(0, &tokens).unwrap();
            let prefill_ms = start.elapsed().as_secs_f64() * 1000.;
            let mut outputs = vec![logits.clone()];
            for _ in 0..16 {
                logits = m.forward(greedy(&logits)).unwrap();
                outputs.push(logits.clone());
            }
            super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(0));
            eprintln!(
                "QWEN4_EXPERT_FUSION case={case} mode={mode} prefill_ms={prefill_ms:.3} total_ms={:.3}",
                start.elapsed().as_secs_f64() * 1000.
            );
            if baseline.is_empty() {
                baseline = outputs;
            } else {
                let mismatch =
                    outputs
                        .iter()
                        .zip(&baseline)
                        .enumerate()
                        .find_map(|(step, (a, b))| {
                            a.iter()
                                .zip(b)
                                .position(|(a, b)| a != b)
                                .map(|column| (step, column))
                        });
                assert!(
                    mismatch.is_none(),
                    "expert fusion full logits case={case} mode={mode}, first mismatch {mismatch:?}"
                );
            }
        }
    }
}

#[test]
fn qwen4_cooperative_hc_preserves_lane_order_and_guards() {
    qwen4_cooperative_hc(false);
}

#[test]
#[ignore = "isolated GPU execution cost, not serving performance"]
fn qwen4_cooperative_hc_execution_cost() {
    qwen4_cooperative_hc(true);
}

fn qwen4_cooperative_hc(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(64 << 20), 64 << 20).unwrap();
    let k = 8192;
    let weights = [256, 4].map(|n| {
        let mut raw = (0..k * n / 2)
            .map(|i| (i * 37 + i / 137 + 19) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            raw.extend((0..k * n / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    -0.04 + (i % 17) as f32 * 0.001
                } else {
                    0.002 + (i % 31) as f32 * 0.00002
                })
                .to_le_bytes()
            }));
        }
        d.upload(&raw).unwrap()
    });
    for rows in [1, 2, 4, 8] {
        let x = d
            .upload(
                &(0..rows * k)
                    .flat_map(|i| {
                        half::bf16::from_f32(
                            ((i % 137) as f32 / 97. - 0.7) * 2f32.powi((i % 13) as i32 - 6),
                        )
                        .to_f32()
                        .to_le_bytes()
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let outputs = [256, 4].map(|n| d.alloc((rows * n + 32) * 4).unwrap());
        let mut expected: Option<Vec<u32>> = None;
        let mut times: [Vec<f64>; 2] = Default::default();
        for round in 0..if measure { 7 } else { 1 } {
            for i in 0..2 {
                let mode = (round + i) % 2;
                for (y, n) in outputs.iter().zip([256, 4]) {
                    unsafe {
                        y.write_u32(&vec![f32::NAN.to_bits(); rows * n + 32]);
                    }
                }
                let cmd = d.begin().unwrap();
                let repeats = if measure { 64 } else { 1 };
                for _ in 0..repeats {
                    cmd.dispatch(
                        if mode == 0 {
                            "q4a_hc_down_vector"
                        } else {
                            "q4a_hc_down_cooperative"
                        },
                        &[&weights[0], &weights[1], &x, &outputs[0], &outputs[1]],
                        &[rows as u32],
                        [260, rows, 1],
                        if mode == 0 { 32 } else { 128 },
                    );
                }
                let gpu = cmd.finish().unwrap();
                let got = outputs
                    .iter()
                    .zip([256, 4])
                    .flat_map(|(y, n)| unsafe { y.read_u32(rows * n + 32) })
                    .collect::<Vec<_>>();
                if let Some(expected) = &expected {
                    let mismatch = got.iter().zip(expected).position(|(a, b)| a != b);
                    assert!(
                        mismatch.is_none(),
                        "HC rows={rows} mode={mode} first mismatch={mismatch:?}"
                    );
                } else {
                    expected = Some(got);
                }
                if round > 0 {
                    times[mode].push(gpu / repeats as f64);
                }
            }
        }
        if measure {
            eprintln!(
                "QWEN4_HC_COST {}",
                serde_json::json!({"rows":rows,"gpu_seconds":times})
            );
        }
    }
}

/// Per-dispatch GPU cost of a chain of tiny dispatches: serial encoder,
/// concurrent encoder with a barrier after each dispatch, and concurrent
/// without barriers. Diagnostic for decode's ~600 small dependent launches.
#[test]
#[ignore = "GPU dispatch overhead diagnostic"]
fn qwen4_dispatch_encoder_modes() {
    use crate::device::CONCURRENT_ENCODER_FOR_TEST;
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let w = d.upload(&vec![1u8; 1 << 20]).unwrap();
    let sink = d.alloc(64).unwrap();
    for bytes in [1024usize, 1 << 20] {
        for groups in [1usize, 64] {
            let mut line = format!("QWEN4_DISPATCH bytes={bytes} groups={groups}");
            for mode in [0u8, 1, 2] {
                CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(mode));
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let cmd = d.begin().unwrap();
                    for _ in 0..600 {
                        cmd.dispatch(
                            "q4x_touch",
                            &[&w, &sink],
                            &[bytes as u32, 7],
                            [groups, 1, 1],
                            128,
                        );
                    }
                    best = best.min(cmd.finish().unwrap());
                }
                line += &format!(" mode{mode}={:.2}us", best / 600. * 1e6);
            }
            CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(0));
            eprintln!("{line}");
        }
    }
}

/// Decode-step anatomy: host wall per step versus the command buffer's own
/// GPU span. The difference is host encoding, submission latency, the logits
/// readback and the host argmax that a synchronous step serializes with the
/// GPU. Diagnostic only; not a serving rate.
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint decode-step timing"]
fn qwen4_decode_step_anatomy() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    // QWEN4_DECODE_PROMPT picks the context length (default: the short cell).
    let length = std::env::var("QWEN4_DECODE_PROMPT").map_or(76u32, |v| v.parse().unwrap());
    if std::env::var("QWEN4_SPLIT_LAYERS").is_ok() {
        super::forward::LAYER_FUSION_FOR_TEST.with(|v| v.set(false));
    }
    if std::env::var("QWEN4_SPLIT_PROJECTIONS").is_ok() {
        super::super::affine::VECTOR_SET_FOR_TEST.with(|v| v.set(false));
    }
    let prompt = (0..length)
        .map(|i| 1000 + (i * 37) % 90000)
        .collect::<Vec<_>>();
    for &rows in &[1usize, 4] {
        m.reset();
        let mut tokens = vec![0u32; rows];
        // QWEN4_DECODE_DISTINCT: a different prompt per slot (distinct
        // routes, as the HTTP cells have) instead of one shared prompt.
        let distinct = std::env::var("QWEN4_DECODE_DISTINCT").is_ok();
        for slot in 0..rows {
            let own = prompt
                .iter()
                .map(|&t| {
                    if distinct && slot > 0 {
                        1000 + (t * 37 + slot as u32 * 1013) % 90000
                    } else {
                        t
                    }
                })
                .collect::<Vec<_>>();
            let logits = m.prefill(slot, &own).unwrap();
            tokens[slot] = greedy(&logits);
        }
        let (mut walls, mut gpus, mut reads) = (Vec::new(), Vec::new(), Vec::new());
        // QWEN4_DECODE_AB=<toggle>: alternate a test seam per step and report
        // both medians (same process, same clocks).
        let ab = std::env::var("QWEN4_DECODE_AB").ok();
        let mut alt = Vec::new();
        for step in 0..192 {
            if step >= 96 && ab.is_none() {
                break;
            }
            let on = step % 2 == 0;
            match ab.as_deref() {
                Some("commit") => super::super::residual::HC_COMMIT_FOR_TEST.with(|v| v.set(on)),
                Some("fma") => super::super::affine::FMA_ROWS_FOR_TEST.with(|v| v.set(on)),
                // hc4 / hc2: q4a_hc_norm_down with 4 or 2 columns per group
                Some("hc4") => super::super::residual::HC_NORM_COLUMNS_FOR_TEST
                    .with(|v| v.set(if on { 4 } else { 8 })),
                Some("commit4") => super::super::residual::HC_COMMIT_ROWS_FOR_TEST
                    .with(|v| v.set(if on { 4 } else { 1 })),
                // concbar: concurrent encoder, buffer barrier after every dispatch
                Some("concbar") => crate::device::CONCURRENT_ENCODER_FOR_TEST
                    .with(|v| v.set(if on { 1 } else { 0 })),
                // concfree: concurrent, no barriers (diagnostic upper bound, garbage outputs)
                Some("concfree") => crate::device::CONCURRENT_ENCODER_FOR_TEST
                    .with(|v| v.set(if on { 2 } else { 0 })),
                // hazard: concurrent encoder, barriers only on binding conflicts
                Some("hazard") => crate::device::CONCURRENT_ENCODER_FOR_TEST
                    .with(|v| v.set(if on { 3 } else { 0 })),
                Some("headprep") => super::super::affine::HEAD_PREP_FOR_TEST.with(|v| v.set(on)),
                Some("slice") => super::super::affine::SLICE_ROWS_FOR_TEST.with(|v| v.set(on)),
                Some("uprows") => super::super::residual::HC_UP_ROWS_FOR_TEST.with(|v| v.set(on)),
                Some("upearly") => super::super::residual::HC_UP_EARLY_FOR_TEST.with(|v| v.set(on)),
                Some("hcks") => super::super::residual::HC_KSPLIT_FOR_TEST.with(|v| v.set(on)),
                Some("prologue") => super::super::qsa::DECODE_PROLOGUE_FOR_TEST.with(|v| v.set(on)),
                Some("scoredec") => super::super::qsa::SCORE_DEC_FOR_TEST.with(|v| v.set(on)),
                Some("status32") => {
                    super::super::residual::STATUS_NORM_F32_FOR_TEST.with(|v| v.set(on))
                }
                Some("foldnorm") => super::super::residual::FOLD_NORM_FOR_TEST.with(|v| v.set(on)),
                Some("widenorm") => super::super::residual::WIDE_NORM_FOR_TEST.with(|v| v.set(on)),
                Some("down512") => super::super::residual::HC_DOWN_THREADS_FOR_TEST
                    .with(|v| v.set(if on { 512 } else { 128 })),
                Some("upc2") => super::super::residual::HC_UP_COLUMNS_FOR_TEST
                    .with(|v| v.set(if on { 2 } else { 4 })),
                Some("routejoin") => super::super::moe::ROUTER_ROUTE_FOR_TEST.with(|v| v.set(on)),
                Some("hc2") => super::super::residual::HC_NORM_COLUMNS_FOR_TEST
                    .with(|v| v.set(if on { 2 } else { 8 })),
                // skip:a,b: "on" steps drop dispatches named a*, b* (marginal
                // cost of those kernels in the real stream; outputs garbage).
                Some(x) if x.starts_with("skip:") => {
                    crate::device::SKIP_DISPATCH_FOR_TEST.with(|v| {
                        *v.borrow_mut() = if on {
                            x[5..].split(',').map(str::to_owned).collect()
                        } else {
                            Vec::new()
                        }
                    })
                }
                _ => {}
            }
            let positions = (0..rows)
                .map(|s| m.slots[s].length as u32)
                .collect::<Vec<_>>();
            let trace = step == 40 && std::env::var("QWEN4_DECODE_TRACE").is_ok();
            if trace && std::env::var("QWEN4_DECODE_TRACE").unwrap() == "hazard" {
                crate::device::CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(3));
            }
            if trace {
                crate::device::TRACE_DISPATCH_FOR_TEST.with(|v| *v.borrow_mut() = Some(Vec::new()));
            }
            let start = std::time::Instant::now();
            let out = m.forward_batch(&tokens, &positions).unwrap();
            let wall = start.elapsed().as_secs_f64();
            if trace {
                crate::device::CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(0));
                for line in
                    crate::device::TRACE_DISPATCH_FOR_TEST.with(|v| v.borrow_mut().take().unwrap())
                {
                    eprintln!("QWEN4_TRACE rows={rows} {line}");
                }
            }
            let pick = std::time::Instant::now();
            for slot in 0..rows {
                tokens[slot] = greedy(&out[slot * VOCAB..(slot + 1) * VOCAB]);
            }
            reads.push(pick.elapsed().as_secs_f64() * 1e3);
            walls.push(wall * 1e3);
            if ab.is_some() && !on {
                alt.push(m.last_gpu_seconds * 1e3);
            } else {
                gpus.push(m.last_gpu_seconds * 1e3);
            }
        }
        if ab.is_some() {
            let mut a = gpus.clone();
            a.sort_by(f64::total_cmp);
            alt.sort_by(f64::total_cmp);
            eprintln!(
                "QWEN4_DECODE_AB rows={rows} on_ms={:.4} off_ms={:.4} hazard_stats={:?}",
                a[a.len() / 2],
                alt[alt.len() / 2],
                crate::device::HAZARD_STATS_FOR_TEST.with(|v| v.replace((0, 0)))
            );
            crate::device::CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(0));
            super::super::residual::HC_COMMIT_FOR_TEST.with(|v| v.set(true));
            super::super::affine::FMA_ROWS_FOR_TEST.with(|v| v.set(true));
            crate::device::SKIP_DISPATCH_FOR_TEST.with(|v| v.borrow_mut().clear());
            super::super::qsa::DECODE_PROLOGUE_FOR_TEST.with(|v| v.set(true));
        }
        let median = |v: &mut Vec<f64>| {
            let v = &mut v[16..];
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        eprintln!(
            "QWEN4_DECODE_ANATOMY {}",
            serde_json::json!({"rows": rows, "wall_ms": median(&mut walls), "gpu_ms": median(&mut gpus), "host_argmax_ms": median(&mut reads)})
        );
    }
}

/// q4x_sample_rows against host semantics: greedy keeps the lowest index on
/// ties (also across SIMD groups and chunk owners), a categorical row with a
/// clearly separated quantile picks the host walk's token, u=0 picks the
/// first token with mass, a cold (all-but-one -inf) row degenerates to the
/// argmax, host rows (mode 0) are left untouched, and the pipe destinations
/// receives the pick (at the plan's slot) only when enabled.
#[test]
fn qwen4_device_sampler_matches_host_semantics() {
    let d = MetalDevice::new_qwen4_planned(Some(64 << 20), 64 << 20).unwrap();
    let n = VOCAB;
    let mut rows = Vec::new();
    // 0: ties at 70001 and 200000 (different SIMD groups) -> 70001
    let mut r = vec![-3.0f32; n];
    r[200000] = 5.0;
    r[70001] = 5.0;
    rows.push((r, [1u32, 0, 0, 0], 70001u32));
    // 1: tie inside one thread's strided walk -> lower index
    let mut r = vec![0.0f32; n];
    r[1024 * 7 + 3] = 2.0;
    r[3] = 2.0;
    rows.push((r, [1, 0, 0, 1], 3));
    // 2: categorical, three massive tokens at 10, 100000, 248000 (equal mass
    // after scaling); u = 0.5 lands squarely in the middle one
    let mut r = vec![-1.0e30f32; n];
    for i in [10, 100000, 248000] {
        r[i] = 40.0;
    }
    rows.push((r, [2, 0.5f32.to_bits(), 0.5f32.to_bits(), 2], 100000));
    // 3: categorical u = 0 -> first token with mass
    let mut r = vec![-1.0e30f32; n];
    for i in [77, 1234, 99999] {
        r[i] = 1.0;
    }
    rows.push((r, [2, 1.0f32.to_bits(), 0.0f32.to_bits(), 3], 77));
    // 4: categorical at the top quantile, u just below one
    rows.push((
        rows[3].0.clone(),
        [2, 1.0f32.to_bits(), 0.999f32.to_bits(), u32::MAX],
        99999,
    ));
    // 5: -inf everywhere but one token: argmax fallback
    let mut r = vec![f32::NEG_INFINITY; n];
    r[123456] = 0.0;
    rows.push((
        r,
        [2, 2.0f32.to_bits(), 0.25f32.to_bits(), u32::MAX],
        123456,
    ));
    // 6: host row - never written
    rows.push((vec![0.0f32; n], [0, 0, 0, 0], u32::MAX - 1));
    let m = rows.len();
    let logits = d
        .upload(
            &rows
                .iter()
                .flat_map(|r| r.0.iter().flat_map(|v| v.to_le_bytes()))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let plans = d
        .upload(
            &rows
                .iter()
                .flat_map(|r| r.1.iter().flat_map(|v| v.to_le_bytes()))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    for pipe in [0u32, 1] {
        let out = d.alloc(m * 4).unwrap();
        let next = d.alloc(m * 4).unwrap();
        unsafe {
            out.write_u32(&vec![u32::MAX - 1; m]);
            next.write_u32(&vec![u32::MAX - 1; m]);
        }
        let cmd = d.begin().unwrap();
        cmd.dispatch(
            "q4x_sample_rows",
            &[&logits, &plans, &out, &next],
            &[n as u32, pipe],
            [m, 1, 1],
            1024,
        );
        cmd.finish().unwrap();
        let got = unsafe { out.read_u32(m) };
        let expected = rows.iter().map(|r| r.2).collect::<Vec<_>>();
        assert_eq!(got, expected, "pipe={pipe}");
        let next = unsafe { next.read_u32(m) };
        let mut want = vec![u32::MAX - 1; m];
        if pipe == 1 {
            for r in &rows {
                if matches!(r.1[0], 1 | 2) && r.1[3] != u32::MAX {
                    want[r.1[3] as usize] = r.2;
                }
            }
        }
        assert_eq!(next, want, "next ids pipe={pipe}");
    }
}

/// Live model: device-greedy decode (forward_batch_sampled) emits exactly the
/// host-greedy stream (forward_batch + host argmax), one and four rows.
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint device-sampling parity"]
fn qwen4_device_greedy_matches_host_greedy() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    for rows in [1usize, 4] {
        let prompts = (0..rows)
            .map(|s| {
                (0..60 + 7 * s as u32)
                    .map(|i| 1000 + (i * 37 + s as u32 * 11) % 9000)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut streams = Vec::new();
        for device in [false, true] {
            m.reset();
            let mut tokens = (0..rows)
                .map(|s| greedy(&m.prefill(s, &prompts[s]).unwrap()))
                .collect::<Vec<_>>();
            let mut stream = vec![tokens.clone()];
            let started = std::time::Instant::now();
            for _ in 0..64 {
                let positions = (0..rows)
                    .map(|s| m.slots[s].length as u32)
                    .collect::<Vec<_>>();
                if device {
                    let plans =
                        vec![RowSample::Device(paddock_engine::sampler::DevicePlan::Greedy); rows];
                    let step = m
                        .forward_batch_sampled(&tokens, &positions, &plans)
                        .unwrap();
                    assert!(step.host_rows.is_empty());
                    tokens = step.ids;
                } else {
                    let out = m.forward_batch(&tokens, &positions).unwrap();
                    tokens = (0..rows)
                        .map(|s| greedy(&out[s * VOCAB..(s + 1) * VOCAB]))
                        .collect();
                }
                stream.push(tokens.clone());
            }
            eprintln!(
                "QWEN4_DEVICE_GREEDY {}",
                serde_json::json!({"rows": rows, "device": device, "ms_per_step": started.elapsed().as_secs_f64() * 1000. / 64.})
            );
            streams.push(stream);
        }
        assert_eq!(
            streams[0], streams[1],
            "device greedy diverged at rows={rows}"
        );
    }
}

/// Live model: the decode pipe emits exactly the classic device-greedy
/// stream at one and four rows, a row planned as a hole mid-pipe drops out
/// without disturbing the others, and the model is healthy and positioned
/// correctly after the drain.
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint decode pipe parity"]
fn qwen4_decode_pipe_matches_classic_ticks() {
    use paddock_engine::sampler::DevicePlan;
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    assert!(m.supports_decode_pipe());
    const STEPS: usize = 64;
    for (rows, drop_at) in [(1usize, None), (4, None), (4, Some(21usize))] {
        let prompts = (0..rows)
            .map(|s| {
                (0..60 + 7 * s as u32)
                    .map(|i| 1000 + (i * 37 + s as u32 * 11) % 9000)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let start = |m: &mut FlashNext| {
            m.reset();
            (0..rows)
                .map(|s| greedy(&m.prefill(s, &prompts[s]).unwrap()))
                .collect::<Vec<_>>()
        };
        let greedy_plans = |live: &dyn Fn(usize) -> bool| {
            (0..rows)
                .map(|s| {
                    if live(s) {
                        RowSample::Device(DevicePlan::Greedy)
                    } else {
                        RowSample::Hole
                    }
                })
                .collect::<Vec<_>>()
        };
        // classic: one forward_batch_sampled per tick
        let first = start(&mut m);
        let mut tokens = first.clone();
        let mut classic = Vec::new();
        let t0 = std::time::Instant::now();
        for _ in 0..STEPS {
            let positions = (0..rows)
                .map(|s| m.slots[s].length as u32)
                .collect::<Vec<_>>();
            tokens = m
                .forward_batch_sampled(&tokens, &positions, &greedy_plans(&|_| true))
                .unwrap()
                .ids;
            classic.push(tokens.clone());
        }
        let classic_ms = t0.elapsed().as_secs_f64() * 1000. / STEPS as f64;
        // pipe
        assert_eq!(start(&mut m), first);
        let positions = (0..rows)
            .map(|s| m.slots[s].length as u32)
            .collect::<Vec<_>>();
        let t0 = std::time::Instant::now();
        m.decode_pipe_begin(&first, &positions, &greedy_plans(&|_| true))
            .unwrap();
        assert!(
            m.forward_batch(&first, &positions).is_err(),
            "pipe must fence other calls"
        );
        let mut piped = Vec::new();
        for t in 1..STEPS {
            let live = |s: usize| drop_at.is_none_or(|d| t < d || s != 2);
            piped.push(m.decode_pipe_next(&greedy_plans(&live)).unwrap());
        }
        piped.push(m.decode_pipe_drain().unwrap());
        let pipe_ms = t0.elapsed().as_secs_f64() * 1000. / STEPS as f64;
        eprintln!(
            "QWEN4_DECODE_PIPE {}",
            serde_json::json!({"rows": rows, "drop_at": drop_at, "classic_ms": classic_ms, "pipe_ms": pipe_ms})
        );
        for t in 0..STEPS {
            for s in 0..rows {
                // tick t's ids carry slot 2 only while it was still planned
                let expect = if drop_at.is_some_and(|d| s == 2 && t >= d) {
                    0
                } else {
                    classic[t][s]
                };
                assert_eq!(
                    piped[t][s], expect,
                    "rows={rows} drop={drop_at:?} tick={t} slot={s}"
                );
            }
        }
        for s in 0..rows {
            let ticks = if drop_at.is_some() && s == 2 {
                drop_at.unwrap()
            } else {
                STEPS
            };
            assert_eq!(
                m.slots[s].length,
                prompts[s].len() + ticks,
                "slot {s} length"
            );
        }
        // healthy and usable after the drain
        let positions = (0..rows)
            .map(|s| m.slots[s].length as u32)
            .collect::<Vec<_>>();
        let last = piped[STEPS - 1].clone();
        m.forward_batch_sampled(
            &last,
            &positions,
            &greedy_plans(&|s| drop_at.is_none() || s != 2),
        )
        .unwrap();
    }
}

/// Prompt-row DeltaNet gate projections (k=2048, n=32: vector contract at
/// every row count) on the row-sharing vector schedules: bit-identical to
/// q4a_mvx_o1u4 per row, and their GPU time at prompt sizes.
#[test]
#[ignore = "isolated GPU timing of the prompt gate projection"]
fn qwen4_prompt_gate_schedules() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let (k, n) = (2048usize, 32usize);
    let mut data = (0..k * n / 2)
        .map(|i| ((i * 2654435761usize) >> 7) as u8)
        .collect::<Vec<_>>();
    for bias in [false, true] {
        data.extend((0..k * n / 64).flat_map(|i| {
            let v = if bias {
                (i % 41) as f32 * 0.003 - 0.06
            } else {
                0.004 + (i % 23) as f32 * 0.0007
            };
            half::bf16::from_f32(v).to_le_bytes()
        }));
    }
    let w = d.upload(&data).unwrap();
    for rows in [37usize, 1024, 2048] {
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
        let p = [k as u32, n as u32, rows as u32, 4, 64, 1, 0];
        // (kernel, outputs per SIMD, threads, rows per SIMD)
        let modes: &[(&str, usize, usize, usize)] = &[
            ("q4a_mvx_o1u4", 1, 128, 1),
            ("q4a_mvx_r4c1", 1, 128, 4),
            ("q4a_mvx_s2c2f", 2, 128, 2),
            ("q4a_mvx_s4c4f", 4, 64, 4),
            ("q4a_mvx_s4c2f", 2, 64, 4),
        ];
        let mut expected: Option<Vec<u32>> = None;
        let mut line = format!("QWEN4_PROMPT_GATE rows={rows}");
        for &(name, outputs, threads, per) in modes {
            let grid = [n.div_ceil(threads / 32 * outputs), rows.div_ceil(per), 1];
            let mut times = Vec::new();
            for round in 0..6 {
                unsafe { y.write_u32(&vec![f32::NAN.to_bits(); n * rows]) };
                let cmd = d.begin().unwrap();
                let reps = if round == 0 { 1 } else { 16 };
                for _ in 0..reps {
                    cmd.dispatch(name, &[&w, &x, &y], &p, grid, threads);
                }
                let gpu = cmd.finish().unwrap();
                if round > 0 {
                    times.push(gpu / reps as f64 * 1e6);
                }
            }
            let got = unsafe { y.read_u32(n * rows) };
            match &expected {
                None => expected = Some(got),
                Some(e) => assert!(got == *e, "{name} rows={rows} changed bits"),
            }
            times.sort_by(f64::total_cmp);
            line += &format!(" {name}={:.1}us", times[times.len() / 2]);
        }
        eprintln!("{line}");
    }
}

/// Decode matvec load schedules (qwen4exp_decode.metal) against the
/// production q4a_mv4_fast: bit-identical outputs at every decode shape, and
/// (measure) GPU time with distinct weights per dispatch so the system cache
/// cannot hold them - the decode regime, where each layer streams new bytes.
fn qwen4_matvec_schedules(measure: bool) {
    qwen4_matvec_schedules_rows(measure, 1);
    qwen4_matvec_schedules_rows(measure, 4);
    if !measure {
        qwen4_matvec_schedules_rows(false, 3);
    }
}
fn qwen4_matvec_schedules_rows(measure: bool, rows: usize) {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    // QWEN4_MATVEC_SHAPES=k:n,k:n overrides the measured shapes.
    let custom = std::env::var("QWEN4_MATVEC_SHAPES").ok().map(|v| {
        v.split(',')
            .map(|s| {
                let (k, n) = s.split_once(':').unwrap();
                (k.parse().unwrap(), n.parse().unwrap())
            })
            .collect::<Vec<(usize, usize)>>()
    });
    let shapes: &[(usize, usize)] = if let Some(c) = custom.as_deref() {
        c
    } else if measure {
        &[
            (2048, 8192),
            (4096, 2048),
            (2048, 4096),
            (512, 2048),
            (2048, 512),
            (2048, 640),
        ]
    } else {
        &[(2048, 8192), (4096, 2048), (512, 2048), (1536, 24)]
    };
    // (name, outputs per SIMD, threads, rows per group); 0 outputs = legacy grid
    let single: &[(&str, usize, usize)] = &[
        ("q4a_mv4_fast", 0, 128),
        ("q4a_mvx_o4u1", 4, 128),
        ("q4a_mvx_o2u1", 2, 128),
        ("q4a_mvx_o2u2", 2, 128),
        ("q4a_mvx_o1u1", 1, 128),
        ("q4a_mvx_o1u2", 1, 128),
        ("q4a_mvx_o1u4", 1, 128),
        ("q4a_mvx_o1u8", 1, 128),
        ("q4a_mvx_o1u4", 1, 64),
        ("q4a_mvx_o1u4", 1, 256),
        ("q4a_mvx_o1u2", 1, 256),
        ("q4a_mvx_o2u2", 2, 256),
        ("q4a_mvx_o2u4", 2, 128),
        ("q4a_mvx_o4u2", 4, 128),
        ("q4a_mvx_o4u4", 4, 128),
        ("q4a_mvx_o1u4f", 1, 128),
        ("q4a_mvx_o1u4f", 1, 64),
        ("q4a_mvx_o1u2f", 1, 128),
        ("q4a_mvx_o2u2f", 2, 128),
        ("q4a_mvx_o2u4f", 2, 128),
        ("q4a_mvx_o4u1f", 4, 128),
        ("q4a_mvx_o4u1f", 4, 64),
        ("q4a_mvx_o4u2f", 4, 128),
        ("q4a_mvx_o4u2f", 4, 64),
        ("q4a_mvx_o4u4f", 4, 128),
    ];
    let multi: &[(&str, usize, usize)] = &[
        ("q4a_mv4_fast_rows4", 0, 128),
        ("q4a_mvx_r4c1", 1, 128),
        ("q4a_mvx_r4c1", 1, 64),
        ("q4a_mvx_r4c1", 1, 256),
        ("q4a_mvx_r4c2", 2, 128),
        ("q4a_mvx_r4c2", 2, 64),
        ("q4a_mvx_r4c4", 4, 64),
        ("q4a_mvx_r2c1", 1, 128),
        ("q4a_mvx_r2c2", 2, 128),
        ("q4a_mvx_s4c1", 1, 128),
        ("q4a_mvx_s4c2", 2, 128),
        ("q4a_mvx_s4c2", 2, 64),
        ("q4a_mvx_s4c4", 4, 64),
        ("q4a_mvx_p4c1", 1, 128),
        ("q4a_mvx_p4c1", 1, 64),
        ("q4a_mvx_p4c2", 2, 128),
        ("q4a_mvx_p4c2", 2, 64),
        ("q4a_mvx_p4c4", 4, 64),
        ("q4a_mvx_p4c4", 4, 128),
        ("q4a_mvx_s2c1", 1, 128),
        ("q4a_mvx_p2c1", 1, 128),
        ("q4a_mvx_s4c1f", 1, 128),
        ("q4a_mvx_s4c2f", 2, 128),
        ("q4a_mvx_s4c2f", 2, 64),
        ("q4a_mvx_s4c4f", 4, 64),
        ("q4a_mvx_p4c1f", 1, 128),
        ("q4a_mvx_p4c2f", 2, 128),
        ("q4a_mvx_p4c2f", 2, 64),
        ("q4a_mvx_p4c4f", 4, 64),
        ("q4a_mvx_s2c2f", 2, 128),
        ("q4a_mvx_p2c2f", 2, 128),
        ("q4a_mvx_s4c1u4", 1, 128),
        ("q4a_mvx_s4c1u4", 1, 64),
        ("q4a_mvx_s4c1u2", 1, 128),
        ("q4a_mvx_s4c2u4", 2, 128),
        ("q4a_mvx_s4c2u4", 2, 64),
        ("q4a_mvx_s4c2u2", 2, 128),
        ("q4a_mvx_s2c2u4", 2, 128),
        ("q4a_mvx_s2c1u4", 1, 128),
        ("q4a_mvx_t4c1", 1, 256),
        ("q4a_mvx_t4c2", 2, 128),
        ("q4a_mvx_t4c2", 2, 256),
        ("q4a_mvx_t4c2", 2, 512),
        ("q4a_mvx_t4c4", 4, 256),
        ("q4a_mvx_t4c4", 4, 512),
        ("q4a_mvx_t2c2", 2, 256),
        ("q4a_mvx_o1u4_rx", 1, 128),
        ("q4a_mvx_o1u4_rx", 1, 64),
        ("q4a_mvx_o1u2_rx", 1, 128),
        ("q4a_mvx_o2u2_rx", 2, 128),
        ("q4a_mvx_o4u1_rx", 4, 64),
        ("q4a_mvx_o4u1_rx", 4, 128),
        ("q4a_mvx_o4u1_rxb", 4, 64),
        ("q4a_mvx_o1u4_rxb", 1, 128),
        ("q4a_mvx_o2u2_rxb", 2, 128),
    ];
    let modes = if rows == 1 { single } else { multi };
    for &(k, n) in shapes {
        let bytes = k * n / 2 + 2 * (k * n / 64) * 2;
        let copies = if measure { (320 << 20) / bytes + 1 } else { 1 };
        let weights = (0..copies)
            .map(|c| {
                let mut data = (0..k * n / 2)
                    .map(|i| ((i * 2654435761usize + c * 97) >> 7) as u8)
                    .collect::<Vec<_>>();
                for bias in [false, true] {
                    data.extend((0..k * n / 64).flat_map(|i| {
                        let v = if bias {
                            ((i * 31 + c) % 41) as f32 * 0.003 - 0.06
                        } else {
                            0.004 + ((i * 17 + c) % 23) as f32 * 0.0007
                        };
                        half::bf16::from_f32(v).to_le_bytes()
                    }));
                }
                d.upload(&data).unwrap()
            })
            .collect::<Vec<_>>();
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
        // The same BF16-valued inputs as BF16 (the *_rxb diagnostics).
        let xb = d
            .upload(
                &(0..k * rows)
                    .flat_map(|i| {
                        half::bf16::from_f32(
                            ((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 5),
                        )
                        .to_le_bytes()
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let y = d.alloc(n * rows * 4).unwrap();
        // q4a_mvx_prep's outputs for the prepared (q4a_mvx_p*) schedules.
        let prep_a = d.alloc(k * rows * 4).unwrap();
        let prep_s = d.alloc(k / 16 * rows * 4).unwrap();
        let prepare = |cmd: &crate::Commands<'_>| {
            cmd.dispatch(
                "q4a_mvx_prep",
                &[&x, &prep_a, &prep_s],
                &[k as u32, rows as u32],
                [(k / 16 * rows).div_ceil(64), 1, 1],
                64,
            );
        };
        let run =
            |name: &str, outputs: usize, threads: usize, copy: usize, cmd: &crate::Commands<'_>| {
                let per = if name.contains("_r2")
                    || name.contains("_s2")
                    || name.contains("_p2")
                    || name.contains("_t2")
                {
                    2
                } else if rows > 1 {
                    4
                } else {
                    1
                };
                let (groups, threads) = if outputs == 0 {
                    (n.div_ceil(if rows > 1 { 8 } else { 16 }), 128)
                } else {
                    (n.div_ceil(threads / 32 * outputs), threads)
                };
                let grid = if name.ends_with("_rx") || name.ends_with("_rxb") {
                    [rows, groups, 1]
                } else {
                    [groups, if rows > 1 { rows.div_ceil(per) } else { 1 }, 1]
                };
                let p = [k as u32, n as u32, rows as u32, 4, 64, 1, 0];
                if name.starts_with("q4a_mvx_p") {
                    cmd.dispatch(
                        name,
                        &[&weights[copy], &prep_a, &prep_s, &y],
                        &p,
                        grid,
                        threads,
                    );
                } else if name.ends_with("_rxb") {
                    cmd.dispatch(name, &[&weights[copy], &xb, &y], &p, grid, threads);
                } else {
                    cmd.dispatch(name, &[&weights[copy], &x, &y], &p, grid, threads);
                }
            };
        let cmd = d.begin().unwrap();
        for _ in 0..rows {
            // singleton contract per row: the batch must not change any row
        }
        let mut expected = Vec::new();
        for r in 0..rows {
            let cmd2 = d.begin().unwrap();
            cmd2.dispatch(
                "q4a_mv4_fast",
                &[&weights[copies - 1], &x, &y],
                &[k as u32, n as u32, 1, 4, 64, 1, r as u32],
                [n.div_ceil(16), 1, 1],
                128,
            );
            cmd2.finish().unwrap();
            expected.extend(unsafe { y.read_f32(r * n, n) }.iter().map(|v| v.to_bits()));
        }
        cmd.finish().unwrap();
        let mut times = vec![Vec::<f64>::new(); modes.len()];
        // QWEN4_MATVEC_CONCURRENT: independent copies overlap (concurrent
        // encoder, no barriers) - MLX's graph-of-independent-ops timing.
        if measure && std::env::var("QWEN4_MATVEC_CONCURRENT").is_ok() {
            crate::device::CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(2));
        }
        for round in 0..if measure { 5 } else { 1 } {
            for i in 0..modes.len() {
                let mode = (i + round) % modes.len();
                let (name, outputs, threads) = modes[mode];
                unsafe { y.write_u32(&vec![f32::NAN.to_bits(); n * rows]) };
                let cmd = d.begin().unwrap();
                // One preparation per command, as one per decode input; its
                // cost is reported separately (QWEN4_MATVEC_PREP).
                if name.starts_with("q4a_mvx_p") {
                    prepare(&cmd);
                }
                for copy in 0..copies {
                    run(name, outputs, threads, copy, &cmd);
                }
                let gpu = cmd.finish().unwrap();
                let got = unsafe { y.read_u32(n * rows) };
                let mismatch = got.iter().zip(&expected).position(|(a, b)| a != b);
                // (concurrent copies race on y: the last writer is any copy)
                assert!(
                    mismatch.is_none()
                        || crate::device::CONCURRENT_ENCODER_FOR_TEST.with(|v| v.get()) != 0,
                    "{name}/{threads} k={k} n={n} first mismatch {mismatch:?}"
                );
                if round > 0 {
                    times[mode].push(gpu / copies as f64 * 1e6);
                }
            }
        }
        if measure {
            let summary = modes
                .iter()
                .zip(&times)
                .map(|(m, t)| {
                    let mut t = t.clone();
                    t.sort_by(f64::total_cmp);
                    format!("{}/{}={:.2}us", m.0, m.2, t[t.len() / 2])
                })
                .collect::<Vec<_>>();
            eprintln!(
                "QWEN4_MATVEC rows={rows} k={k} n={n} bytes={bytes} {}",
                summary.join(" ")
            );
            if rows > 1 {
                let mut prep = (0..9)
                    .map(|_| {
                        let cmd = d.begin().unwrap();
                        prepare(&cmd);
                        cmd.finish().unwrap() * 1e6
                    })
                    .collect::<Vec<_>>();
                prep.sort_by(f64::total_cmp);
                eprintln!("QWEN4_MATVEC_PREP rows={rows} k={k} us={:.2}", prep[4]);
            }
        }
    }
}
#[test]
fn qwen4_matvec_schedules_are_exact() {
    qwen4_matvec_schedules(false);
}
#[test]
#[ignore = "decode matvec schedule timing"]
fn qwen4_matvec_schedules_cost() {
    qwen4_matvec_schedules(true);
}

/// Qwen4-geometry (8 active of E, group 64) routed-expert decode kernels on
/// the q4a_mvx schedule against the production ones, bit for bit: gate/up
/// with equal-ID pairing, shared-expert row pairing and invalid routes, and
/// the down projection.
#[test]
fn qwen4_expert_decode_schedules_are_exact() {
    let d = MetalDevice::new_qwen4_planned(Some(512 << 20), 512 << 20).unwrap();
    let experts = 17usize;
    let weight = |k: usize, n: usize, salt: usize| {
        let mut data = (0..k * n / 2)
            .map(|i| ((i * 2654435761usize + salt * 977) >> 9) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            data.extend((0..k * n / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    ((i * 31 + salt) % 41) as f32 * 0.003 - 0.06
                } else {
                    0.004 + ((i * 17 + salt) % 23) as f32 * 0.0007
                })
                .to_le_bytes()
            }));
        }
        d.upload(&data).unwrap()
    };
    let (k, n) = (2048usize, 512usize);
    let gate = weight(k, n * experts, 1);
    let up = weight(k, n * experts, 2);
    let shared_gate = weight(k, n, 3);
    let shared_up = weight(k, n, 4);
    let down = weight(n, k * experts, 5);
    for rows in [1usize, 2, 3, 4] {
        for routing in 0..3 {
            let x = d
                .upload(
                    &(0..rows * k)
                        .flat_map(|i| {
                            half::bf16::from_f32((i % 137) as f32 / 97. - 0.7)
                                .to_f32()
                                .to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let ids = (0..rows * 8)
                .map(|i| match routing {
                    0 => ((i * 43 + i / 8 * 13) % experts) as u32,
                    1 => (i % 3) as u32, // heavy repeats: pairing
                    _ if i % 5 == 0 => u32::MAX,
                    _ => ((i * 7) % experts) as u32,
                })
                .collect::<Vec<_>>();
            let ids = d
                .upload(&ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
            let run = |name: &str, threads: usize, columns: usize| {
                let act = d.alloc(rows * 8 * n * 4 + 128).unwrap();
                let shared = d.alloc(rows * n * 4 + 128).unwrap();
                unsafe {
                    act.write_u32(&vec![f32::NAN.to_bits(); rows * 8 * n + 32]);
                    shared.write_u32(&vec![f32::NAN.to_bits(); rows * n + 32]);
                }
                let cmd = d.begin().unwrap();
                cmd.dispatch(
                    name,
                    &[
                        &gate,
                        &up,
                        &shared_gate,
                        &shared_up,
                        &x,
                        &ids,
                        &act,
                        &shared,
                    ],
                    &[k as u32, n as u32, rows as u32, experts as u32],
                    [n.div_ceil(threads / 32 * columns), rows * 9, 1],
                    threads,
                );
                cmd.finish().unwrap();
                unsafe {
                    (
                        act.read_u32(rows * 8 * n + 32),
                        shared.read_u32(rows * n + 32),
                    )
                }
            };
            let expected = run("q4a_expert_gate_up_pair2", 64, 2);
            for (name, threads, columns) in GATE_UP_MODES.iter().skip(1) {
                assert!(
                    run(name, *threads, *columns) == expected,
                    "{name}/{threads} rows={rows} routing={routing}"
                );
            }
            // down: route entries' activations [rows*8, n] -> [rows*8, k]
            let act = d
                .upload(
                    &(0..rows * 8 * n)
                        .flat_map(|i| {
                            half::bf16::from_f32((i % 101) as f32 / 61. - 0.8)
                                .to_f32()
                                .to_le_bytes()
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let down_run = |name: &str, per_tg: usize| {
                let y = d.alloc(rows * 8 * k * 4 + 128).unwrap();
                unsafe { y.write_u32(&vec![f32::NAN.to_bits(); rows * 8 * k + 32]) };
                let cmd = d.begin().unwrap();
                cmd.dispatch(
                    name,
                    &[&down, &act, &ids, &y, &ids],
                    &[n as u32, k as u32, (rows * 8) as u32, 1, experts as u32],
                    [k.div_ceil(per_tg), rows * 8, 1],
                    128,
                );
                cmd.finish().unwrap();
                unsafe { y.read_u32(rows * 8 * k + 32) }
            };
            assert!(
                down_run("q4a_expertx_o2u1", 8) == down_run("q4a_expert4_fast", 16),
                "down rows={rows} routing={routing}"
            );
        }
    }
}

const GATE_UP_MODES: &[(&str, usize, usize)] = &[
    ("q4a_expert_gate_up_pair2", 64, 2),
    ("q4a_gate_up_x_c1u1", 64, 1),
    ("q4a_gate_up_x_c1u1", 128, 1),
    ("q4a_gate_up_x_c1u2", 64, 1),
    ("q4a_gate_up_x_c1u2", 128, 1),
    ("q4a_gate_up_x_c1u4", 128, 1),
    ("q4a_gate_up_x_c2u1", 64, 2),
    ("q4a_gate_up_x_c2u1", 128, 2),
    ("q4a_gate_up_x_c2u2", 64, 2),
    ("q4a_gate_up_x_c4u1", 64, 4),
];

/// Expert gate/up decode cost at the real Qwen4 MoE size (256 experts, top
/// 8 + shared, k=2048, n=512): every dispatch routes to a fresh expert set,
/// so the experts stream from DRAM as in a decode step.
#[test]
#[ignore = "expert gate/up decode schedule timing"]
fn qwen4_gate_up_schedules_cost() {
    let d = MetalDevice::new_qwen4_planned(Some(3 << 30), 3 << 30).unwrap();
    let (k, n, experts) = (2048usize, 512usize, 256usize);
    let plane = |rows: usize, salt: usize| {
        let mut data = (0..k * rows / 2)
            .map(|i| ((i * 2654435761usize + salt * 977) >> 9) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            data.extend((0..k * rows / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    (i % 41) as f32 * 0.003 - 0.06
                } else {
                    0.004
                })
                .to_le_bytes()
            }));
        }
        d.upload(&data).unwrap()
    };
    let (gate, up, sg, su) = (
        plane(n * experts, 1),
        plane(n * experts, 2),
        plane(n, 3),
        plane(n, 4),
    );
    for rows in [1usize, 4] {
        let x = d
            .upload(
                &(0..rows * k)
                    .flat_map(|i| {
                        half::bf16::from_f32((i % 137) as f32 / 97. - 0.7)
                            .to_f32()
                            .to_le_bytes()
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let sets = 32;
        let ids = (0..sets)
            .map(|s| {
                let v = (0..rows * 8)
                    .map(|i| ((s * 61 + i * 37 + i * i * 3) % experts) as u32)
                    .collect::<Vec<_>>();
                d.upload(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let act = d.alloc(rows * 8 * n * 4).unwrap();
        let shared = d.alloc(rows * n * 4).unwrap();
        let mut times = vec![Vec::new(); GATE_UP_MODES.len()];
        for round in 0..6 {
            for i in 0..GATE_UP_MODES.len() {
                let mode = (i + round) % GATE_UP_MODES.len();
                let (name, threads, columns) = GATE_UP_MODES[mode];
                let cmd = d.begin().unwrap();
                for set in &ids {
                    cmd.dispatch(
                        name,
                        &[&gate, &up, &sg, &su, &x, set, &act, &shared],
                        &[k as u32, n as u32, rows as u32, experts as u32],
                        [n.div_ceil(threads / 32 * columns), rows * 9, 1],
                        threads,
                    );
                }
                let gpu = cmd.finish().unwrap();
                if round > 0 {
                    times[mode].push(gpu / sets as f64 * 1e6);
                }
            }
        }
        let summary = GATE_UP_MODES
            .iter()
            .zip(&times)
            .map(|(m, t)| {
                let mut t = t.clone();
                t.sort_by(f64::total_cmp);
                format!("{}/{}={:.2}us", m.0, m.1, t[t.len() / 2])
            })
            .collect::<Vec<_>>();
        eprintln!("QWEN4_GATE_UP rows={rows} {}", summary.join(" "));
    }
}

/// Serial-encoder dispatch boundary cost: a chain of trivial dependent
/// dispatches, one command buffer, no profiling counters.
#[test]
#[ignore = "dispatch boundary timing"]
fn qwen4_dispatch_boundary_cost() {
    let d = MetalDevice::new_qwen4_planned(Some(64 << 20), 64 << 20).unwrap();
    let x = d.alloc(1 << 20).unwrap();
    let y = d.alloc(1 << 20).unwrap();
    for (count, groups) in [(1000usize, 1usize), (1000, 64), (1000, 1024), (100, 1)] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let cmd = d.begin().unwrap();
            for i in 0..count {
                let (a, b) = if i % 2 == 0 { (&x, &y) } else { (&y, &x) };
                cmd.dispatch(
                    "q4a_small",
                    &[a, b],
                    &[(groups * 256) as u32, 0],
                    [groups, 1, 1],
                    256,
                );
            }
            best = best.min(cmd.finish().unwrap());
        }
        eprintln!(
            "QWEN4_DISPATCH count={count} groups={groups} us_per_dispatch={:.3}",
            best / count as f64 * 1e6
        );
    }
}

/// Long-prompt prefill timing (the long HTTP cells' TTFT): one 4047-token
/// prompt, then four concurrently admitted ones through the mixed path.
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint prefill timing"]
fn qwen4_prefill_anatomy() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    if std::env::var("QWEN4_PREFILL_PREFIX").is_err() {
        m.prefix = Default::default();
    }
    // QWEN4_PREFILL_TOKENS picks the prompt length (default: the long cell).
    let length = std::env::var("QWEN4_PREFILL_TOKENS").map_or(4047u32, |v| v.parse().unwrap());
    if std::env::var("QWEN4_PREFILL_GROUPED").is_ok() {
        super::prompt::GROUPED_PROMPT_FOR_TEST.with(|v| v.set(true));
    }
    eprintln!("QWEN4_PREFILL capacity={} chunk={}", m.capacity, m.chunk);
    // QWEN4_PREFILL_OFF=a,b,...: same-binary A/B of individual prompt routes.
    for off in std::env::var("QWEN4_PREFILL_OFF")
        .unwrap_or_default()
        .split(',')
    {
        match off {
            "" => {}
            "status" => super::super::residual::STATUS_NORM_FOR_TEST.with(|v| v.set(false)),
            "upmix" => super::super::affine::UP_MIX_FOR_TEST.with(|v| v.set(false)),
            "bf16dn" => super::super::deltanet::BF16_RECURRENT_FOR_TEST.with(|v| v.set(false)),
            "router" => super::super::moe::ROUTER_MATRIX_FOR_TEST.with(|v| v.set(false)),
            "routedbf" => super::super::moe::BF16_ROUTED_FOR_TEST.with(|v| v.set(false)),
            "group" => super::prompt::GROUPED_PROMPT_FOR_TEST.with(|v| v.set(false)),
            "balanced" => super::prompt::BALANCED_SEGMENTS_FOR_TEST.with(|v| v.set(false)),
            "sharedreuse" => super::super::moe::SHARED_EXPERT_REUSE_FOR_TEST.with(|v| v.set(false)),
            "gu" => super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(0)),
            "s16" => super::super::affine::NAX_S16_FOR_TEST.with(|v| v.set(false)),
            "ss16" => super::super::affine::SPLIT_S16_FOR_TEST.with(|v| v.set(false)),
            "es16" => super::super::moe::EXPERT_S16_FOR_TEST.with(|v| v.set(false)),
            "jorder" => super::super::moe::JOINT_ORDER_FOR_TEST.with(|v| v.set(false)),
            "slices" => super::super::moe::SLICE_EXPERTS_FOR_TEST.with(|v| v.set(false)),
            "scorerows" => super::super::qsa::SCORE_ROWS_FOR_TEST.with(|v| v.set(false)),
            other => panic!("unknown QWEN4_PREFILL_OFF route {other}"),
        }
    }
    // QWEN4_PREFILL_ON=a,b,...: test-only candidate routes.
    for on in std::env::var("QWEN4_PREFILL_ON")
        .unwrap_or_default()
        .split(',')
    {
        match on {
            "" => {}
            "fusedgu1" => super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(1)),
            "fusedgu2" => super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(2)),
            "sharedin" => super::super::affine::SHARED_INPUT_FOR_TEST.with(|v| v.set(true)),
            "gu2" => super::super::moe::GU_DEPTH2_FOR_TEST.with(|v| v.set(true)),
            "nax64" => super::super::moe::GU_NAX_FOR_TEST.with(|v| v.set(64)),
            "nax0" => super::super::moe::GU_NAX_FOR_TEST.with(|v| v.set(0)),
            "gx" => super::super::moe::GU_GX_FOR_TEST.with(|v| v.set(true)),
            "nosmallstaged" => super::super::affine::SMALL_STAGED_FOR_TEST.with(|v| v.set(false)),
            "notailtiles" => super::super::qsa::TAIL_TILES_FOR_TEST.with(|v| v.set(false)),
            "naxdown_off" => super::super::moe::NAX_DOWN_FOR_TEST.with(|v| v.set(false)),
            "nax96" => super::super::moe::GU_NAX_FOR_TEST.with(|v| v.set(96)),
            "nax128" => super::super::moe::GU_NAX_FOR_TEST.with(|v| v.set(128)),
            "pair4" => super::super::moe::PROMPT_GATE_UP_FOR_TEST.with(|v| v.set(3)),
            "pair2" => super::super::moe::PROMPT_GATE_UP_FOR_TEST.with(|v| v.set(2)),
            "hazard" => crate::device::CONCURRENT_ENCODER_FOR_TEST.with(|v| v.set(3)),
            "serial" => super::forward::TRACKED_ROWS_FOR_TEST.with(|v| v.set(usize::MAX)),
            "nobh" => super::forward::BF16_RESIDUAL_FOR_TEST.with(|v| v.set(false)),
            "tracked8" => super::forward::TRACKED_ROWS_FOR_TEST.with(|v| v.set(8)),
            "nolatez" => super::super::deltanet::LATE_Z_FOR_TEST.with(|v| v.set(false)),
            other => panic!("unknown QWEN4_PREFILL_ON route {other}"),
        }
    }
    if std::env::var("QWEN4_PREFILL_SPLIT").is_ok() {
        super::super::moe::PREFETCH_EXPERT_FOR_TEST.with(|v| v.set(false));
        super::super::qsa::GROUPED_ATTENTION_FOR_TEST.with(|v| v.set(false));
        super::super::affine::DENSE_M64_FOR_TEST.with(|v| v.set(false));
    }
    // QWEN4_PREFILL_CHAT ends each prompt with the ChatML assistant header the
    // HTTP cells' template writes, so the message cut and the short tail
    // passes after it match serving; rows=1 then also runs the mixed path.
    let chat = std::env::var("QWEN4_PREFILL_CHAT").is_ok();
    let header = if chat {
        let tokenizer = paddock_tokenizer::GgufTokenizer::from_hf_dir(Path::new(&path)).unwrap();
        let mut h = tokenizer.encode("<|im_end|>\n").unwrap();
        h.extend(
            tokenizer
                .encode("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                .unwrap(),
        );
        h
    } else {
        Vec::new()
    };
    let prompt = move |s: u32| {
        let mut tokens = (0..length - header.len() as u32)
            .map(|i| 1000 + (i * 37 + s * 101) % 90000)
            .collect::<Vec<_>>();
        tokens.extend_from_slice(&header);
        tokens
    };
    // QWEN4_PREFILL_ROUNDS bounds every loop (thermal drift on long runs:
    // compare first rounds across processes); QWEN4_PREFILL_SKIP=serial,c4.
    let rounds = std::env::var("QWEN4_PREFILL_ROUNDS").map_or(3u32, |v| v.parse().unwrap());
    let skip = std::env::var("QWEN4_PREFILL_SKIP").unwrap_or_default();
    if chat {
        // QWEN4_PREFILL_IDLE_MS: sleep before each round (idle-wake probe).
        // QWEN4_PREFILL_UPKEEP=touch|renew|both: idle upkeep every
        // QWEN4_PREFILL_UPKEEP_MS (default 500) during that sleep.
        let idle = std::env::var("QWEN4_PREFILL_IDLE_MS").map_or(0u64, |v| v.parse().unwrap());
        let upkeep = std::env::var("QWEN4_PREFILL_UPKEEP").unwrap_or_default();
        let every = std::env::var("QWEN4_PREFILL_UPKEEP_MS").map_or(500u64, |v| v.parse().unwrap());
        let counter = m.device.alloc(16).unwrap();
        for round in 0..rounds {
            m.reset();
            let quiet = std::time::Instant::now();
            while quiet.elapsed().as_millis() < idle as u128 {
                std::thread::sleep(std::time::Duration::from_millis(every.min(idle)));
                if upkeep == "touch" || upkeep == "both" {
                    m.device.touch(&counter).unwrap();
                }
                if upkeep == "renew" || upkeep == "both" {
                    m.device.renew_residency();
                }
            }
            m.prefill_begin(0, prompt(50 + round)).unwrap();
            let t = std::time::Instant::now();
            let mut done = 0;
            let mut pass = 0;
            while done < 1 {
                // QWEN4_PREFILL_TRACE=<pass>: dispatch/barrier trace of one pass.
                let trace = std::env::var("QWEN4_PREFILL_TRACE").ok() == Some(pass.to_string())
                    && round == 0;
                if trace {
                    crate::device::TRACE_DISPATCH_FOR_TEST
                        .with(|v| *v.borrow_mut() = Some(Vec::new()));
                }
                let at = std::time::Instant::now();
                let (_, complete) = m.forward_mixed(&[], m.capacity).unwrap();
                if std::env::var_os("QWEN4_PREFILL_PASSES").is_some() {
                    eprintln!(
                        "QWEN4_PASS round={round} pass={pass} ms={:.2} length={}",
                        at.elapsed().as_secs_f64() * 1e3,
                        m.slots[0].length
                    );
                }
                if trace {
                    for line in crate::device::TRACE_DISPATCH_FOR_TEST
                        .with(|v| v.borrow_mut().take().unwrap())
                    {
                        eprintln!("QWEN4_TRACE {line}");
                    }
                }
                pass += 1;
                done += complete.len();
            }
            eprintln!(
                "QWEN4_PREFILL rows=1 mixed seconds={:.3}",
                t.elapsed().as_secs_f64()
            );
        }
    }
    for round in 0..if skip.contains("serial") { 0 } else { rounds } {
        m.reset();
        let t = std::time::Instant::now();
        m.prefill(0, &prompt(round)).unwrap();
        eprintln!(
            "QWEN4_PREFILL rows=1 seconds={:.3}",
            t.elapsed().as_secs_f64()
        );
    }
    // QWEN4_PREFILL_STAGGER: the server's arrival order (slot 0 alone for
    // one tick, then the other three join); per-tick times printed.
    let stagger = std::env::var("QWEN4_PREFILL_STAGGER").is_ok();
    for round in 0..if skip.contains("c4") { 0 } else { rounds } {
        m.reset();
        for s in 0..if stagger { 1 } else { 4 } {
            m.prefill_begin(s, prompt(10 + round * 4 + s as u32))
                .unwrap();
        }
        let t = std::time::Instant::now();
        let mut done = 0;
        let mut tick = 0;
        while done < 4 {
            let at = std::time::Instant::now();
            let (_, complete) = m.forward_mixed(&[], m.capacity).unwrap();
            if stagger || std::env::var_os("QWEN4_PREFILL_PASSES").is_some() {
                eprintln!(
                    "QWEN4_PREFILL tick={tick} ms={:.1} lengths={:?}",
                    at.elapsed().as_secs_f64() * 1e3,
                    (0..4).map(|s| m.slots[s].length).collect::<Vec<_>>()
                );
                if tick == 0 && stagger {
                    for s in 1..4 {
                        m.prefill_begin(s, prompt(10 + round * 4 + s as u32))
                            .unwrap();
                    }
                }
            }
            tick += 1;
            done += complete.len();
        }
        eprintln!(
            "QWEN4_PREFILL rows=4 seconds={:.3}",
            t.elapsed().as_secs_f64()
        );
    }
}

/// HC down/injection schedules against q4a_hc_down_cooperative, bit for bit,
/// and (measure) their cost with distinct weights per dispatch.
fn qwen4_hc_down_schedules(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let (wide, low) = (8192usize, 256usize);
    let weight = |n: usize, salt: usize| {
        let mut data = (0..wide * n / 2)
            .map(|i| ((i * 2654435761usize + salt * 977) >> 9) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            data.extend((0..wide * n / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    ((i * 31 + salt) % 41) as f32 * 0.0003 - 0.006
                } else {
                    0.0004 + ((i * 17 + salt) % 23) as f32 * 0.00007
                })
                .to_le_bytes()
            }));
        }
        d.upload(&data).unwrap()
    };
    let copies = if measure { 120 } else { 1 };
    let weights = (0..copies)
        .map(|c| (weight(low, c), weight(4, c + 1000)))
        .collect::<Vec<_>>();
    let modes: &[(&str, usize)] = &[
        ("q4a_hc_down_cooperative", 1),
        ("q4a_hc_down_o2", 2),
        ("q4a_hc_down_o4", 4),
        ("q4a_hc_down_o4_t256", 4),
        ("q4a_hc_down_o4_t512", 4),
    ];
    for rows in [1usize, 4] {
        let x = d
            .upload(
                &(0..rows * wide)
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
        let lo = d.alloc(rows * low * 4).unwrap();
        let gain = d.alloc(rows * 4 * 4).unwrap();
        let mut expected = None;
        let mut times = vec![Vec::new(); modes.len()];
        for round in 0..if measure { 6 } else { 1 } {
            for i in 0..modes.len() {
                let mode = (i + round) % modes.len();
                let (name, outputs) = modes[mode];
                unsafe {
                    lo.write_u32(&vec![f32::NAN.to_bits(); rows * low]);
                    gain.write_u32(&vec![f32::NAN.to_bits(); rows * 4]);
                }
                let cmd = d.begin().unwrap();
                for (down, inject) in &weights {
                    cmd.dispatch(
                        name,
                        &[down, inject, &x, &lo, &gain],
                        &[rows as u32],
                        [low / outputs + if outputs == 1 { 4 } else { 1 }, rows, 1],
                        if name.ends_with("_t256") {
                            256
                        } else if name.ends_with("_t512") {
                            512
                        } else {
                            128
                        },
                    );
                }
                let gpu = cmd.finish().unwrap();
                let got = unsafe { (lo.read_u32(rows * low), gain.read_u32(rows * 4)) };
                if mode == 0 {
                    expected = Some(got.clone());
                }
                if let Some(e) = &expected {
                    assert!(&got == e, "{name} rows={rows}");
                }
                if round > 0 {
                    times[mode].push(gpu / copies as f64 * 1e6);
                }
            }
        }
        if measure {
            let summary = modes
                .iter()
                .zip(&times)
                .map(|(m, t)| {
                    let mut t = t.clone();
                    t.sort_by(f64::total_cmp);
                    format!("{}={:.2}us", m.0, t[t.len() / 2])
                })
                .collect::<Vec<_>>();
            eprintln!("QWEN4_HC_DOWN rows={rows} {}", summary.join(" "));
        }
    }
}
/// q4a_hc_up_mix_rows and its two- and one-column-a-SIMD schedules give
/// the vector kernel's gate and mixed planes bit for bit, one to four rows.
#[test]
fn qwen4_hc_up_mix_schedules_are_exact() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let (width, wide, low) = (2048usize, 8192usize, 256usize);
    let mut data = (0..low * wide / 2)
        .map(|i| ((i * 2654435761usize) >> 9) as u8)
        .collect::<Vec<_>>();
    for bias in [false, true] {
        data.extend((0..low * wide / 64).flat_map(|i| {
            half::bf16::from_f32(if bias {
                ((i * 31) % 41) as f32 * 0.0003 - 0.006
            } else {
                0.0004 + ((i * 17) % 23) as f32 * 0.00007
            })
            .to_le_bytes()
        }));
    }
    let up = d.upload(&data).unwrap();
    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
    let floats = |n: usize, f: &dyn Fn(usize) -> f32| {
        d.upload(&(0..n).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>())
            .unwrap()
    };
    for rows in 1..=4usize {
        let lo = floats(rows * low, &|i| {
            bf(((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 5))
        });
        let norm = floats(rows * wide, &|i| {
            bf(((i * 5 % 11) as f32 - 5.) * 2f32.powi((i % 7) as i32 - 4))
        });
        let mut expected = None;
        for (name, threads, grid_rows) in [
            ("q4a_hc_up_mix_vector_early", 128, rows),
            ("q4a_hc_up_mix_rows", 128, 1),
            ("q4a_hc_up_mix_rows_c2", 256, 1),
            ("q4a_hc_up_mix_rows_c1", 512, 1),
        ] {
            let gate = floats(rows * wide, &|_| f32::NAN);
            let mixed = floats(rows * width, &|_| f32::NAN);
            let cmd = d.begin().unwrap();
            cmd.dispatch(
                name,
                &[&up, &lo, &norm, &gate, &mixed],
                &[rows as u32],
                [width / 4, grid_rows, 1],
                threads,
            );
            cmd.finish().unwrap();
            let got = unsafe { (gate.read_u32(rows * wide), mixed.read_u32(rows * width)) };
            assert!(
                got.1.iter().all(|&b| f32::from_bits(b).is_finite()),
                "{name} rows={rows}"
            );
            match &expected {
                None => expected = Some(got),
                Some(e) => {
                    assert!(got.0 == e.0, "{name} rows={rows}: gate");
                    assert!(got.1 == e.1, "{name} rows={rows}: mixed");
                }
            }
        }
    }
}

#[test]
fn qwen4_hc_down_schedules_are_exact() {
    qwen4_hc_down_schedules(false);
}
#[test]
#[ignore = "HC down schedule timing"]
fn qwen4_hc_down_schedules_cost() {
    qwen4_hc_down_schedules(true);
}

/// Live model: the joined decode launches (router + shared gate scalar,
/// routed + shared down, four-output HC down) give bit-identical full
/// logits to the separate launches over 24 decode steps, one and four rows.
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint joined decode launches"]
fn qwen4_joined_decode_matches_split_logits() {
    use super::super::{moe, qsa, residual};
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            moe::JOINED_MOE_DECODE_FOR_TEST.with(|v| v.set(true));
            residual::HC_DOWN_MULTI_FOR_TEST.with(|v| v.set(true));
            qsa::DECODE_TILES_FOR_TEST.with(|v| v.set(true));
            qsa::M8_ATTENTION_FOR_TEST.with(|v| v.set(true));
            super::forward::LAYER_FUSION_FOR_TEST.with(|v| v.set(true));
            super::super::affine::VECTOR_SET_FOR_TEST.with(|v| v.set(true));
            super::super::affine::FMA_ROWS_FOR_TEST.with(|v| v.set(true));
            residual::HC_COMMIT_FOR_TEST.with(|v| v.set(true));
            residual::HC_KSPLIT_FOR_TEST.with(|v| v.set(true));
            residual::HC_UP_EARLY_FOR_TEST.with(|v| v.set(true));
            residual::HC_UP_ROWS_FOR_TEST.with(|v| v.set(true));
            super::super::affine::HEAD_PREP_FOR_TEST.with(|v| v.set(true));
            super::super::affine::BF16_INPUT_FOR_TEST.with(|v| v.set(true));
            moe::PREFETCH_EXPERT_FOR_TEST.with(|v| v.set(true));
            qsa::GROUPED_ATTENTION_FOR_TEST.with(|v| v.set(true));
            qsa::ROWS_ATTENTION_FOR_TEST.with(|v| v.set(true));
            super::super::affine::DENSE_M64_FOR_TEST.with(|v| v.set(true));
            super::super::affine::NAX_S16_FOR_TEST.with(|v| v.set(true));
            super::super::affine::SPLIT_S16_FOR_TEST.with(|v| v.set(true));
            moe::EXPERT_S16_FOR_TEST.with(|v| v.set(true));
            super::super::affine::SLICE_ROWS_FOR_TEST.with(|v| v.set(true));
            qsa::SCORE_DEC_FOR_TEST.with(|v| v.set(true));
            residual::STATUS_NORM_F32_FOR_TEST.with(|v| v.set(true));
            residual::FOLD_NORM_FOR_TEST.with(|v| v.set(true));
            residual::WIDE_NORM_FOR_TEST.with(|v| v.set(true));
            residual::HC_DOWN_THREADS_FOR_TEST.with(|v| v.set(512));
            residual::HC_UP_COLUMNS_FOR_TEST.with(|v| v.set(2));
            moe::ROUTER_ROUTE_FOR_TEST.with(|v| v.set(true));
        }
    }
    let _reset = Reset;
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    // Short prompts and long ones: the long rows cross the sparse budget
    // (2048 selected tokens), which elects the tiled decode attention.
    for (rows, base) in [(1usize, 60u32), (4, 60), (1, 3000), (4, 2900)] {
        let prompts = (0..rows)
            .map(|s| {
                (0..base + 7 * s as u32)
                    .map(|i| 1000 + (i * 37 + s as u32 * 11) % 9000)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut runs = Vec::new();
        for joined in [true, false] {
            moe::JOINED_MOE_DECODE_FOR_TEST.with(|v| v.set(joined));
            residual::HC_DOWN_MULTI_FOR_TEST.with(|v| v.set(joined));
            qsa::DECODE_TILES_FOR_TEST.with(|v| v.set(joined));
            qsa::M8_ATTENTION_FOR_TEST.with(|v| v.set(joined));
            super::forward::LAYER_FUSION_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::VECTOR_SET_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::FMA_ROWS_FOR_TEST.with(|v| v.set(joined));
            residual::HC_COMMIT_FOR_TEST.with(|v| v.set(joined));
            residual::HC_KSPLIT_FOR_TEST.with(|v| v.set(joined));
            residual::HC_UP_EARLY_FOR_TEST.with(|v| v.set(joined));
            residual::HC_UP_ROWS_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::HEAD_PREP_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::BF16_INPUT_FOR_TEST.with(|v| v.set(joined));
            moe::PREFETCH_EXPERT_FOR_TEST.with(|v| v.set(joined));
            qsa::GROUPED_ATTENTION_FOR_TEST.with(|v| v.set(joined));
            qsa::ROWS_ATTENTION_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::DENSE_M64_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::NAX_S16_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::SPLIT_S16_FOR_TEST.with(|v| v.set(joined));
            moe::EXPERT_S16_FOR_TEST.with(|v| v.set(joined));
            super::super::affine::SLICE_ROWS_FOR_TEST.with(|v| v.set(joined));
            qsa::SCORE_DEC_FOR_TEST.with(|v| v.set(joined));
            residual::STATUS_NORM_F32_FOR_TEST.with(|v| v.set(joined));
            residual::FOLD_NORM_FOR_TEST.with(|v| v.set(joined));
            residual::WIDE_NORM_FOR_TEST.with(|v| v.set(joined));
            residual::HC_DOWN_THREADS_FOR_TEST.with(|v| v.set(if joined { 512 } else { 128 }));
            residual::HC_UP_COLUMNS_FOR_TEST.with(|v| v.set(if joined { 2 } else { 4 }));
            moe::ROUTER_ROUTE_FOR_TEST.with(|v| v.set(joined));
            m.reset();
            let mut bits = Vec::new();
            let mut tokens = (0..rows)
                .map(|s| {
                    let logits = m.prefill(s, &prompts[s]).unwrap();
                    bits.extend(logits.iter().map(|v| v.to_bits()));
                    greedy(&logits)
                })
                .collect::<Vec<_>>();
            let mut gpu = 0.;
            for _ in 0..24 {
                let positions = (0..rows)
                    .map(|s| m.slots[s].length as u32)
                    .collect::<Vec<_>>();
                let out = m.forward_batch(&tokens, &positions).unwrap();
                gpu += m.last_gpu_seconds;
                tokens = (0..rows)
                    .map(|s| greedy(&out[s * VOCAB..(s + 1) * VOCAB]))
                    .collect();
                bits.extend(out.iter().map(|v| v.to_bits()));
            }
            eprintln!(
                "QWEN4_JOINED_DECODE {}",
                serde_json::json!({"rows": rows, "prompt": base, "joined": joined, "gpu_ms_per_step": gpu * 1000. / 24.})
            );
            runs.push(bits);
        }
        assert!(
            runs[0] == runs[1],
            "joined decode launches changed logits at rows={rows}"
        );
    }
}

/// Prompt-only fusions against their unfused routes: identical logits over
/// a prompt and decode. BF16-storage DeltaNet (conv, q/k norm, recurrence),
/// the HC up projection with the stream mix in its epilogue, BF16 routed
/// expert outputs, and the layer status inside the combine/norm.
#[test]
#[ignore = "needs PADDOCK_QWEN4_MLX_MODEL"]
fn qwen4_prompt_fusions_preserve_logits() {
    use super::super::{affine, deltanet};
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            deltanet::BF16_RECURRENT_FOR_TEST.with(|v| v.set(true));
            affine::UP_MIX_FOR_TEST.with(|v| v.set(true));
            super::super::moe::BF16_ROUTED_FOR_TEST.with(|v| v.set(true));
            super::super::residual::STATUS_NORM_FOR_TEST.with(|v| v.set(true));
            super::super::moe::SHARED_EXPERT_REUSE_FOR_TEST.with(|v| v.set(true));
            super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(3));
            super::super::moe::GU_NAX_FOR_TEST.with(|v| v.set(64));
            super::super::moe::NAX_DOWN_FOR_TEST.with(|v| v.set(true));
            affine::SMALL_STAGED_FOR_TEST.with(|v| v.set(true));
            super::super::qsa::TAIL_TILES_FOR_TEST.with(|v| v.set(true));
            super::forward::BF16_RESIDUAL_FOR_TEST.with(|v| v.set(true));
        }
    }
    let _reset = Reset;
    // QWEN4_GU_NAX=0|64|96|128: the fused run's gate/up route.
    let nax = std::env::var("QWEN4_GU_NAX").map_or(64, |v| v.parse::<usize>().unwrap());
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    m.prefix = Default::default();
    // QWEN4_FUSION_TOKENS: prompt length (1039 adds a 14-row pass).
    let tokens = std::env::var("QWEN4_FUSION_TOKENS").map_or(1300, |v| v.parse::<u32>().unwrap());
    let prompt = (0..tokens)
        .map(|i| 1000 + (i * 37) % 9000)
        .collect::<Vec<_>>();
    // Small-row staging and tail tiles follow the fused run (on by default;
    // QWEN4_FUSION_TOKENS=3087 gives a sparse 14-row pass).
    let small = true;
    let mut runs = Vec::new();
    for fused in [true, false] {
        affine::SMALL_STAGED_FOR_TEST.with(|v| v.set(fused && small));
        super::super::qsa::TAIL_TILES_FOR_TEST.with(|v| v.set(fused && small));
        deltanet::BF16_RECURRENT_FOR_TEST.with(|v| v.set(fused));
        super::forward::BF16_RESIDUAL_FOR_TEST.with(|v| v.set(fused));
        affine::UP_MIX_FOR_TEST.with(|v| v.set(fused));
        super::super::moe::BF16_ROUTED_FOR_TEST.with(|v| v.set(fused));
        super::super::residual::STATUS_NORM_FOR_TEST.with(|v| v.set(fused));
        super::super::moe::SHARED_EXPERT_REUSE_FOR_TEST.with(|v| v.set(fused));
        super::super::moe::FUSED_GATE_UP_FOR_TEST.with(|v| v.set(if fused { 3 } else { 0 }));
        super::super::moe::GU_NAX_FOR_TEST.with(|v| v.set(if fused { nax } else { 0 }));
        super::super::moe::NAX_DOWN_FOR_TEST.with(|v| v.set(fused));
        m.reset();
        let logits = m.prefill(0, &prompt).unwrap();
        let mut bits = logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut token = greedy(&logits);
        for _ in 0..4 {
            let position = m.slots[0].length as u32;
            let out = m.forward_batch(&[token], &[position]).unwrap();
            token = greedy(&out[..VOCAB]);
            bits.extend(out.iter().map(|v| v.to_bits()));
        }
        runs.push(bits);
    }
    assert!(runs[0] == runs[1], "a prompt fusion changed logits");
}

/// q4a_mvx_set (DeltaNet QKV+Z, QSA Q/K/V/index planes) against one
/// project() launch per plane, bit for bit, and (measure) their cost with
/// enough distinct weight copies to defeat the system cache.
fn qwen4_vector_set(measure: bool) {
    use super::super::affine;
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    if !d.tensor_accelerated() {
        return;
    }
    let k = 2048;
    for planes in [&[8192usize, 4096][..], &[8192, 512, 512, 640]] {
        let bytes: usize = planes.iter().map(|n| k * n / 2 + k * n / 16).sum();
        let copies = if measure { (320 << 20) / bytes + 1 } else { 1 };
        let weights = (0..copies)
            .map(|c| {
                planes
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| {
                        let mut data = (0..k * n / 2)
                            .map(|j| ((j * 2654435761usize + c * 97 + i * 13) >> 7) as u8)
                            .collect::<Vec<_>>();
                        for bias in [false, true] {
                            data.extend((0..k * n / 64).flat_map(|j| {
                                let v = if bias {
                                    ((j * 31 + c + i) % 41) as f32 * 0.003 - 0.06
                                } else {
                                    0.004 + ((j * 17 + c) % 23) as f32 * 0.0007
                                };
                                half::bf16::from_f32(v).to_le_bytes()
                            }));
                        }
                        crate::weights::Weight {
                            buffer: d.upload(&data).unwrap(),
                            k,
                            n,
                            ty: affine::A4G64,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for rows in 1..=4usize {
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
            let ys = planes
                .iter()
                .map(|n| d.alloc(n * rows * 4).unwrap())
                .collect::<Vec<_>>();
            let mut expected = None;
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..if measure { 6 } else { 1 } {
                for joined in [round % 2 == 0, round % 2 == 1] {
                    for y in &ys {
                        unsafe { y.write_u32(&vec![f32::NAN.to_bits(); y.len() / 4]) };
                    }
                    let cmd = d.begin().unwrap().with_independent_rows(true);
                    for w in &weights {
                        let set = w.iter().zip(&ys).collect::<Vec<_>>();
                        if joined {
                            assert!(affine::project_vector_set(&cmd, &set, &x, rows));
                        } else {
                            for (w, y) in set {
                                affine::project(&cmd, w, &x, y, rows);
                            }
                        }
                    }
                    let gpu = cmd.finish().unwrap();
                    let got = ys
                        .iter()
                        .flat_map(|y| unsafe { y.read_u32(y.len() / 4) })
                        .collect::<Vec<_>>();
                    assert!(got.iter().all(|&b| f32::from_bits(b).is_finite()));
                    match &expected {
                        None => expected = Some(got),
                        Some(e) => assert!(
                            *e == got,
                            "vector set changed bits: planes={planes:?} rows={rows}"
                        ),
                    }
                    if round > 0 {
                        times[usize::from(joined)].push(gpu / copies as f64 * 1e6);
                    }
                }
            }
            if measure {
                let median = |v: &mut Vec<f64>| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                eprintln!(
                    "QWEN4_VECTOR_SET planes={planes:?} rows={rows} separate={:.2}us joined={:.2}us",
                    median(&mut times[0]),
                    median(&mut times[1])
                );
            }
        }
    }
}
#[test]
fn qwen4_vector_set_is_exact() {
    qwen4_vector_set(false);
}
#[test]
#[ignore = "joined decode projection timing"]
fn qwen4_vector_set_cost() {
    qwen4_vector_set(true);
}

/// q4b_hc_combine_norm_bf_status (and the F32-plane
/// q4b_hc_combine_norm_status) against the unfused norm followed by
/// q4x_layer_status: the same residual and norm plane bit for bit, and the
/// same bad-flag word for clean rows, a non-finite residual value, a routing
/// fault and an oversized QSA selection.
#[test]
fn qwen4_status_norm_matches_separate_status() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let (width, wide) = (2048usize, 8192usize);
    let eps = super::super::residual::EPS.to_bits();
    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
    let words = |n: usize, f: &dyn Fn(usize) -> u32| {
        d.upload(&(0..n).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>())
            .unwrap()
    };
    let rows = 37;
    let normw = words(wide, &|i| bf(0.6 + (i * 13 % 29) as f32 * 0.03).to_bits());
    let gain = words(rows * 4, &|i| bf(0.4 + (i % 9) as f32 * 0.11).to_bits());
    let h0 = (0..rows * wide)
        .map(|i| bf(((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 4)).to_bits())
        .collect::<Vec<_>>();
    // (name, NaN delta element, invalid row, QSA count row)
    let cases: &[(&str, Option<usize>, Option<usize>, Option<usize>)] = &[
        ("clean", None, None, None),
        ("nonfinite", Some(19 * width + 1500), None, None),
        ("routing", None, Some(30), None),
        ("selection", None, None, Some(4)),
        ("all", Some(36 * width + 2047), Some(0), Some(36)),
    ];
    // The 1024-thread F32 kernels must also equal the 256-thread ones.
    let mut f32_results = std::collections::HashMap::new();
    for variant in 0..3 {
        let (fused_name, plain_name, plane_words, threads) = match variant {
            0 => (
                "q4b_hc_combine_norm_bf_status",
                "q4b_hc_combine_norm_bf",
                rows * wide / 2,
                256,
            ),
            1 => (
                "q4b_hc_combine_norm_status",
                "q4b_hc_combine_norm",
                rows * wide,
                256,
            ),
            _ => (
                "q4b_hc_combine_norm_status_wide",
                "q4b_hc_combine_norm_wide",
                rows * wide,
                1024,
            ),
        };
        for &(name, nan, invalid_row, count_row) in cases {
            for qsa in [false, true] {
                let delta = words(rows * width, &|i| {
                    if Some(i) == nan {
                        f32::NAN.to_bits()
                    } else {
                        bf(((i * 5 % 11) as f32 - 5.) * 2f32.powi((i % 7) as i32 - 5)).to_bits()
                    }
                });
                let invalid = words(rows, &|r| u32::from(Some(r) == invalid_row));
                let counts = words(rows, &|r| if Some(r) == count_row { 513 } else { 512 });
                let mut results = Vec::new();
                for fused in [false, true] {
                    let h = d
                        .upload(&h0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                        .unwrap();
                    let norm = d.alloc(rows * wide * 4).unwrap();
                    let bad = words(1, &|_| 0);
                    let cmd = d.begin().unwrap();
                    if fused {
                        cmd.dispatch(
                            fused_name,
                            &[&h, &delta, &gain, &normw, &norm, &invalid, &counts, &bad],
                            &[width as u32, 4, eps, rows as u32, qsa as u32],
                            [4, rows, 1],
                            threads,
                        );
                    } else {
                        cmd.dispatch(
                            plain_name,
                            &[&h, &delta, &gain, &normw, &norm],
                            &[width as u32, 4, eps],
                            [4, rows, 1],
                            threads,
                        );
                        cmd.dispatch(
                            "q4x_layer_status",
                            &[&invalid, &counts, &h, &bad],
                            &[rows as u32, (rows * wide) as u32, qsa as u32],
                            [(rows * wide).div_ceil(256), 1, 1],
                            256,
                        );
                    }
                    cmd.finish().unwrap();
                    results.push(unsafe {
                        (
                            h.read_u32(rows * wide),
                            norm.read_u32(plane_words),
                            bad.read_u32(1)[0],
                        )
                    });
                }
                assert!(
                    results[0].0 == results[1].0,
                    "{fused_name} {name} qsa={qsa}: residual"
                );
                assert!(
                    results[0].1 == results[1].1,
                    "{fused_name} {name} qsa={qsa}: norm plane"
                );
                assert_eq!(
                    results[0].2, results[1].2,
                    "{fused_name} {name} qsa={qsa}: bad flags"
                );
                if name == "all" {
                    assert_eq!(results[1].2, if qsa { 7 } else { 5 });
                }
                if variant > 0 {
                    if let Some(narrow) = f32_results.insert((name, qsa), results.clone()) {
                        assert!(
                            narrow == results,
                            "{fused_name} {name} qsa={qsa}: 1024 vs 256 threads"
                        );
                    }
                }
            }
        }
    }
}

/// q4b_fold_combine_norm_status against q4b_fold followed by
/// q4b_hc_combine_norm_status: the same FFN output, residual, norm plane and
/// status word, bit for bit, for one to four decode rows, a NaN expert
/// output, a routing fault and an oversized QSA selection.
#[test]
fn qwen4_fold_norm_matches_fold_then_norm() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let (width, wide, active) = (2048usize, 8192usize, 8usize);
    let eps = super::super::residual::EPS.to_bits();
    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
    let words = |n: usize, f: &dyn Fn(usize) -> u32| {
        d.upload(&(0..n).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>())
            .unwrap()
    };
    let normw = words(wide, &|i| bf(0.6 + (i * 13 % 29) as f32 * 0.03).to_bits());
    for rows in 1..=4usize {
        for &(name, nan, invalid_row, count_row) in &[
            ("clean", None, None, None),
            (
                "nan",
                Some(rows / 2 * active * width + 3 * width + 77),
                None,
                None,
            ),
            ("flags", None, Some(rows - 1), Some(0)),
        ] {
            for qsa in [false, true] {
                let routed = words(rows * active * width, &|i| {
                    if Some(i) == nan {
                        f32::NAN.to_bits()
                    } else {
                        bf(((i * 5 % 17) as f32 - 8.) * 2f32.powi((i % 7) as i32 - 6)).to_bits()
                    }
                });
                let weights = words(rows * active, &|i| {
                    bf(0.05 + (i % 11) as f32 * 0.021).to_bits()
                });
                let shared = words(rows * width, &|i| {
                    bf(((i * 3 % 13) as f32 - 6.) * 0.013).to_bits()
                });
                let scale = words(rows, &|i| bf(0.3 + i as f32 * 0.17).to_bits());
                let gain = words(rows * 4, &|i| bf(0.4 + (i % 9) as f32 * 0.11).to_bits());
                let invalid = words(rows, &|r| u32::from(Some(r) == invalid_row));
                let counts = words(rows, &|r| if Some(r) == count_row { 513 } else { 512 });
                let h0 = (0..rows * wide)
                    .flat_map(|i| {
                        bf(((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 4)).to_le_bytes()
                    })
                    .collect::<Vec<_>>();
                let mut results = Vec::new();
                for fused in [false, true] {
                    let h = d.upload(&h0).unwrap();
                    let output = words(rows * width, &|_| f32::NAN.to_bits());
                    let norm = d.alloc(rows * wide * 4).unwrap();
                    let bad = words(1, &|_| 0);
                    let p = [width as u32, 4, eps, rows as u32, qsa as u32];
                    let cmd = d.begin().unwrap();
                    if fused {
                        cmd.dispatch(
                            "q4b_fold_combine_norm_status",
                            &[
                                &routed, &weights, &shared, &scale, &output, &h, &gain, &normw,
                                &norm, &invalid, &counts, &bad,
                            ],
                            &p,
                            [4, rows, 1],
                            1024,
                        );
                    } else {
                        cmd.dispatch(
                            "q4b_fold",
                            &[&routed, &weights, &shared, &scale, &output],
                            &[rows as u32],
                            [(rows * width).div_ceil(256), 1, 1],
                            256,
                        );
                        cmd.dispatch(
                            "q4b_hc_combine_norm_status",
                            &[&h, &output, &gain, &normw, &norm, &invalid, &counts, &bad],
                            &p,
                            [4, rows, 1],
                            256,
                        );
                    }
                    cmd.finish().unwrap();
                    results.push(unsafe {
                        (
                            output.read_u32(rows * width),
                            h.read_u32(rows * wide),
                            norm.read_u32(rows * wide),
                            bad.read_u32(1)[0],
                        )
                    });
                }
                let what = format!("rows={rows} {name} qsa={qsa}");
                assert!(results[0].0 == results[1].0, "{what}: FFN output");
                assert!(results[0].1 == results[1].1, "{what}: residual");
                assert!(results[0].2 == results[1].2, "{what}: norm plane");
                assert_eq!(results[0].3, results[1].3, "{what}: bad flags");
                if name == "flags" {
                    assert_eq!(results[1].3 & 6, if qsa { 6 } else { 4 }, "{what}");
                }
                if name == "nan" {
                    assert_eq!(results[1].3 & 1, 1, "{what}");
                }
            }
        }
    }
}

/// Decode HC site: q4b_hc_combine_norm + q4a_hc_down_cooperative against
/// q4b_hc_combine + q4a_hc_norm_down (residual, norm plane, low, gains), bit
/// for bit, and (measure) per-site cost with distinct weights per site.
fn qwen4_hc_norm_down(measure: bool) {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    if !d.tensor_accelerated() {
        return;
    }
    let (width, wide, low) = (2048usize, 8192usize, 256usize);
    let eps = super::super::residual::EPS.to_bits();
    let weight = |n: usize, salt: usize| {
        let mut data = (0..wide * n / 2)
            .map(|i| ((i * 2654435761usize + salt * 977) >> 9) as u8)
            .collect::<Vec<_>>();
        for bias in [false, true] {
            data.extend((0..wide * n / 64).flat_map(|i| {
                half::bf16::from_f32(if bias {
                    ((i * 31 + salt) % 41) as f32 * 0.0003 - 0.006
                } else {
                    0.0004 + ((i * 17 + salt) % 23) as f32 * 0.00007
                })
                .to_le_bytes()
            }));
        }
        d.upload(&data).unwrap()
    };
    let bf = |v: f32| half::bf16::from_f32(v).to_f32();
    let floats = |n: usize, f: &dyn Fn(usize) -> f32| {
        d.upload(&(0..n).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<_>>())
            .unwrap()
    };
    let copies = if measure { 120 } else { 1 };
    let weights = (0..copies)
        .map(|c| {
            (
                weight(low, c),
                weight(4, c + 1000),
                floats(wide, &|i| bf(0.6 + ((i + c) * 13 % 29) as f32 * 0.03)),
            )
        })
        .collect::<Vec<_>>();
    for rows in [1usize, 2, 4] {
        let h0 = (0..rows * wide)
            .map(|i| bf(((i * 7 % 13) as f32 - 6.) * 2f32.powi((i % 9) as i32 - 4)).to_bits())
            .collect::<Vec<_>>();
        let delta = floats(rows * width, &|i| {
            bf(((i * 5 % 11) as f32 - 5.) * 2f32.powi((i % 7) as i32 - 5))
        });
        let old_gain = floats(rows * 4, &|i| bf(0.4 + i as f32 * 0.11));
        let mk = |n: usize| d.alloc(n * 4).unwrap();
        let ks_terms = mk(rows * (low / 8 + 1) * wide / 2);
        let ks_count = mk(rows * (low / 8 + 1));
        unsafe { ks_count.write_u32(&vec![0; rows * (low / 8 + 1)]) };
        let (h, norm, lo, gain) = (
            mk(rows * wide),
            mk(rows * wide),
            mk(rows * low),
            mk(rows * 4),
        );
        // 0: combine_norm + cooperative down; 1: combine + norm_down;
        // 2: norm_down alone (the producer epilogue committed the residual).
        let modes = [
            "split",
            "combine+norm_down",
            "norm_down",
            "split_o4",
            "combine+norm_down4",
            "combine+norm_down2",
            "combine+norm_down_ks",
            "norm_down_ks",
        ];
        let mut expected = None;
        let mut times = vec![Vec::new(); modes.len()];
        for round in 0..if measure { 6 } else { 1 } {
            for i in 0..modes.len() {
                let mode = (i + round) % modes.len();
                unsafe {
                    h.write_u32(&h0);
                    for b in [&norm, &lo, &gain] {
                        b.write_u32(&vec![f32::NAN.to_bits(); b.len() / 4]);
                    }
                }
                let cmd = d.begin().unwrap();
                for (down, inject, normw) in &weights {
                    if mode == 0 || mode == 3 {
                        cmd.dispatch(
                            "q4b_hc_combine_norm",
                            &[&h, &delta, &old_gain, normw, &norm],
                            &[width as u32, 4, eps],
                            [4, rows, 1],
                            256,
                        );
                        if mode == 3 {
                            cmd.dispatch(
                                "q4a_hc_down_o4",
                                &[down, inject, &norm, &lo, &gain],
                                &[rows as u32],
                                [low / 4 + 1, rows, 1],
                                128,
                            );
                        } else {
                            cmd.dispatch(
                                "q4a_hc_down_cooperative",
                                &[down, inject, &norm, &lo, &gain],
                                &[rows as u32],
                                [low + 4, rows, 1],
                                128,
                            );
                        }
                    } else {
                        if mode == 1 || (4..=6).contains(&mode) {
                            cmd.dispatch(
                                "q4b_hc_combine",
                                &[&h, &delta, &old_gain],
                                &[width as u32, rows as u32],
                                [(rows * wide).div_ceil(256), 1, 1],
                                256,
                            );
                        }
                        let columns = match mode {
                            4 => 4,
                            5 => 2,
                            _ => 8,
                        };
                        if mode >= 6 {
                            cmd.dispatch(
                                "q4a_hc_norm_down_ks",
                                &[
                                    down, inject, &h, normw, &norm, &lo, &gain, &ks_terms,
                                    &ks_count,
                                ],
                                &[eps],
                                [4 * (low / 8 + 1), rows, 1],
                                256,
                            );
                            continue;
                        }
                        cmd.dispatch(
                            match columns {
                                4 => "q4a_hc_norm_down4",
                                2 => "q4a_hc_norm_down2",
                                _ => "q4a_hc_norm_down",
                            },
                            &[down, inject, &h, normw, &norm, &lo, &gain],
                            &[eps],
                            [low / columns + 1, rows, 1],
                            256,
                        );
                    }
                }
                let gpu = cmd.finish().unwrap();
                if !matches!(mode, 2 | 7 | 9) && copies == 1 {
                    let got = unsafe {
                        (
                            h.read_u32(rows * wide),
                            norm.read_u32(rows * wide),
                            lo.read_u32(rows * low),
                            gain.read_u32(rows * 4),
                        )
                    };
                    assert!(
                        got.2
                            .iter()
                            .chain(&got.3)
                            .all(|&b| f32::from_bits(b).is_finite())
                    );
                    match &expected {
                        None => expected = Some(got),
                        Some(e) => {
                            assert!(got.0 == e.0, "residual rows={rows}");
                            assert!(got.1 == e.1, "norm rows={rows}");
                            assert!(got.2 == e.2, "low rows={rows}");
                            assert!(got.3 == e.3, "gain rows={rows}");
                        }
                    }
                }
                if round > 0 {
                    times[mode].push(gpu / copies as f64 * 1e6);
                }
            }
        }
        if measure {
            let summary = modes
                .iter()
                .zip(&times)
                .map(|(m, t)| {
                    let mut t = t.clone();
                    t.sort_by(f64::total_cmp);
                    format!("{m}={:.2}us", t[t.len() / 2])
                })
                .collect::<Vec<_>>();
            eprintln!("QWEN4_HC_NORM_DOWN rows={rows} {}", summary.join(" "));
        }
    }
}
#[test]
fn qwen4_hc_norm_down_is_exact() {
    qwen4_hc_norm_down(false);
}
#[test]
#[ignore = "HC norm+down timing"]
fn qwen4_hc_norm_down_cost() {
    qwen4_hc_norm_down(true);
}

/// Diagnostic: a decode GEMV streaming cold weights vs the same GEMV right
/// after q4x_touch read them (system-cache warm). Prices cross-kernel weight
/// prefetch into latency-bound launches.
#[test]
#[ignore = "cache prefetch timing"]
fn qwen4_prefetch_warm_cost() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let sink = d.alloc(64).unwrap();
    for (k, n) in [
        (2048usize, 8192usize),
        (4096, 2048),
        (2048, 12288),
        (2048, 24576),
    ] {
        let bytes = k * n / 2 + 2 * (k * n / 64) * 2;
        let copies = (480 << 20) / bytes + 1;
        let weights = (0..copies)
            .map(|c| {
                d.upload(
                    &(0..bytes)
                        .map(|i| ((i * 2654435761usize + c * 97) >> 7) as u8)
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let x = d
            .upload(
                &(0..k)
                    .flat_map(|i| (((i % 13) as f32 - 6.) * 0.01).to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let y = d.alloc(n * 4).unwrap();
        let gemv = |cmd: &crate::Commands<'_>, w: &crate::device::Buffer| {
            cmd.dispatch(
                "q4a_mvx_o1u4",
                &[w, &x, &y],
                &[k as u32, n as u32, 1, 4, 64, 1, 0],
                [n.div_ceil(4), 1, 1],
                128,
            );
        };
        let touch = |cmd: &crate::Commands<'_>, w: &crate::device::Buffer, groups: usize| {
            cmd.dispatch(
                "q4x_touch",
                &[w, &sink],
                &[bytes as u32, 7],
                [groups, 1, 1],
                256,
            );
        };
        let mut best = [f64::MAX; 4];
        for _ in 0..5 {
            for (mode, slot) in best.iter_mut().enumerate() {
                let cmd = d.begin().unwrap();
                for w in &weights {
                    match mode {
                        0 => gemv(&cmd, w),
                        1 => touch(&cmd, w, 256),
                        2 => {
                            touch(&cmd, w, 256);
                            gemv(&cmd, w);
                        }
                        _ => {
                            gemv(&cmd, w);
                            gemv(&cmd, w);
                        }
                    }
                }
                *slot = slot.min(cmd.finish().unwrap() / copies as f64 * 1e6);
            }
        }
        eprintln!(
            "QWEN4_PREFETCH k={k} n={n} mb={:.1} cold_gemv={:.2}us touch={:.2}us touch+gemv={:.2}us warm_gemv~{:.2}us gemv_twice={:.2}us",
            bytes as f64 / 1e6,
            best[0],
            best[1],
            best[2],
            best[2] - best[1],
            best[3]
        );
    }
}

/// matmul2d throughput ceiling (operands in threadgroup memory).
#[test]
#[ignore = "tensor throughput diagnostic"]
fn qwen4_matmul_peak() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let y = d.alloc(1 << 20).unwrap();
    for (name, m, n, k) in [
        ("q4x_peak_64_32_128", 64, 32, 128),
        ("q4x_peak_32_64_64", 32, 64, 64),
        ("q4x_peak_64_64_64", 64, 64, 64),
        ("q4x_peak_128_64_32", 128, 64, 32),
        ("q4x_peak_64_64_128", 64, 64, 128),
        ("q4x_peak_32_64_128", 32, 64, 128),
        ("q4x_peak_32_32_128", 32, 32, 128),
        ("q4x_peak_64_32_64", 64, 32, 64),
        ("q4x_peak_128_32_64", 128, 32, 64),
    ] {
        let reps = 512u32;
        let groups = 4096;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let cmd = d.begin().unwrap();
            cmd.dispatch(name, &[&y], &[reps], [groups, 1, 1], 128);
            best = best.min(cmd.finish().unwrap());
        }
        let flops = 2.0 * (m * n * k) as f64 * reps as f64 * groups as f64;
        eprintln!(
            "QWEN4_MATMUL_PEAK {name} {:.1} TFLOPS ({:.0} us)",
            flops / best / 1e12,
            best * 1e6
        );
    }
}

/// Fixed cost of one serial dispatch: N near-empty dispatches per command.
#[test]
#[ignore = "dispatch overhead diagnostic"]
fn qwen4_dispatch_overhead() {
    let d = MetalDevice::new_qwen4_planned(Some(3 << 30), 3 << 30).unwrap();
    let w = d.alloc(1 << 20).unwrap();
    let sink = d.alloc(64).unwrap();
    for (groups, threads) in [(1usize, 32usize), (40, 256), (320, 256)] {
        for n in [1usize, 100, 600] {
            let mut best = f64::MAX;
            for _ in 0..7 {
                let cmd = d.begin().unwrap();
                for _ in 0..n {
                    cmd.dispatch(
                        "q4x_touch",
                        &[&w, &sink],
                        &[0u32, 7],
                        [groups, 1, 1],
                        threads,
                    );
                }
                best = best.min(cmd.finish().unwrap());
            }
            eprintln!(
                "QWEN4_DISPATCH groups={groups} threads={threads} n={n} total_us={:.1} per_us={:.2}",
                best * 1e6,
                best * 1e6 / n as f64
            );
        }
    }
    // Read bandwidth at decode-projection sizes (distinct buffers per
    // dispatch so the SLC does not serve the repeats).
    let big = (0..8)
        .map(|_| d.alloc(300 << 20).unwrap())
        .collect::<Vec<_>>();
    for mb in [4.5f64, 9.0, 36.0, 286.0] {
        let bytes = (mb * (1 << 20) as f64) as u32 / 16 * 16;
        for groups in [320usize, 640, 1280, 2560] {
            let mut best = f64::MAX;
            for r in 0..7 {
                let cmd = d.begin().unwrap();
                cmd.dispatch(
                    "q4x_touch",
                    &[&big[r % 8], &sink],
                    &[bytes, 7],
                    [groups, 1, 1],
                    256,
                );
                best = best.min(cmd.finish().unwrap());
            }
            eprintln!(
                "QWEN4_BANDWIDTH mb={mb} groups={groups} us={:.1} gbs={:.0}",
                best * 1e6,
                bytes as f64 / best / 1e9
            );
        }
    }
}

/// Sustained-load clock check: the same fixed matmul command back to back
/// for QWEN4_SUSTAIN_SECONDS (default 4); GPU time per command over time.
#[test]
#[ignore = "sustained GPU throughput diagnostic"]
fn qwen4_sustained_throughput() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let y = d.alloc(1 << 20).unwrap();
    let seconds = std::env::var("QWEN4_SUSTAIN_SECONDS").map_or(4.0, |v| v.parse().unwrap());
    let start = std::time::Instant::now();
    let mut line = Vec::new();
    while start.elapsed().as_secs_f64() < seconds {
        let cmd = d.begin().unwrap();
        cmd.dispatch("q4x_peak_64_32_64", &[&y], &[64u32], [4096, 1, 1], 128);
        let gpu = cmd.finish().unwrap();
        line.push((start.elapsed().as_secs_f64(), gpu * 1e3));
    }
    for chunk in line.chunks(line.len().div_ceil(16)) {
        let t = chunk[0].0;
        let mut g = chunk.iter().map(|c| c.1).collect::<Vec<_>>();
        g.sort_by(f64::total_cmp);
        eprintln!(
            "QWEN4_SUSTAIN t={t:.2}s gpu_ms={:.3} n={}",
            g[g.len() / 2],
            g.len()
        );
    }
}

/// Is a matmul2d element independent of K splitting and execution scope?
#[test]
#[ignore = "tensor arithmetic diagnostic"]
fn qwen4_matmul_ksplit() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    for seed in 0..4u32 {
        let x = (0..16 * 256)
            .map(|i| {
                ((i as u32).wrapping_mul(2654435761).wrapping_add(seed * 977) >> 9) as f32
                    / 8388608.0
                    - 0.5
            })
            .collect::<Vec<f32>>();
        let w = (0..32 * 256)
            .flat_map(|i| {
                half::bf16::from_f32(
                    ((i as u32).wrapping_mul(40503).wrapping_add(seed * 31) % 1000) as f32 / 500.0
                        - 1.0,
                )
                .to_le_bytes()
            })
            .collect::<Vec<u8>>();
        let xb = d
            .upload(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let wb = d.upload(&w).unwrap();
        let y = d.alloc(6 * 512 * 4).unwrap();
        let cmd = d.begin().unwrap();
        cmd.dispatch("q4x_ksplit", &[&xb, &wb, &y], &[0u32], [1, 1, 1], 128);
        cmd.finish().unwrap();
        let out = unsafe { y.read_u32(6 * 512) };
        let base = &out[..512];
        let diffs = (1..6)
            .map(|v| {
                out[v * 512..(v + 1) * 512]
                    .iter()
                    .zip(base)
                    .filter(|(a, b)| a != b)
                    .count()
            })
            .collect::<Vec<_>>();
        eprintln!("QWEN4_KSPLIT seed={seed} split2/4/8 simdgroup1 simdgroup8 diffs={diffs:?}");
    }
}

/// Cooperative tensor element layouts for single-SIMD matmul2d shapes.
#[test]
#[ignore = "tensor layout diagnostic"]
fn qwen4_matmul_layout() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let labels = [
        "8x16x32 TR",
        "16x16x32 TR",
        "8x32x32",
        "16x32x32",
        "16x32x32 TR",
        "8x32x32 TR",
        "bfL 16x8x32 TR",
        "bfL 16x16x32 TR",
        "bfL 32x8x32 TR",
        "bfL 32x8x32 TL",
        "bfL 32x8x32",
        "8x64x32",
        "bfL 64x8x32 TR",
        "bfL 32x8x64 TR",
        "bfL 32x16x32 TR",
        "bb 32x32x32 TR",
        "bb 32x8x32 TR",
        "bb 64x32x32 TR",
    ];
    let only = std::env::var("LAYOUT_FROM")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    for (case, label) in labels.iter().enumerate().skip(only) {
        let y = d.alloc(1 << 20).unwrap();
        let cmd = d.begin().unwrap();
        cmd.dispatch("q4x_layout", &[&y], &[case as u32], [1, 1, 1], 32);
        cmd.finish().unwrap();
        let out = unsafe { y.read_u32(1 << 18) }
            .into_iter()
            .map(|v| v as i32)
            .collect::<Vec<_>>();
        let (lc, rc, dc) = (out[0] as usize, out[1] as usize, out[2] as usize);
        let per = 3 * (lc + rc + dc);
        eprintln!("QWEN4_LAYOUT {label} capacities left={lc} right={rc} dest={dc}");
        for lane in [0usize, 1, 2, 3, 4, 5, 8, 16, 31] {
            let o = &out[4 + lane * per..4 + (lane + 1) * per];
            let fmt = |s: &[i32]| {
                s.chunks(3)
                    .map(|c| {
                        if c[0] != 0 {
                            format!("{},{}", c[1], c[2])
                        } else {
                            "-".into()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            eprintln!(
                "QWEN4_LAYOUT {label} lane={lane} L[{}] R[{}] D[{}]",
                fmt(&o[..3 * lc]),
                fmt(&o[3 * lc..3 * (lc + rc)]),
                fmt(&o[3 * (lc + rc)..])
            );
        }
    }
}

/// Does a matmul2d element depend on the order of its contraction terms?
#[test]
#[ignore = "tensor arithmetic diagnostic"]
fn qwen4_matmul_kperm() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    for seed in 0..3u32 {
        let x = (0..16 * 256)
            .map(|i| {
                let v = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed * 977) >> 9) as f32
                    / 8388608.0
                    - 0.5;
                // Wide magnitude spread so reassociation shows up.
                v * [1.0f32, 1e-3, 37.0, 1e-5][(i * 7 + seed as usize) % 4]
            })
            .collect::<Vec<f32>>();
        let w = (0..32 * 256)
            .flat_map(|i| {
                half::bf16::from_f32(
                    ((i as u32).wrapping_mul(40503).wrapping_add(seed * 31) % 1000) as f32 / 500.0
                        - 1.0,
                )
                .to_le_bytes()
            })
            .collect::<Vec<u8>>();
        let xb = d
            .upload(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let wb = d.upload(&w).unwrap();
        let mut outs = Vec::new();
        for perm in 0..6u32 {
            let y = d.alloc(512 * 4).unwrap();
            let cmd = d.begin().unwrap();
            cmd.dispatch("q4x_kperm", &[&xb, &wb, &y], &[perm], [1, 1, 1], 32);
            cmd.finish().unwrap();
            outs.push(unsafe { y.read_u32(512) });
        }
        // CPU sequential f32 reference (unpermuted) for scale.
        let wf = w
            .chunks(2)
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect::<Vec<_>>();
        let seq = (0..512)
            .map(|e| {
                let (m, n) = (e / 32, e % 32);
                let mut s = 0f32;
                for k in 0..256 {
                    s = x[m * 256 + k].mul_add(wf[n * 256 + k], s);
                }
                s.to_bits()
            })
            .collect::<Vec<_>>();
        let diffs = (1..6)
            .map(|v| outs[v].iter().zip(&outs[0]).filter(|(a, b)| a != b).count())
            .collect::<Vec<_>>();
        let cpu = outs[0].iter().zip(&seq).filter(|(a, b)| a != b).count();
        eprintln!(
            "QWEN4_KPERM seed={seed} rev8/rev32/mul5_32/rev256/interleave32 diffs={diffs:?} vs_cpu_fma_seq={cpu}"
        );
    }
}

/// Resident threadgroups versus threadgroup memory (latency-bound chains).
#[test]
#[ignore = "occupancy diagnostic"]
fn qwen4_tg_occupancy() {
    let d = MetalDevice::new_qwen4_planned(Some(1 << 30), 1 << 30).unwrap();
    let chain = d
        .upload(
            &(0..1u32 << 16)
                .flat_map(|i| (i.wrapping_mul(40503).wrapping_add(7) % (1 << 16)).to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let sink = d.alloc(64).unwrap();
    for threads in [128usize, 64, 32] {
        for bytes in [1024usize, 4096, 8192, 12288, 16384, 20480, 24576, 32768] {
            let name = format!("q4x_occupancy_{bytes}");
            let mut best = f64::MAX;
            for _ in 0..5 {
                let cmd = d.begin().unwrap();
                cmd.dispatch(
                    &name,
                    &[&chain, &sink],
                    &[0u32],
                    [8192 * 128 / threads, 1, 1],
                    threads,
                );
                best = best.min(cmd.finish().unwrap());
            }
            eprintln!(
                "QWEN4_OCCUPANCY threads={threads} tg_bytes={bytes} us={:.0}",
                best * 1e6
            );
        }
    }
}

/// Mixed ticks (decode rows, vector-class and matrix-class prompt spans in
/// one tick) against serial prefill/decode, full vocabulary, bit for bit:
/// as one pass and as the vector/matrix pass pair (FlashNext::vector_rows).
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint mixed-tick replay"]
fn qwen4_mixed_ticks_match_serial_logits() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    m.prefix = Default::default();
    let prompt = |s: u32, n: u32| {
        (0..n)
            .map(|i| 1000 + (i * 37 + s * 101) % 90000)
            .collect::<Vec<u32>>()
    };
    // a decodes; b (1500) and d (700) take the matrix contract; c (45) and
    // e (20) the vector one.
    let (a, b, c, d, e) = (
        prompt(1, 60),
        prompt(2, 1500),
        prompt(3, 45),
        prompt(4, 700),
        prompt(5, 20),
    );
    let mut serial = vec![m.prefill(0, &a).unwrap()];
    let mut tokens = Vec::new();
    for step in 0..10 {
        tokens.push(greedy(&serial[step]));
        serial.push(m.forward(tokens[step]).unwrap());
    }
    let reference = [(1, &b), (2, &c), (3, &d), (1, &e)].map(|(slot, p)| {
        m.reset();
        m.prefill(slot, p).unwrap()
    });
    for split in [true, false] {
        super::serving::SPLIT_MIXED_FOR_TEST.with(|v| v.set(split));
        m.reset();
        assert_eq!(m.prefill(0, &a).unwrap(), serial[0]);
        // c before b: the first tick holds the decode row, c's whole vector
        // span and a matrix slice of b.
        m.prefill_begin(2, c.clone()).unwrap();
        m.prefill_begin(1, b.clone()).unwrap();
        let mut finished = Vec::new();
        for step in 1..=10 {
            let (logits, complete) = m
                .forward_mixed(
                    &[(0, tokens[step - 1], m.slots[0].length as u32)],
                    usize::MAX,
                )
                .unwrap();
            assert_eq!(logits, serial[step], "split={split} decode step {step}");
            finished.extend(complete);
        }
        while finished.len() < 2 {
            finished.extend(m.forward_mixed(&[], usize::MAX).unwrap().1);
        }
        // No decode rows: e (vector) beside d (matrix).
        m.prefill_begin(1, e.clone()).unwrap();
        m.prefill_begin(3, d.clone()).unwrap();
        while finished.len() < 4 {
            finished.extend(m.forward_mixed(&[], usize::MAX).unwrap().1);
        }
        for (slot, logits, used) in finished {
            let expected = match (slot, used) {
                (1, 1500) => &reference[0],
                (2, 45) => &reference[1],
                (3, 700) => &reference[2],
                (1, 20) => &reference[3],
                other => panic!("unexpected completion {other:?}"),
            };
            assert!(
                logits == *expected,
                "split={split} slot {slot} ({used} tokens) completion logits"
            );
        }
        eprintln!("QWEN4_MIXED_TICKS split={split} exact=true");
    }
    super::serving::SPLIT_MIXED_FOR_TEST.with(|v| v.set(true));
}

/// Diagnostic: how often consecutive prompt rows select the same sparse
/// blocks (last QSA layer), on a real token file (QWEN4_SEL_TOKENS, JSON).
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL + QWEN4_SEL_TOKENS; selection overlap diagnostic"]
fn qwen4_selection_overlap() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let tokens: Vec<u32> = serde_json::from_str(
        &std::fs::read_to_string(std::env::var("QWEN4_SEL_TOKENS").unwrap()).unwrap(),
    )
    .unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    m.prefix = Default::default();
    m.prefill_begin(0, tokens.clone()).unwrap();
    let mut done = 0;
    while done < 1 {
        let before = m.pending.front().map_or(0, |p| p.offset);
        let (_, complete) = m.forward_mixed(&[], m.capacity).unwrap();
        done += complete.len();
        let after = m.pending.front().map_or(tokens.len(), |p| p.offset);
        let n = after - before;
        if before < 2048 || n < 64 {
            continue;
        }
        let selected = unsafe { m.scratch.qsa.selected.read_u32(n * 512) };
        let counts = unsafe { m.scratch.qsa.counts.read_u32(n) };
        let (mut same, mut same_tiles, mut overlap, mut pairs) = (0, 0usize, 0usize, 0);
        for r in 0..n - 1 {
            let (a, b) = (
                &selected[r * 512..r * 512 + 512],
                &selected[(r + 1) * 512..(r + 2) * 512],
            );
            if counts[r] != 512 || counts[r + 1] != 512 {
                continue;
            }
            pairs += 1;
            same += (a == b) as usize;
            // leading 8-block tiles (32 tokens) identical
            same_tiles += (0..64)
                .take_while(|&t| a[t * 8..t * 8 + 8] == b[t * 8..t * 8 + 8])
                .count();
            let set: std::collections::HashSet<_> = a.iter().collect();
            overlap += b.iter().filter(|x| set.contains(x)).count();
        }
        eprintln!(
            "QWEN4_SEL pass rows={n} from={before} pairs={pairs} identical={same} mean_leading_same_tiles={:.1}/64 mean_overlap={:.1}/512",
            same_tiles as f64 / pairs.max(1) as f64,
            overlap as f64 / pairs.max(1) as f64
        );
    }
}

/// Diagnostic: per-dispatch latency of the decode chain's tiny kernels in a
/// serial chain (q4a_small as the trivial floor).
#[test]
#[ignore = "small kernel latency timing"]
fn qwen4_small_kernel_latency() {
    let d = MetalDevice::new_qwen4_planned(Some(64 << 20), 64 << 20).unwrap();
    let a = d.alloc(1 << 20).unwrap();
    let b = d.alloc(1 << 20).unwrap();
    let c = d.alloc(1 << 20).unwrap();
    let e = d.alloc(1 << 20).unwrap();
    let f = d.alloc(1 << 20).unwrap();
    unsafe {
        a.write_u32(
            &(0..4096)
                .map(|i| (i as f32 * 0.37).sin().to_bits())
                .collect::<Vec<_>>(),
        )
    };
    unsafe { c.write_u32(&vec![1.0f32.to_bits(); 4096]) };
    let eps = 1e-6f32.to_bits();
    let kernels: Vec<(
        &str,
        Vec<&crate::device::Buffer>,
        Vec<u32>,
        [usize; 3],
        usize,
    )> = vec![
        ("q4a_small", vec![&a, &b], vec![256, 0], [1, 1, 1], 256),
        (
            "q4b_route",
            vec![&a, &b, &c, &e, &f],
            vec![1],
            [1, 1, 1],
            32,
        ),
        (
            "q4b_norm_rope",
            vec![&a, &c, &e, &b, &f],
            vec![256, 16, 512, 16 * 512, eps, 0],
            [16, 1, 1],
            32,
        ),
        (
            "q4b_norm_rope",
            vec![&a, &c, &e, &b, &f],
            vec![128, 4, 128, 512, eps, 0],
            [4, 1, 1],
            32,
        ),
        ("q4b_index_split", vec![&a, &b, &f], vec![1], [3, 1, 1], 256),
    ];
    for (name, bufs, p, grid, threads) in kernels {
        let count = 1000;
        let mut best = f64::MAX;
        for _ in 0..5 {
            let cmd = d.begin().unwrap();
            for _ in 0..count {
                cmd.dispatch(name, &bufs, &p, grid, threads);
            }
            best = best.min(cmd.finish().unwrap());
        }
        eprintln!(
            "QWEN4_SMALL {name} grid={grid:?} us_per_dispatch={:.3}",
            best / count as f64 * 1e6
        );
    }
}

/// The fused QSA decode prologue (q4b_qsa_decode_prologue) against the seven
/// launches it replaces: bit-identical decode logits over steps that cross
/// pooled-block boundaries, dense and sparse contexts, one to four rows.
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; full checkpoint decode exactness"]
fn qwen4_decode_prologue_exact() {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let mut m = FlashNext::load(Path::new(&path), 8192, 4, None).unwrap();
    m.prefix = Default::default();
    for (length, rows) in [(301u32, 1usize), (2101, 1), (517, 3), (2203, 4)] {
        let mut runs: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut forced: Vec<Vec<u32>> = Vec::new();
        for on in [true, false] {
            super::super::qsa::DECODE_PROLOGUE_FOR_TEST.with(|v| v.set(on));
            m.reset();
            let mut tokens = vec![0u32; rows];
            for slot in 0..rows {
                let prompt = (0..length + slot as u32 * 3)
                    .map(|i| 1000 + (i * 37 + slot as u32 * 1013) % 90000)
                    .collect::<Vec<_>>();
                tokens[slot] = greedy(&m.prefill(slot, &prompt).unwrap());
            }
            let mut steps = Vec::new();
            for step in 0..13 {
                if !on {
                    tokens = forced[step].clone();
                }
                let positions = (0..rows)
                    .map(|s| m.slots[s].length as u32)
                    .collect::<Vec<_>>();
                let out = m.forward_batch(&tokens, &positions).unwrap();
                if on {
                    forced.push(tokens.clone());
                }
                steps.push(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                for slot in 0..rows {
                    tokens[slot] = greedy(&out[slot * VOCAB..(slot + 1) * VOCAB]);
                }
            }
            runs.push(steps);
        }
        super::super::qsa::DECODE_PROLOGUE_FOR_TEST.with(|v| v.set(true));
        let differing = (0..runs[0].len())
            .filter(|&s| runs[0][s] != runs[1][s])
            .collect::<Vec<_>>();
        eprintln!("QWEN4_PROLOGUE_EXACT length={length} rows={rows} differing_steps={differing:?}");
        assert!(differing.is_empty());
    }
}
