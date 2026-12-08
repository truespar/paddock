use super::*;
use serde_json::Value;
use std::path::PathBuf;

fn fixture() -> (PathBuf, Value) {
    let dir = PathBuf::from(std::env::var("PADDOCK_FLASH_NEXT_MOE_REFERENCE").unwrap());
    let m: Value =
        serde_json::from_slice(&std::fs::read(dir.join("results.json")).unwrap()).unwrap();
    assert_eq!(m["complete"], true);
    assert_eq!(m["device"], "mps");
    (dir, m)
}
fn floats(p: PathBuf) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}
fn uints(p: PathBuf) -> Vec<u32> {
    std::fs::read(p)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}
fn upload(d: &MetalDevice, x: &[f32]) -> Buffer {
    d.upload(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap()
}
fn close(a: &[f32], b: &[f32], label: &str) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max = 0f32;
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        let e = (a - b).abs();
        max = max.max(e);
        // Declared before the first GPU run. Allows F32 reduction order
        // through HC/router/expert contractions, never a changed expert set.
        assert!(
            a.is_finite() && b.is_finite() && e <= 2e-4 + 3e-5 * b.abs(),
            "{label}[{i}]: {a} vs {b}, error {e}"
        );
    }
    max
}
fn rows<T: Copy>(all: &[T], ids: &[usize], width: usize) -> Vec<T> {
    ids.iter()
        .flat_map(|&r| all[r * width..(r + 1) * width].iter().copied())
        .collect()
}

#[test]
fn memory_bounds_are_exact_and_fail_before_allocation() {
    let d = MetalDevice::new(Some(
        Workspace::bytes(super::super::affine::MAX_ROWS).unwrap() as u64,
    ))
    .unwrap();
    for n in [0, super::super::affine::MAX_ROWS + 1, usize::MAX] {
        assert!(Workspace::bytes(n).is_err());
        assert!(Workspace::new(&d, n).is_err());
        assert_eq!(d.allocated_bytes(), 0);
    }
    for n in [1, 4, 9, 31, 128, 256, 512, 1024, 2048] {
        let s = Workspace::new(&d, n).unwrap();
        assert_eq!(d.allocated_bytes(), Workspace::bytes(n).unwrap() as u64);
        drop(s);
        assert_eq!(d.allocated_bytes(), 0);
    }
}

#[test]
#[ignore = "real elected GGUF + independent MPS full-FFN fixtures"]
fn complete_hc_routed_shared_ffn_matches_mps_across_schedules() {
    let (dir, m) = fixture();
    let map = MappedGguf::open(&PathBuf::from(
        m["model_files"][0]["path"].as_str().unwrap(),
    ))
    .unwrap();
    let d = MetalDevice::new(Some(3 << 30)).unwrap();
    assert!(Weights::load(&d, &map, 48).is_err());
    assert_eq!(d.allocated_bytes(), 0);
    for case in m["cases"].as_array().unwrap() {
        let layer = case["layer"].as_u64().unwrap() as usize;
        let key = case["id"].as_str().unwrap();
        let load = |name| floats(dir.join(format!("{key}.{name}.f32")));
        let (hidden, mixed, output, combined, act, down, shared, scale, prob) = (
            load("hidden"),
            load("mixed"),
            load("output"),
            load("combined"),
            load("act"),
            load("down"),
            load("shared"),
            load("shared_scale"),
            load("weights"),
        );
        let selected = uints(dir.join(format!("{key}.ids.u32")));
        let logits = load("logits");
        let w = Weights::load(&d, &map, layer).unwrap();
        let before = d.allocated_bytes();
        let s = Workspace::new(&d, 128).unwrap();
        let hc = residual::Workspace::new(&d, 128).unwrap();
        assert_eq!(
            d.allocated_bytes() - before,
            (Workspace::bytes(128).unwrap() + residual::Workspace::bytes(128).unwrap()) as u64
        );
        // Isolate routing with identical scores, independently of HC/matmul
        // reduction order. Every rank/tie must match exactly. The shared-gate
        // dummy does not affect topk; the full graph checks its real value.
        for first in [0, 128] {
            let n = (133 - first).min(128);
            let input = logits[first * 512..(first + n) * 512]
                .chunks(512)
                .flat_map(|r| r.iter().copied().chain(std::iter::once(0.)))
                .collect::<Vec<_>>();
            let input = upload(&d, &input);
            let cmd = d.begin().unwrap();
            cmd.dispatch(
                "iq_route512",
                &[&input, &s.ids, &s.weights, &s.shared_scale, &s.invalid],
                &[n as u32],
                [n, 1, 1],
                32,
            );
            cmd.submit().unwrap().wait().unwrap();
            assert_eq!(
                unsafe { s.ids.read_u32(n * 10) },
                selected[first * 10..(first + n) * 10]
            );
            close(
                &unsafe { s.weights.read_f32(0, n * 10) },
                &prob[first * 10..(first + n) * 10],
                "identical-input routing weights",
            );
        }
        // Permute logical rows: these stateless FFNs may not depend on row
        // ordering, request identity or whether a hot companion was admitted.
        let order = (0..133).map(|i| (i * 37 + 132) % 133).collect::<Vec<_>>();
        for chunk in [1, 4, 8, 9, 16, 31, 32, 33, 64, 128] {
            let mut error = 0f32;
            let mut reorders = 0;
            for ids in order.chunks(chunk) {
                let n = ids.len();
                let mut h = rows(&hidden, ids, residual::WIDE);
                h.extend([9876.5; 17]);
                let h = upload(&d, &h);
                let cmd = d.begin().unwrap();
                w.encode_ffn(&cmd, &h, &hc, &s, n, false, None).unwrap();
                cmd.submit().unwrap().wait().unwrap();
                assert_eq!(unsafe { s.invalid.read_u32(n) }, vec![0; n]);
                let actual_ids = unsafe { s.ids.read_u32(n * 10) };
                let expected_ids = rows(&selected, ids, 10);
                let mut aligned_prob = Vec::with_capacity(n * 10);
                for (r, &source) in ids.iter().enumerate() {
                    let a = &actual_ids[r * 10..(r + 1) * 10];
                    let e = &expected_ids[r * 10..(r + 1) * 10];
                    reorders += usize::from(a != e);
                    let (mut aset, mut eset) = (a.to_vec(), e.to_vec());
                    aset.sort_unstable();
                    eset.sort_unstable();
                    assert_eq!(
                        aset, eset,
                        "selected expert set layer={layer} chunk={chunk} source={source}"
                    );
                    // A rank swap inside the selected set is not an admission
                    // change. Keep exact set equality and match weights by id;
                    // the unchanged full output gate still prices fold order.
                    for expert in a {
                        aligned_prob.push(
                            prob[source * 10 + e.iter().position(|id| id == expert).unwrap()],
                        );
                    }
                }
                error = error.max(close(
                    &unsafe { s.output.read_f32(0, n * WIDTH) },
                    &rows(&output, ids, WIDTH),
                    "FFN output",
                ));
                close(
                    &unsafe { hc.mixed.read_f32(0, n * WIDTH) },
                    &rows(&mixed, ids, WIDTH),
                    "HC mixed",
                );
                close(
                    &unsafe { s.weights.read_f32(0, n * 10) },
                    &aligned_prob,
                    "router probabilities",
                );
                close(
                    &unsafe { s.shared_scale.read_f32(0, n) },
                    &rows(&scale, ids, 1),
                    "shared gate",
                );
                close(
                    &unsafe { s.shared_output.read_f32(0, n * WIDTH) },
                    &rows(&shared, ids, WIDTH),
                    "shared output",
                );
                close(
                    &unsafe { h.read_f32(0, n * residual::WIDE) },
                    &rows(&combined, ids, residual::WIDE),
                    "HC combined",
                );
                assert_eq!(unsafe { h.read_f32(n * residual::WIDE, 17) }, [9876.5; 17]);
            }
            eprintln!(
                "Flash Next full FFN layer={layer} chunk={chunk} max_abs={error} internal_rank_reorders={reorders}"
            );
        }
        // Independently gate fused activation/down and both occupancy arms,
        // including >64 hot rows. Use the exact MPS mixed input here so this
        // distinguishes expert arithmetic from upstream HC perturbations.
        for (grouped, tensor) in [(false, false), (true, false), (true, true)] {
            let x = upload(&d, &mixed[..128 * WIDTH]);
            unsafe {
                s.ids.write_u32(&selected[..128 * 10]);
            }
            let cmd = d.begin().unwrap();
            w.encode_experts(&cmd, &x, &s, 128, grouped, tensor);
            cmd.submit().unwrap().wait().unwrap();
            let ae = close(
                &unsafe { s.act.read_f32(0, 128 * 10 * FF) },
                &act[..128 * 10 * FF],
                "fused expert activation",
            );
            let de = close(
                &unsafe { s.down.read_f32(0, 128 * 10 * WIDTH) },
                &down[..128 * 10 * WIDTH],
                "expert down",
            );
            eprintln!(
                "Flash Next experts layer={layer} grouped={grouped} tensor={tensor} act={ae} down={de}"
            );
        }
        // Fail invalid bounds before encoding any work, not just before the
        // last projection. Caller retains the unchanged input and output.
        let h = upload(&d, &hidden[..residual::WIDE]);
        let prior = unsafe { s.output.read_u32(128 * WIDTH) };
        let cmd = d.begin().unwrap();
        for n in [0, 2, 129, usize::MAX] {
            assert!(w.encode_ffn(&cmd, &h, &hc, &s, n, false, None).is_err());
        }
        cmd.submit().unwrap().wait().unwrap();
        assert_eq!(
            unsafe { h.read_f32(0, residual::WIDE) },
            hidden[..residual::WIDE]
        );
        assert_eq!(unsafe { s.output.read_u32(128 * WIDTH) }, prior);
        let small_hc = residual::Workspace::new(&d, 1).unwrap();
        let two = upload(&d, &hidden[..2 * residual::WIDE]);
        let cmd = d.begin().unwrap();
        assert!(
            w.encode_ffn(&cmd, &two, &small_hc, &s, 2, false, None)
                .is_err()
        );
        cmd.submit().unwrap().wait().unwrap();
        assert_eq!(
            unsafe { two.read_f32(0, 2 * residual::WIDE) },
            hidden[..2 * residual::WIDE]
        );
        assert_eq!(unsafe { s.output.read_u32(128 * WIDTH) }, prior);
        drop((small_hc, two));
        // Nonfinite activations must not yield an out-of-range expert address
        // or corrupt healthy neighbors, on both SIMD and grouped paths.
        for n in [4, 9] {
            let mut input = mixed[..n * WIDTH].to_vec();
            input[WIDTH] = f32::NAN;
            let x = upload(&d, &input);
            let cmd = d.begin().unwrap();
            w.encode(&cmd, &x, &s, n).unwrap();
            cmd.submit().unwrap().wait().unwrap();
            let bad = unsafe { s.invalid.read_u32(n) };
            assert_eq!(bad.iter().sum::<u32>(), 1);
            assert_eq!(bad[1], 1);
            let out = unsafe { s.output.read_f32(0, n * WIDTH) };
            for (row, values) in out.chunks(WIDTH).enumerate() {
                if row == 1 {
                    assert!(values.iter().all(|v| v.is_nan()));
                } else {
                    assert!(values.iter().all(|v| v.is_finite()));
                }
            }
        }
        drop((h, hc, s, w));
        assert_eq!(d.allocated_bytes(), 0);
    }
}

#[test]
#[ignore = "internal route diagnostic only; run without Metal validation, no rival claim"]
fn time_identical_expert_routes() {
    let (dir, m) = fixture();
    let map = MappedGguf::open(&PathBuf::from(
        m["model_files"][0]["path"].as_str().unwrap(),
    ))
    .unwrap();
    let d = MetalDevice::new(Some(3 << 30)).unwrap();
    let w = Weights::load(&d, &map, 0).unwrap();
    let s = Workspace::new(&d, 128).unwrap();
    let mixed = floats(dir.join("l0.mixed.f32"));
    let selected = uints(dir.join("l0.ids.u32"));
    for (label, order) in [
        ("spread", (0..128).map(|i| i % 64).collect::<Vec<_>>()),
        ("hot", vec![0; 128]),
    ] {
        for n in [1, 4, 9, 32, 128] {
            let x = upload(&d, &rows(&mixed, &order[..n], WIDTH));
            unsafe {
                s.ids.write_u32(&rows(&selected, &order[..n], 10));
            }
            let routes = [
                ("simd", false, false),
                ("adaptive", true, false),
                ("tensor", true, true),
            ];
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            // Interleave/rotate and warm all routes. Fixed-order runs can
            // charge the first route for device ramp-up and cache coldness.
            for round in 0..15 {
                for j in 0..3 {
                    let index = (round + j) % 3;
                    let (_, grouped, tensor) = routes[index];
                    let start = std::time::Instant::now();
                    let cmd = d.begin().unwrap();
                    w.encode_experts(&cmd, &x, &s, n, grouped, tensor);
                    cmd.submit().unwrap().wait().unwrap();
                    if round >= 3 {
                        times[index].push(start.elapsed().as_secs_f64() * 1000.);
                    }
                }
            }
            for (i, (name, _, _)) in routes.iter().enumerate() {
                let ms = &mut times[i];
                ms.sort_by(f64::total_cmp);
                eprintln!(
                    "MoE diagnostic {label} rows={n} route={name} median_ms={:.4}",
                    (ms[5] + ms[6]) * 0.5
                );
            }
        }
    }
}

#[test]
#[ignore = "elected full GGUF; sequentially uploads every FFN layer, not model execution"]
fn all_48_ffn_weights_load_and_release_at_exact_raw_size() {
    let (_, m) = fixture();
    let map = MappedGguf::open(&PathBuf::from(
        m["model_files"][0]["path"].as_str().unwrap(),
    ))
    .unwrap();
    let d = MetalDevice::new(Some(3 << 30)).unwrap();
    for layer in 0..48 {
        let prefix = format!("blk.{layer}.");
        let expected = map
            .tensor_infos()
            .filter(|t| {
                t.name
                    .strip_prefix(&prefix)
                    .is_some_and(|name| name.starts_with("ffn_") || name.starts_with("hc_ffn_"))
            })
            .map(|t| map.tensor_bytes(&t.name).unwrap().1.len() as u64)
            .sum::<u64>();
        let w = Weights::load(&d, &map, layer).unwrap();
        assert_eq!(d.allocated_bytes(), expected, "layer={layer}");
        drop(w);
        assert_eq!(d.allocated_bytes(), 0);
        eprintln!("Flash Next FFN load layer={layer} exact_bytes={expected}");
    }
}

/// Routed gate/up with 64-row expert tiles (q4a_expert_mm_prefetch64) against
/// the production 32-row q4a_expert_mm_prefetch, bit for bit, with real
/// checkpoint weights and spread or skewed routing. (measure) times gate+up
/// per route, including the BF16 input conversion. (Sorted direct-A reads,
/// q4a_expert_mm_direct with and without weight prefetch, measured slower:
/// 1024 rows 1725-1955 vs 1307-1578 us.)
fn sorted_expert_cases(measure: bool) {
    let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
    let source = super::super::mlx::Source::open(std::path::Path::new(&path)).unwrap();
    let g = source.geometry;
    let d = MetalDevice::new_qwen4_planned(Some(2 << 30), 2 << 30).unwrap();
    if !d.tensor_accelerated() {
        return;
    }
    let root = super::super::mlx::ROOT;
    let gate = source
        .weight(&d, &format!("{root}.layers.3.mlp.switch_mlp.gate_proj"))
        .unwrap();
    let up = source
        .weight(&d, &format!("{root}.layers.3.mlp.switch_mlp.up_proj"))
        .unwrap();
    let down = source
        .weight(&d, &format!("{root}.layers.3.mlp.switch_mlp.down_proj"))
        .unwrap();
    let u32s = |v: &[u32]| {
        d.upload(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
            .unwrap()
    };
    for rows in if measure {
        vec![1024usize, 2048, 4096]
    } else {
        vec![37, 300, 1024]
    } {
        for (skew, stage) in [(false, 0), (true, 0), (false, 1), (true, 1)] {
            // Stage 0: gate+up from token rows; 1: down from routed entries.
            let weights = if stage == 0 {
                vec![&gate, &up]
            } else {
                vec![&down]
            };
            let (k, n) = (weights[0].k, weights[0].n / g.experts);
            let entries = rows * g.active;
            let input_rows = if stage == 0 { rows } else { entries };
            // Skewed: expert rank ~ E * u^2 (the top 1% of experts take ~10%
            // of the routes), distinct per token, fixed seed.
            let mut seed = 0x9e37_79b9u64;
            let mut ids = Vec::with_capacity(entries);
            for t in 0..rows {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < g.active {
                    let e = if skew {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
                        (((g.experts as f64) * u * u) as usize * 97 % g.experts) as u32
                    } else {
                        ((t * 37 + picked.len() * 17) % g.experts) as u32
                    };
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                ids.extend(picked);
            }
            let ids = u32s(&ids);
            let tiles_len = super::Workspace::tiles_for(g, rows);
            let lists = d.alloc(g.experts * entries * 4).unwrap();
            let counts = d.alloc(g.experts * 4).unwrap();
            let tiles = d.alloc((1 + 2 * tiles_len) * 4).unwrap();
            let wide = d.alloc((1 + 2 * tiles_len) * 4).unwrap();
            let cmd = d.begin().unwrap();
            cmd.dispatch(
                "moe_align",
                &[&ids, &lists, &counts],
                &[entries as u32],
                [g.experts, 1, 1],
                256,
            );
            cmd.dispatch(
                "iq_tiles512",
                &[&counts, &tiles],
                &[g.experts as u32],
                [1, 1, 1],
                512,
            );
            cmd.dispatch(
                "q4a_expert_tiles64",
                &[&counts, &wide],
                &[g.experts as u32],
                [1, 1, 1],
                512,
            );
            cmd.finish().unwrap();
            let x = upload(
                &d,
                &(0..input_rows * k)
                    .map(|i| (((i * 29 % 137) as f32) - 68.) / 97.)
                    .collect::<Vec<_>>(),
            );
            let packed = d.alloc(input_rows.next_multiple_of(32) * k * 2).unwrap();
            let ys = weights
                .iter()
                .map(|_| d.alloc(entries * n * 4).unwrap())
                .collect::<Vec<_>>();
            let mut p = vec![k as u32, n as u32, entries as u32, stage, g.experts as u32];
            p.extend(vec![
                u32::MAX;
                rows.div_ceil(32).max(affine::MAX_ROWS.div_ceil(32))
            ]);
            let ablate = std::env::var("QWEN4_EXPERT_ABLATE").is_ok();
            let custom = std::env::var("QWEN4_EXPERT_ROUTES").ok();
            let custom = custom.as_deref().map(|v| {
                v.split(',')
                    .map(|r| &*r.to_string().leak())
                    .collect::<Vec<&str>>()
            });
            let routes: &[&str] = if let Some(custom) = &custom {
                custom
            } else if ablate {
                &[
                    "q4a_expert_mm_prefetch",
                    "q4a_expert_mm_ablate1",
                    "q4a_expert_mm_ablate2",
                ]
            } else {
                &[
                    "q4a_expert_mm_prefetch",
                    "q4a_expert_mm_sg64",
                    "q4a_expert_mm_sg128",
                    "q4a_expert_mm_w64",
                ]
            };
            let mut times = vec![Vec::new(); routes.len()];
            let mut expected: Option<Vec<u32>> = None;
            for round in 0..if measure { 9 } else { 1 } {
                for route in (0..routes.len()).map(|i| (i + round) % routes.len()) {
                    for y in &ys {
                        unsafe { y.write_u32(&vec![f32::NAN.to_bits(); entries * n]) };
                    }
                    let cmd = d.begin().unwrap();
                    cmd.dispatch(
                        "q4a_input",
                        &[&x, &packed],
                        &[k as u32, n as u32, input_rows as u32, 0, 0, 0, 0],
                        [(input_rows.next_multiple_of(32) * k).div_ceil(256), 1, 1],
                        256,
                    );
                    for (w, y) in weights.iter().zip(&ys) {
                        cmd.dispatch(
                            routes[route],
                            &[
                                &w.buffer,
                                &packed,
                                &lists,
                                &counts,
                                if routes[route] == "q4a_expert_mm_prefetch64"
                                    || routes[route].contains("w64")
                                {
                                    &wide
                                } else {
                                    &tiles
                                },
                                y,
                            ],
                            &p,
                            [
                                n.div_ceil(if routes[route].ends_with("sg128") {
                                    128
                                } else {
                                    64
                                }),
                                tiles_len,
                                1,
                            ],
                            if routes[route].contains("w64") {
                                256
                            } else if routes[route].ends_with("sg64") {
                                64
                            } else {
                                128
                            },
                        );
                    }
                    let gpu = cmd.finish().unwrap();
                    let got = ys
                        .iter()
                        .flat_map(|y| unsafe { y.read_u32(entries * n) })
                        .collect::<Vec<_>>();
                    assert!(
                        ablate || got.iter().all(|&v| f32::from_bits(v).is_finite()),
                        "{}",
                        routes[route]
                    );
                    match &expected {
                        _ if ablate => {}
                        None => expected = Some(got),
                        Some(e) => {
                            let bad = got
                                .iter()
                                .zip(e)
                                .enumerate()
                                .filter(|(_, (a, b))| a != b)
                                .map(|(i, (a, b))| (i, f32::from_bits(*a), f32::from_bits(*b)))
                                .collect::<Vec<_>>();
                            assert!(
                                bad.is_empty(),
                                "{} changed bits rows={rows} skew={skew} stage={stage} n={} first={:?}",
                                routes[route],
                                bad.len(),
                                &bad[..bad.len().min(6)]
                            )
                        }
                    }
                    if round > 0 {
                        times[route].push(gpu * 1e6);
                    }
                }
            }
            if measure {
                let line = routes
                    .iter()
                    .zip(&mut times)
                    .map(|(r, t)| {
                        t.sort_by(f64::total_cmp);
                        format!("{r}={:.0}us", t[t.len() / 2])
                    })
                    .collect::<Vec<_>>();
                eprintln!(
                    "QWEN4_SORTED_EXPERTS rows={rows} skew={skew} stage={stage} {}",
                    line.join(" ")
                );
            }
        }
    }
}
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; checkpoint expert weights"]
fn qwen4_sorted_experts_are_exact() {
    sorted_expert_cases(false);
}
#[test]
#[ignore = "PADDOCK_QWEN4_MLX_MODEL; sorted expert gate/up timing"]
fn qwen4_sorted_experts_cost() {
    sorted_expert_cases(true);
}
