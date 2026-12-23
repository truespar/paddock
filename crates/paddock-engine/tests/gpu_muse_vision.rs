//! Muse Glimmer's picture tower on CUDA (`gemma4::muse_vision`), heavy: a
//! release's BF16 mmproj (`MUSE_MMPROJ`, 1.0's or 1.5's) against the
//! reference model's goldens (`MUSE_VISION_REF`, the vision reference
//! script's output - transformers' own processor, tower, adapter and
//! projection in float64 and in bfloat16, fed the pictures' exact RGB bytes).
//!
//! Every picture's projected rows against the float64 oracle: the lane must
//! sit well inside the reference's own bfloat16 error. The pictures are
//! non-square on purpose - 1.0 reads the position table transposed and 1.5
//! row-major, and a square grid cannot tell the two apart.
//!
//! Video frame pairs (1.5) the same way, when the goldens carry them: each
//! pair alone against the oracle, then all of them as ONE batch (the lane
//! encodes a pass's pairs together), which must give every pair the rows it
//! got alone.

mod common;

use paddock_engine::gpu_model::gemma4::muse_vision::VisionModel;
use paddock_models::mapped::MappedGguf;
use paddock_models::safetensors::SafetensorsFile;

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn i64s(b: &[u8]) -> Vec<i64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

/// |a - b| / |b| over the whole plane.
fn rel_rms(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        num += (*x as f64 - *y as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den).sqrt()
}

struct Gold {
    rgb: Vec<u8>,
    w: usize,
    h: usize,
    /// (rows, cols) in patches, before the 2 x 2 merge
    grid: (usize, usize),
    f64_rows: Vec<f32>,
    bf16_rows: Vec<f32>,
}

struct PairGold {
    frames: [Vec<u8>; 2],
    w: usize,
    h: usize,
    grid: (usize, usize),
    f64_rows: Vec<f32>,
    bf16_rows: Vec<f32>,
}

fn pair_goldens(g: &SafetensorsFile) -> Vec<PairGold> {
    let mut out = Vec::new();
    let mut j = 0;
    while let Some((_, a)) = g.bytes(&format!("vrgb.{j}.0")) {
        let b = g.bytes(&format!("vrgb.{j}.1")).expect("frame 1").1;
        let size = i64s(g.bytes(&format!("vsize.{j}")).expect("vsize").1);
        let grid = i64s(g.bytes(&format!("vgrid.{j}")).expect("vgrid").1);
        out.push(PairGold {
            frames: [a.to_vec(), b.to_vec()],
            w: size[0] as usize,
            h: size[1] as usize,
            grid: (grid[0] as usize, grid[1] as usize),
            f64_rows: f32s(g.bytes(&format!("vf64.{j}")).expect("vf64 rows").1),
            bf16_rows: f32s(g.bytes(&format!("vbf16.{j}")).expect("vbf16 rows").1),
        });
        j += 1;
    }
    out
}

fn goldens(g: &SafetensorsFile) -> Vec<Gold> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some((_, rgb)) = g.bytes(&format!("rgb.{i}")) {
        let size = i64s(g.bytes(&format!("size.{i}")).expect("size").1);
        let grid = i64s(g.bytes(&format!("grid.{i}")).expect("grid").1);
        out.push(Gold {
            rgb: rgb.to_vec(),
            w: size[0] as usize,
            h: size[1] as usize,
            grid: (grid[0] as usize, grid[1] as usize),
            f64_rows: f32s(g.bytes(&format!("f64.{i}")).expect("f64 rows").1),
            bf16_rows: f32s(g.bytes(&format!("bf16.{i}")).expect("bf16 rows").1),
        });
        i += 1;
    }
    out
}

#[test]
fn muse_tower_vs_f64() {
    if !common::heavy() {
        return;
    }
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let Some(mmproj) = std::env::var_os("MUSE_MMPROJ") else {
        common::missing("MUSE_MMPROJ (a Muse Glimmer BF16 mmproj)");
        return;
    };
    let Some(path) = std::env::var_os("MUSE_VISION_REF") else {
        common::missing("MUSE_VISION_REF (the vision reference script's goldens)");
        return;
    };
    let g = SafetensorsFile::open(std::path::Path::new(&path)).expect("goldens");
    let golds = goldens(&g);
    let pairs = pair_goldens(&g);
    assert!(
        !golds.is_empty() || !pairs.is_empty(),
        "no pictures or frame pairs in the goldens"
    );
    let map = MappedGguf::open(std::path::Path::new(&mmproj)).expect("mmproj");
    let tower = VisionModel::load(exec.clone(), &map).expect("load");
    let width = tower.llm_embd();
    let mut short = Vec::new();
    for (i, gold) in golds.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let (patches, gw, gh) = tower.preprocess_rgb(&gold.rgb, gold.w, gold.h);
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!((gh, gw), gold.grid, "picture {i}: the patch grid");
        let t1 = std::time::Instant::now();
        let out = tower.encode(&patches, gw, gh).expect("encode");
        exec.synchronize().expect("sync");
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let got = exec
            .to_host_len(&out.embd, out.n_tokens * width)
            .expect("rows");
        assert_eq!(got.len(), gold.f64_rows.len(), "picture {i}: rows");
        let ours = rel_rms(&got, &gold.f64_rows);
        let theirs = rel_rms(&gold.bf16_rows, &gold.f64_rows);
        println!(
            "picture {i}: {} x {} ({} tokens) preprocess {pre_ms:.1} ms, tower {ms:.1} ms - \
             rel rms vs f64: ours {ours:.3e}, reference bf16 {theirs:.3e} ({:.1}x closer)",
            gold.w,
            gold.h,
            out.n_tokens,
            theirs / ours
        );
        assert!(
            got.iter().all(|v| v.is_finite()),
            "picture {i}: non-finite rows"
        );
        if ours * 4.0 >= theirs {
            short.push(format!(
                "picture {i}: {ours:.3e} off f64 is not well inside the reference's bf16 \
                 {theirs:.3e}"
            ));
        }
    }
    // frame pairs: each alone, then the same-size ones as one batch
    let mut alone: Vec<Vec<f32>> = Vec::new();
    for (j, gold) in pairs.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let (patches, gw, gh) =
            tower.preprocess_video_pair(&gold.frames[0], &gold.frames[1], gold.w, gold.h);
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!((gh, gw), gold.grid, "pair {j}: the patch grid");
        let t1 = std::time::Instant::now();
        let out = tower
            .encode_video_pairs(&patches, gw, gh, 1)
            .expect("encode pair")
            .pop()
            .expect("one pair out");
        exec.synchronize().expect("sync");
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let got = exec
            .to_host_len(&out.embd, out.n_tokens * width)
            .expect("rows");
        assert_eq!(out.n_tokens, tower.video_tokens_for(gold.w, gold.h));
        assert_eq!(got.len(), gold.f64_rows.len(), "pair {j}: rows");
        let ours = rel_rms(&got, &gold.f64_rows);
        let theirs = rel_rms(&gold.bf16_rows, &gold.f64_rows);
        println!(
            "pair {j}: {} x {} ({} tokens) preprocess {pre_ms:.1} ms, tower {ms:.1} ms - \
             rel rms vs f64: ours {ours:.3e}, reference bf16 {theirs:.3e} ({:.1}x closer)",
            gold.w,
            gold.h,
            out.n_tokens,
            theirs / ours
        );
        assert!(
            got.iter().all(|v| v.is_finite()),
            "pair {j}: non-finite rows"
        );
        if ours * 4.0 >= theirs {
            short.push(format!(
                "pair {j}: {ours:.3e} off f64 is not well inside the reference's bf16 {theirs:.3e}"
            ));
        }
        alone.push(got);
    }
    // the batch: every pair of the first pair's size, encoded together
    let same: Vec<usize> = (0..pairs.len())
        .filter(|&j| (pairs[j].w, pairs[j].h) == (pairs[0].w, pairs[0].h))
        .collect();
    if same.len() > 1 {
        let mut patches = Vec::new();
        let (mut gw, mut gh) = (0, 0);
        for &j in &same {
            let p = &pairs[j];
            let (x, w, h) = tower.preprocess_video_pair(&p.frames[0], &p.frames[1], p.w, p.h);
            patches.extend(x);
            (gw, gh) = (w, h);
        }
        let t1 = std::time::Instant::now();
        let outs = tower
            .encode_video_pairs(&patches, gw, gh, same.len())
            .expect("encode batch");
        exec.synchronize().expect("sync");
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        for (o, &j) in outs.iter().zip(&same) {
            let got = exec.to_host_len(&o.embd, o.n_tokens * width).expect("rows");
            let worst = got
                .iter()
                .zip(&alone[j])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!(
                "batch of {}: pair {j} max |batched - alone| = {worst:.3e} ({ms:.1} ms)",
                same.len()
            );
            if worst != 0.0 {
                short.push(format!(
                    "pair {j}: batched rows differ from its rows alone by up to {worst:.3e}"
                ));
            }
        }
    }
    assert!(short.is_empty(), "{}", short.join("; "));
}
