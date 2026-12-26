//! Mistral 5 Nano (NemoChonk 95B-A7B Preview) on CUDA.
//!
//! - `mistral5_matches_the_reference`: the release on the lane against the
//!   goldens of a plain-torch reference of the same served classes: the
//!   three residual streams after every
//!   block, and every position's logits. Heavy (the whole model, ~57 GB):
//!   `MISTRAL5_GOLDEN=<goldens.safetensors>` and the release at
//!   `MISTRAL5_DIR` (default `~/paddock/models/NemoChonk-Nano-95B-A7B-Preview`).
//!
//! `MISTRAL5_GGUF=<UD-Q4_K_XL first shard>` runs every gate on the GGUF
//! export's lane instead (its `mtp-*.gguf` and `mmproj-BF16.gguf` from the
//! export's root, beside the quant folder); the release directory still
//! answers the gates that read it (the tokenizer's fixtures, the configs).

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use paddock_engine::gpu_model::mistral5::GpuMistral5;
use paddock_engine::service::MmChunk;
use paddock_models::safetensors::{SafetensorsFile, StDtype};

fn release() -> Option<PathBuf> {
    std::env::var_os("MISTRAL5_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| PathBuf::from(h).join("paddock/models/NemoChonk-Nano-95B-A7B-Preview"))
        })
        .filter(|d| d.join("params.json").exists())
}

/// The lane under test: the release, or the GGUF export under
/// `MISTRAL5_GGUF` with its MTP file and mmproj.
fn load(
    exec: paddock_engine::gpu::GpuExecutor,
    dir: &std::path::Path,
    max_ctx: usize,
    chunk: usize,
) -> GpuMistral5 {
    let exec = Arc::new(exec);
    let Some(g) = std::env::var_os("MISTRAL5_GGUF").map(PathBuf::from) else {
        return GpuMistral5::load(exec, dir, max_ctx, chunk).expect("release");
    };
    let root = g
        .parent()
        .and_then(|p| p.parent())
        .expect("the export's root")
        .to_path_buf();
    let mtp = std::fs::read_dir(&root)
        .expect("export root")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("mtp-") && n.ends_with(".gguf"))
        });
    let mmproj = Some(root.join("mmproj-BF16.gguf")).filter(|p| p.exists());
    eprintln!(
        "GGUF lane: {} (MTP {:?}, mmproj {:?})",
        g.display(),
        mtp.as_deref(),
        mmproj.as_deref()
    );
    GpuMistral5::load_gguf(exec, &g, mtp.as_deref(), mmproj.as_deref(), max_ctx, chunk)
        .expect("GGUF export")
}

fn tensor_f32(f: &SafetensorsFile, name: &str) -> Vec<f32> {
    let (t, b) = f
        .bytes(name)
        .unwrap_or_else(|| panic!("golden {name} missing"));
    match t.dtype {
        StDtype::F32 => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        StDtype::Bf16 => b
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect(),
        d => panic!("golden {name}: dtype {d:?}"),
    }
}

#[test]
fn mistral5_matches_the_reference() {
    let Some(gold) = std::env::var_os("MISTRAL5_GOLDEN").map(PathBuf::from) else {
        eprintln!("SKIP: MISTRAL5_GOLDEN not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let g = SafetensorsFile::open(&gold).expect("goldens");
    // the token ids ride as I32 (no named variant: read the bytes as such)
    let ids: Vec<u32> = g
        .bytes("ids")
        .expect("golden ids")
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c) as u32)
        .collect();
    let t = ids.len();
    let w = 3072;
    let mut m = load(exec, &dir, 8192, 512);
    m.trace = Some(Vec::new());
    let logits = m.prefill_logits_all(&ids).expect("prefill");
    let trace = m.trace.take().expect("trace");
    // the streams after every block: ours [t][3][w], the reference's [3][t][w]
    let mut worst = 0.0f64;
    for (b, got) in trace.iter().enumerate() {
        let want = tensor_f32(&g, &format!("streams.{b}"));
        let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f32);
        for s in 0..3 {
            for r in 0..t {
                for c in 0..w {
                    let a = got[(r * 3 + s) * w + c].to_f32();
                    let bb = want[(s * t + r) * w + c];
                    num += ((a - bb) as f64).powi(2);
                    den += (bb as f64).powi(2);
                    max = max.max((a - bb).abs());
                }
            }
        }
        let rel = (num / den.max(1e-30)).sqrt();
        worst = worst.max(rel);
        eprintln!("block {b:2}: rel rms {rel:.3e}, max |d| {max:.3e}");
    }
    // logits at every position
    let gl = tensor_f32(&g, "logits");
    let v = 262144;
    let mut agree = 0;
    let mut max_d = 0.0f32;
    for r in 0..t {
        let ours = &logits[r];
        let want = &gl[r * v..(r + 1) * v];
        let am = |x: &[f32]| {
            x.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let (a, b) = (am(ours), am(want));
        agree += usize::from(a == b);
        let d = ours
            .iter()
            .zip(want)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        max_d = max_d.max(d);
        eprintln!("pos {r:2}: ours {a} ref {b}  max |dlogit| {d:.3}");
    }
    eprintln!(
        "top-1 agreement {agree}/{t}, max |dlogit| {max_d:.3}, worst block rel rms {worst:.3e}"
    );
    let last = &logits[t - 1];
    let top = last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    assert_eq!(top, 34, "after [/INST] the model opens [THINK]");
    assert!(agree * 10 >= t * 9, "top-1 agreement {agree}/{t}");
}

/// Teacher-forced against a server's greedy streams (`MISTRAL5_TF=<corpus.json>`:
/// rows of `{prompt, out}` token ids, e.g. vLLM on the same release): the
/// lane's argmax at every output position against the stream's token. The
/// served classes are MXFP4 / MXFP8 on both sides with different kernels, so
/// the gate is statistical - agreement within the model's own noise band.
#[test]
fn mistral5_teacher_forced_vs_server() {
    let Some(corpus) = std::env::var_os("MISTRAL5_TF").map(PathBuf::from) else {
        eprintln!("SKIP: MISTRAL5_TF not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let rows: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&corpus).expect("corpus")).expect("json");
    let mut m = load(exec, &dir, 8192, 512);
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("id") as u32)
            .collect()
    };
    let (mut agree, mut total) = (0usize, 0usize);
    for (i, row) in rows.as_array().expect("rows").iter().enumerate() {
        let prompt = ids(&row["prompt"]);
        let out = ids(&row["out"]);
        let mut toks = prompt.clone();
        toks.extend(&out[..out.len().saturating_sub(1)]);
        let logits = m.prefill_logits_all(&toks).expect("prefill");
        let mut a = 0;
        for (j, &want) in out.iter().enumerate() {
            let l = &logits[prompt.len() - 1 + j];
            let top = l
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .map(|(k, _)| k as u32)
                .unwrap_or(0);
            a += usize::from(top == want);
        }
        eprintln!("prompt {i}: {a}/{} top-1", out.len());
        agree += a;
        total += out.len();
    }
    let pct = 100.0 * agree as f64 / total as f64;
    eprintln!("teacher-forced top-1 agreement {agree}/{total} = {pct:.2}%");
    assert!(pct >= 90.0, "agreement {pct:.2}% under the 90% floor");
}

/// Rough speed (`MISTRAL5_BENCH=1`): a prompt, then 64 greedy decode steps on
/// slot 0 - or 64 batched ticks over several slots.
#[test]
fn mistral5_speed() {
    if std::env::var_os("MISTRAL5_BENCH").is_none() {
        eprintln!("SKIP: MISTRAL5_BENCH not set");
        return;
    }
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    // MISTRAL5_BENCH_LEN: the prompt (default 2048); MISTRAL5_BENCH_BATCH: rows
    // a decode tick (default 1 = the single stream; B > 1 seats B slots with
    // 256-token prompts and times batched ticks); MISTRAL5_BENCH_CHUNK: rows a
    // prefill pass (default 2048)
    let var = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let len = var("MISTRAL5_BENCH_LEN", 2048);
    let batch = var("MISTRAL5_BENCH_BATCH", 1);
    let chunk = var("MISTRAL5_BENCH_CHUNK", 2048);
    let max_ctx = (len + 256).next_multiple_of(1024);
    let mut m = load(exec, &dir, max_ctx, chunk);
    let ids = |n: usize, salt: u32| -> Vec<u32> {
        (0..n as u32)
            .map(|i| 1000 + (i * 7919 + salt * 104_729) % 50000)
            .collect()
    };
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    };
    use paddock_engine::generator::Generator;
    if batch > 1 {
        let seated = m.enable_batch(batch).expect("batch");
        assert_eq!(seated, batch, "the plan seated fewer slots");
        for round in 0..2 {
            let prompts: Vec<Vec<u32>> = (0..batch).map(|b| ids(256, b as u32 + 1)).collect();
            let items: Vec<(usize, Vec<u32>)> = prompts.into_iter().enumerate().collect();
            let t0 = std::time::Instant::now();
            let first = m.forward_prefill_batch(&items).expect("prefill");
            let pf = t0.elapsed().as_secs_f64();
            let mut toks: Vec<u32> = first.iter().map(|l| argmax(l)).collect();
            let mut pos = vec![256u32; batch];
            let t1 = std::time::Instant::now();
            for _ in 0..64 {
                let l = m.forward_batch(&toks, &pos).expect("decode");
                let v = l.len() / batch;
                for b in 0..batch {
                    toks[b] = argmax(&l[b * v..(b + 1) * v]);
                    pos[b] += 1;
                }
            }
            let dc = t1.elapsed().as_secs_f64();
            eprintln!(
                "round {round}: prefill {batch} x 256 in {pf:.3}s, decode 64 ticks x {batch} in {dc:.3}s ({:.1} tok/s, {:.1} ms a tick)",
                (64 * batch) as f64 / dc,
                dc * 1000.0 / 64.0
            );
        }
        return;
    }
    let prompt = ids(len, 0);
    for round in 0..2 {
        let t0 = std::time::Instant::now();
        let mut l = m.forward_prefill(0, &prompt).expect("prefill");
        let pf = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        for _ in 0..64 {
            l = m.forward(argmax(&l)).expect("decode");
        }
        let dc = t1.elapsed().as_secs_f64();
        eprintln!(
            "round {round}: prefill {len} in {pf:.3}s ({:.0} tok/s), decode 64 in {dc:.3}s ({:.1} tok/s)",
            len as f64 / pf,
            64.0 / dc
        );
    }
}

/// The MTP head's first round against the reference (`MISTRAL5_GOLDEN` with
/// `mtp_draft`): prefill the golden prompt on a batch slot, warm, draft 3.
/// The head keeps its K / V in the trunk's fp8 rows where the reference
/// keeps bf16, so a draft may part at a near-tie; the first must match.
#[test]
fn mistral5_mtp_drafts() {
    let Some(golden) = std::env::var_os("MISTRAL5_GOLDEN") else {
        eprintln!("SKIP: MISTRAL5_GOLDEN not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let g = SafetensorsFile::open(std::path::Path::new(&golden)).expect("goldens");
    let i32s = |name: &str| -> Vec<u32> {
        g.bytes(name)
            .unwrap_or_else(|| panic!("golden {name} missing"))
            .1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as u32)
            .collect()
    };
    let ids = i32s("ids");
    let want = i32s("mtp_draft");
    use paddock_engine::generator::Generator;
    let mut m = load(exec, &dir, 4096, 2048);
    assert!(m.enable_batch(2).expect("batch") >= 1);
    assert!(m.spec_capable(), "the MTP head did not arm");
    let l = m
        .forward_prefill_batch(&[(0, ids.clone())])
        .expect("prefill")
        .remove(0);
    let pending = argmax(&l);
    let pos = ids.len() as u32;
    assert!(m.spec_ensure_warm(0, &ids, pos - 1).expect("warm"));
    let got = m
        .spec_draft_batch(&[(0, pending)], 3)
        .expect("draft")
        .expect("drafts")
        .remove(0);
    eprintln!("pending {pending}, drafts {got:?}, reference {want:?}");
    assert_eq!(
        got.first(),
        want.first(),
        "the first draft parts from the reference"
    );
}

fn argmax(l: &[f32]) -> u32 {
    l.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Spec decoding end to end (`MISTRAL5_SPEC=<ids file>`, comma-separated
/// chat ids): 256 greedy tokens by plain decode ticks, then by MTP rounds
/// (warm, draft 3, verify, accept the matching prefix - the service's greedy
/// round). The two streams agree until a near-tie (the verify's 4-row GEMMs
/// sum in another order than the tick's GEMVs); reports the acceptance and
/// both rates.
#[test]
fn mistral5_spec_greedy() {
    let Some(path) = std::env::var_os("MISTRAL5_SPEC") else {
        eprintln!("SKIP: MISTRAL5_SPEC not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let ids: Vec<u32> = std::fs::read_to_string(&path)
        .expect("ids file")
        .trim()
        .split(',')
        .map(|t| t.trim().parse().expect("id"))
        .collect();
    let n_out = std::env::var("MISTRAL5_SPEC_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256usize);
    use paddock_engine::generator::Generator;
    let mut m = load(exec, &dir, 8192, 2048);
    assert!(m.enable_batch(2).expect("batch") >= 1);
    assert!(m.spec_capable(), "the MTP head did not arm");
    // plain greedy ticks
    let l = m
        .forward_prefill_batch(&[(0, ids.clone())])
        .expect("prefill")
        .remove(0);
    let mut plain = vec![argmax(&l)];
    let mut pos = ids.len() as u32;
    let t0 = std::time::Instant::now();
    while plain.len() < n_out {
        let l = m
            .forward_batch(&[*plain.last().unwrap(), 0], &[pos, 0])
            .expect("tick");
        plain.push(argmax(&l[..l.len() / 2]));
        pos += 1;
    }
    let plain_s = t0.elapsed().as_secs_f64();
    if let Some(out) = std::env::var_os("MISTRAL5_SPEC_DUMP") {
        let mut all = ids.clone();
        all.extend_from_slice(&plain);
        let txt: Vec<String> = all.iter().map(|t| t.to_string()).collect();
        std::fs::write(out, txt.join(",")).expect("dump");
    }
    // MTP rounds
    let l = m
        .forward_prefill_batch(&[(0, ids.clone())])
        .expect("prefill")
        .remove(0);
    let mut pending = argmax(&l);
    let mut spec: Vec<u32> = Vec::new();
    let mut pos = ids.len() as u32;
    let (mut rounds, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
    // rounds whose draft j was offered / accepted
    let (mut offered_at, mut acc_at) = ([0usize; 3], [0usize; 3]);
    // draft confidence calibration: per bin of p(top1), drafts offered / kept
    let mut cal = [(0usize, 0usize); 10];
    // every 10th round: the same draft from a fresh prefill of the committed
    // sequence on slot 1 (the incremental catch-up must agree with it)
    let (mut checks, mut checks_same) = (0usize, 0usize);
    let t1 = std::time::Instant::now();
    while spec.len() + 1 < n_out {
        let mut committed = ids.clone();
        committed.extend_from_slice(&spec);
        let warm = m.spec_ensure_warm(0, &committed, pos - 1).expect("warm");
        let drafts = if warm {
            m.spec_draft_batch(&[(0, pending)], 3)
                .expect("draft")
                .map(|mut d| d.remove(0))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if rounds % 10 == 9
            && !drafts.is_empty()
            && std::env::var_os("MISTRAL5_SPEC_CHECK").is_some()
        {
            let fresh = m
                .forward_prefill_batch(&[(1, committed.clone())])
                .expect("fresh prefill");
            let _ = fresh;
            let p1 = committed.len() as u32;
            if m.spec_ensure_warm(1, &committed, p1 - 1).expect("warm 1") {
                let d1 = m
                    .spec_draft_batch(&[(1, pending)], 3)
                    .expect("draft 1")
                    .map(|mut d| d.remove(0))
                    .unwrap_or_default();
                checks += 1;
                checks_same += usize::from(d1.first() == drafts.first());
                if d1.first() != drafts.first() {
                    eprintln!("check at {pos}: incremental {drafts:?} fresh {d1:?}");
                }
            }
        }
        let mut chunk = vec![pending];
        chunk.extend_from_slice(&drafts);
        let picks = m
            .forward_spec_batch(&[(0, pos as usize, chunk.clone())])
            .expect("verify")
            .expect("picks");
        let mut a = 0;
        while a + 1 < chunk.len() && chunk[a + 1] == picks[a] {
            a += 1;
        }
        if let Some(c) = m.spec_draft_conf().and_then(|c| c.into_iter().next()) {
            // draft j counts only while every earlier draft was kept
            for (j, lp) in c.iter().enumerate().take(chunk.len() - 1) {
                if j > a {
                    break;
                }
                let b = ((lp.exp() * 10.0) as usize).min(9);
                cal[b].0 += 1;
                cal[b].1 += usize::from(j < a);
            }
        }
        rounds += 1;
        drafted += chunk.len() - 1;
        accepted += a;
        for j in 0..(chunk.len() - 1).min(3) {
            offered_at[j] += 1;
            if j < a {
                acc_at[j] += 1;
            }
        }
        if rounds <= 6 {
            eprintln!("round {rounds}: chunk {chunk:?} picks {picks:?} accepted {a}");
        }
        spec.extend_from_slice(&chunk[..=a]);
        pos += (a + 1) as u32;
        pending = picks[a];
    }
    spec.push(pending);
    let spec_s = t1.elapsed().as_secs_f64();
    let agree = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
    eprintln!(
        "plain {} tok in {plain_s:.2}s ({:.1} tok/s); spec {} tok in {spec_s:.2}s ({:.1} tok/s), {rounds} rounds, accepted {accepted}/{drafted} drafts ({:.1}%, {:.2} tok/round); streams agree for {agree} tokens",
        plain.len(),
        plain.len() as f64 / plain_s,
        spec.len(),
        spec.len() as f64 / spec_s,
        100.0 * accepted as f64 / drafted.max(1) as f64,
        spec.len() as f64 / rounds as f64
    );
    eprintln!(
        "calibration (p bin: kept/offered): {}",
        cal.iter()
            .enumerate()
            .filter(|(_, c)| c.0 > 0)
            .map(|(b, c)| format!("{:.1}: {}/{}", b as f32 / 10.0, c.1, c.0))
            .collect::<Vec<_>>()
            .join(", ")
    );
    eprintln!(
        "per-depth acceptance: {:?}; incremental vs fresh first drafts: {checks_same}/{checks}",
        (0..3)
            .map(|j| format!("{}/{}", acc_at[j], offered_at[j]))
            .collect::<Vec<_>>()
    );
    assert!(
        agree >= 32,
        "spec and plain greedy part after {agree} tokens"
    );
}

/// The MTP head teacher-forced against the reference (`MISTRAL5_MTP_TF` = a
/// reference file with `mtp_top1`): every row's depth-1 pick from the true
/// trunk hiddens, vs the reference's and vs the sequence's own next tokens.
#[test]
fn mistral5_mtp_teacher_forced() {
    let Some(path) = std::env::var_os("MISTRAL5_MTP_TF") else {
        eprintln!("SKIP: MISTRAL5_MTP_TF not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let g = SafetensorsFile::open(std::path::Path::new(&path)).expect("reference");
    let i32s = |name: &str| -> Vec<u32> {
        g.bytes(name)
            .unwrap_or_else(|| panic!("reference {name} missing"))
            .1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as u32)
            .collect()
    };
    let ids = i32s("ids");
    let want = i32s("mtp_top1");
    use paddock_engine::generator::Generator;
    let mut m = load(exec, &dir, 4096, 2048);
    assert!(m.enable_batch(2).expect("batch") >= 1);
    let got = m.mtp_teacher_forced(0, &ids).expect("teacher-forced MTP");
    let n = got.len().min(want.len());
    let same = (0..n).filter(|&i| got[i] == want[i]).count();
    // row i predicts token i + 2
    let ours_hit = (0..n.saturating_sub(1))
        .filter(|&i| got[i] == ids[i + 2])
        .count();
    let ref_hit = (0..n.saturating_sub(1))
        .filter(|&i| want[i] == ids[i + 2])
        .count();
    eprintln!(
        "MTP top-1: ours == reference on {same}/{n}; vs the next-next token: ours {ours_hit}, reference {ref_hit} of {}",
        n.saturating_sub(1)
    );
    // the head alone over the reference's own trunk hiddens
    let hid = tensor_f32(&g, "hidden");
    let got2 = m
        .mtp_teacher_forced_hidden(1, &ids, &hid)
        .expect("teacher-forced MTP over the reference hiddens");
    let same2 = (0..n).filter(|&i| got2[i] == want[i]).count();
    let hit2 = (0..n.saturating_sub(1))
        .filter(|&i| got2[i] == ids[i + 2])
        .count();
    eprintln!(
        "MTP top-1 over the reference hiddens: == reference on {same2}/{n}, next-next hits {hit2}"
    );
    if g.bytes("mtp_stage.out").is_some() {
        for (name, width, ours) in m.mtp_planes(n).expect("planes") {
            let theirs = tensor_f32(&g, &format!("mtp_stage.{name}"));
            let rows = n.min(theirs.len() / width);
            let (mut num, mut den, mut worst) = (0f64, 0f64, (0usize, 0f64));
            for r in 0..rows {
                let (mut rn, mut rd) = (0f64, 0f64);
                for c in 0..width {
                    let d = (ours[r * width + c] - theirs[r * width + c]) as f64;
                    rn += d * d;
                    rd += (theirs[r * width + c] as f64).powi(2);
                }
                num += rn;
                den += rd;
                let rel = (rn / rd.max(1e-30)).sqrt();
                if rel > worst.1 {
                    worst = (r, rel);
                }
            }
            eprintln!(
                "  stage {name}: rel rms {:.3e}, worst row {} at {:.3e}",
                (num / den.max(1e-30)).sqrt(),
                worst.0,
                worst.1
            );
        }
    }
    assert!(
        same * 100 >= n * 90,
        "the head parts from the reference on {} rows",
        n - same
    );
}

/// Spec rounds over several slots at once (`MISTRAL5_SPEC_SLOTS=<ids files,
/// comma-separated>` - one slot a file): every slot prefilled, then greedy
/// rounds like the service's (warm all, draft all, one verify over every
/// slot's chunk, accept per slot) until each holds `MISTRAL5_SPEC_N` tokens.
/// Reports the aggregate rate and the round time.
#[test]
fn mistral5_spec_batch() {
    let Some(list) = std::env::var_os("MISTRAL5_SPEC_SLOTS") else {
        eprintln!("SKIP: MISTRAL5_SPEC_SLOTS not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let prompts: Vec<Vec<u32>> = list
        .to_str()
        .expect("utf8")
        .split(',')
        .map(|f| {
            std::fs::read_to_string(f)
                .expect("ids file")
                .trim()
                .split(',')
                .map(|t| t.trim().parse().expect("id"))
                .collect()
        })
        .collect();
    let n_out = std::env::var("MISTRAL5_SPEC_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128usize);
    let b = prompts.len();
    let depth = std::env::var("MISTRAL5_SPEC_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3usize);
    use paddock_engine::generator::Generator;
    let mut m = load(exec, &dir, 8192, 2048);
    assert!(m.enable_batch(b).expect("batch") >= b);
    let items: Vec<(usize, Vec<u32>)> = prompts.iter().cloned().enumerate().collect();
    let first = m.forward_prefill_batch(&items).expect("prefill");
    let mut pending: Vec<u32> = first.iter().map(|l| argmax(l)).collect();
    let mut hist: Vec<Vec<u32>> = prompts.clone();
    let mut outs = vec![0usize; b];
    let (mut rounds, mut toks) = (0usize, 0usize);
    let t0 = std::time::Instant::now();
    while outs.iter().any(|&o| o < n_out) {
        let live: Vec<usize> = (0..b).filter(|&k| outs[k] < n_out).collect();
        let mut pend = Vec::new();
        for &k in &live {
            let pos = hist[k].len() as u32;
            if m.spec_ensure_warm(k, &hist[k], pos - 1).expect("warm") {
                pend.push((k, pending[k]));
            }
        }
        let drafts = if depth == 0 {
            Vec::new()
        } else {
            m.spec_draft_batch(&pend, depth)
                .expect("draft")
                .unwrap_or_default()
        };
        let mut reqs = Vec::new();
        for &k in &live {
            let mut chunk = vec![pending[k]];
            if let Some(i) = pend.iter().position(|p| p.0 == k) {
                chunk.extend(drafts.get(i).cloned().unwrap_or_default());
            }
            reqs.push((k, hist[k].len(), chunk));
        }
        let picks = m.forward_spec_batch(&reqs).expect("verify").expect("picks");
        let mut base = 0;
        for (k, _, chunk) in &reqs {
            let mut a = 0;
            while a + 1 < chunk.len() && chunk[a + 1] == picks[base + a] {
                a += 1;
            }
            hist[*k].extend_from_slice(&chunk[..=a]);
            pending[*k] = picks[base + a];
            outs[*k] += a + 1;
            toks += a + 1;
            base += chunk.len();
        }
        rounds += 1;
    }
    let s = t0.elapsed().as_secs_f64();
    eprintln!(
        "{b} slots, depth {depth}: {toks} tokens in {s:.2}s ({:.1} tok/s agg), {rounds} rounds ({:.1} ms a round, {:.2} tokens a slot a round)",
        toks as f64 / s,
        s * 1000.0 / rounds as f64,
        toks as f64 / (rounds * b) as f64
    );
}

/// The picture path against the reference (`MISTRAL5_VISION` = a reference
/// file made with `--image`): the processor's patch rows == mistral_common's
/// pixels, the projected rows close to the reference's, and the multimodal
/// prompt's teacher-forced top-1 over every row.
#[test]
fn mistral5_vision() {
    let Some(path) = std::env::var_os("MISTRAL5_VISION") else {
        eprintln!("SKIP: MISTRAL5_VISION not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let g = SafetensorsFile::open(std::path::Path::new(&path)).expect("reference");
    let (t, rgb) = g.bytes("image.0.rgb").expect("image.0.rgb");
    let (h, w) = (t.shape[0], t.shape[1]);
    let rgb = rgb.to_vec();
    let ids: Vec<u32> = g
        .bytes("ids")
        .expect("ids")
        .1
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c) as u32)
        .collect();
    let top: Vec<u32> = {
        let (tt, b) = g.bytes("top_i").expect("top_i");
        let k = tt.shape[1];
        b.as_chunks::<4>()
            .0
            .iter()
            .step_by(k)
            .map(|c| i32::from_le_bytes(*c) as u32)
            .collect()
    };
    let mut m = load(exec, &dir, 4096, 2048);
    // 1. the processor
    let pix = tensor_f32(&g, "image.0.pixels");
    let (ph, pw) = {
        let (tt, _) = g.bytes("image.0.pixels").unwrap();
        (tt.shape[1], tt.shape[2])
    };
    let rows16 = m.picture_patch_rows(&rgb, w, h).expect("patch rows");
    let gw = pw / 14;
    let mut maxd = 0f32;
    for (p, row) in rows16.chunks(592).enumerate() {
        for (k, v) in row.iter().enumerate().take(588) {
            let (c, ky, kx) = (k / 196, (k % 196) / 14, k % 14);
            let (y, x) = ((p / gw) * 14 + ky, (p % gw) * 14 + kx);
            let want = half::f16::from_f32(pix[(c * ph + y) * pw + x]).to_f32();
            maxd = maxd.max((v.to_f32() - want).abs());
        }
    }
    eprintln!(
        "processor: {} patch rows, max |d| vs mistral_common {maxd:.2e}",
        rows16.len() / 592
    );
    assert!(maxd < 1e-3, "the processor parts from mistral_common");
    // 2. the projected rows
    let (ours, tx) = m.picture_rows(&rgb, w, h).expect("rows");
    let rel_of = |a: &[f32], b: &[f32]| {
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
        }
        (num / den).sqrt()
    };
    let ttower = tensor_f32(&g, "image.0.tower");
    eprintln!(
        "tower output: rel rms vs reference {:.3e}",
        rel_of(&tx, &ttower)
    );
    // per 2048-row: the worst rows and how the error spreads over the grid
    let worst = (0..tx.len() / 2048)
        .map(|r| {
            (
                r,
                rel_of(
                    &tx[r * 2048..(r + 1) * 2048],
                    &ttower[r * 2048..(r + 1) * 2048],
                ),
            )
        })
        .fold((0, 0f64), |a, b| if b.1 > a.1 { b } else { a });
    eprintln!("  worst tower row {} at {:.3e}", worst.0, worst.1);
    let mut rels: Vec<f64> = (0..tx.len() / 2048)
        .map(|r| {
            rel_of(
                &tx[r * 2048..(r + 1) * 2048],
                &ttower[r * 2048..(r + 1) * 2048],
            )
        })
        .collect();
    let norm = |v: &[f32], r: usize| -> f64 {
        v[r * 2048..(r + 1) * 2048]
            .iter()
            .map(|x| (*x as f64).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let big = |v: &[f32]| {
        let mut idx: Vec<usize> = (0..v.len() / 2048).collect();
        idx.sort_by(|&a, &b| norm(v, b).total_cmp(&norm(v, a)));
        idx.truncate(4);
        idx.iter()
            .map(|&r| (r, norm(v, r) as f32))
            .collect::<Vec<_>>()
    };
    eprintln!(
        "  biggest rows ours {:?} reference {:?}",
        big(&tx),
        big(&ttower)
    );
    rels.sort_by(f64::total_cmp);
    let q = |p: f64| rels[((rels.len() - 1) as f64 * p) as usize];
    eprintln!(
        "  row rel rms: median {:.3e} p90 {:.3e} p99 {:.3e}, rows > 0.1: {}",
        q(0.5),
        q(0.9),
        q(0.99),
        rels.iter().filter(|&&r| r > 0.1).count()
    );
    // the bf16 class is noisy on this tower (its last block's activations
    // reach 2e5): judge both classes against the f32 oracle when present
    let mut oracle = None;
    if g.bytes("image.0.tower32").is_some() {
        let t32 = tensor_f32(&g, "image.0.tower32");
        let r32 = tensor_f32(&g, "image.0.rows32");
        let rb = tensor_f32(&g, "image.0.rows");
        let (ot, bt) = (rel_of(&tx, &t32), rel_of(&ttower, &t32));
        let (or, br) = (rel_of(&ours, &r32), rel_of(&rb, &r32));
        eprintln!(
            "vs the f32 oracle: tower ours {ot:.3e} / bf16 reference {bt:.3e}; projected rows ours {or:.3e} / bf16 reference {br:.3e}"
        );
        oracle = Some((or, br));
    }
    let theirs = tensor_f32(&g, "image.0.rows");
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in ours.iter().zip(&theirs) {
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    let rel = (num / den).sqrt();
    eprintln!(
        "projected rows: {} x 3072, rel rms vs reference {rel:.3e}",
        ours.len() / 3072
    );
    assert_eq!(ours.len(), theirs.len());
    // 3. the prompt
    let img_at = ids.iter().position(|&t| t == 10).expect("[IMG]");
    let img_end = ids.iter().position(|&t| t == 13).expect("[IMG_END]");
    let chunks = vec![
        MmChunk::Text(ids[..img_at].to_vec()),
        MmChunk::Image { rgb, w, h },
        MmChunk::Text(ids[img_end + 1..].to_vec()),
    ];
    let (laid, picks) = m.mm_top1_all(&chunks).expect("prompt");
    assert_eq!(laid, ids, "the picture run parts from mistral_common's");
    let agree = picks.iter().zip(&top).filter(|(a, b)| a == b).count();
    let tail = picks[img_end..]
        .iter()
        .zip(&top[img_end..])
        .filter(|(a, b)| a == b)
        .count();
    eprintln!(
        "prompt top-1 == reference on {agree}/{} rows ({tail}/{} after the picture); last {} vs {}",
        ids.len(),
        ids.len() - img_end,
        picks.last().unwrap(),
        top.last().unwrap()
    );
    match oracle {
        Some((or, br)) => {
            assert!(
                or < 0.1 && or < br,
                "projected rows {or:.3e} off the f32 oracle (bf16 class {br:.3e})"
            )
        }
        None => assert!(rel < 0.25, "projected rows rel rms {rel:.3e}"),
    }
    assert_eq!(
        picks.last(),
        top.last(),
        "the prompt's next token parts from the reference"
    );
}

/// The prefix cache (`MISTRAL5_PREFIX=<ids file>`, a long chat prompt): the
/// prompt prefilled cold on slot 0 checkpoints at its cut C; a clean prefill
/// of exactly C rows on slot 1 must end in the checkpoint's state, bit for
/// bit; the prompt on slot 1 then resumes at C and prefills the tail. Its
/// logits are compared with the cold run's and with a no-cache baseline (the
/// clean C rows, then the tail fed a row a tick on slot 1), and both slots
/// decode on greedily.
#[test]
fn mistral5_prefix() {
    let Some(path) = std::env::var_os("MISTRAL5_PREFIX") else {
        eprintln!("SKIP: MISTRAL5_PREFIX not set");
        return;
    };
    let Some(dir) = release() else {
        eprintln!("SKIP: no NemoChonk-Nano release on disk");
        return;
    };
    let Some(exec) = common::gpu() else { return };
    let ext: Vec<u32> = std::fs::read_to_string(&path)
        .expect("ids file")
        .trim()
        .split(',')
        .map(|t| t.trim().parse().expect("id"))
        .collect();
    let n = ext.len();
    let cut = (n - 1) / 16 * 16;
    use paddock_engine::generator::Generator;
    let mut m = load(exec, &dir, 8192, 2048);
    assert!(m.enable_batch(2).expect("batch") >= 2);
    let rel = |a: &[f32], b: &[f32]| {
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
        for (x, y) in a.iter().zip(b) {
            num += ((x - y) as f64).powi(2);
            den += (*y as f64).powi(2);
            mx = mx.max((x - y).abs());
        }
        ((num / den).sqrt(), mx)
    };
    let cold = m
        .forward_prefill_batch(&[(0, ext.clone())])
        .expect("cold")
        .remove(0);
    assert_eq!(
        m.take_prefill_reused(0),
        0,
        "the cold prompt found a cache entry"
    );
    let idx = m.ckpt_at(&ext, cut).expect("a checkpoint at the cut");
    // the no-cache baseline: C rows clean (its end state = the state at C),
    // then the tail a row a tick
    m.forward_prefill_batch(&[(1, ext[..cut].to_vec())])
        .expect("clean");
    let diffs = m.ckpt_vs_slot(idx, 1).expect("compare");
    let worst = diffs
        .iter()
        .fold((0f32, 0f32), |a, &(_, st, c)| (a.0.max(st), a.1.max(c)));
    eprintln!(
        "checkpoint at {cut} vs a clean {cut}-row prefill: state |d| {:.3e}, window |d| {:.3e}",
        worst.0, worst.1
    );
    assert_eq!(
        worst,
        (0.0, 0.0),
        "the checkpoint is not the state at its cut"
    );
    let mut base = Vec::new();
    for (k, &t) in ext[cut..].iter().enumerate() {
        let l = m
            .forward_batch(&[0, t], &[0, (cut + k) as u32])
            .expect("tail tick");
        base = l[l.len() / 2..].to_vec();
    }
    let warm = m
        .forward_prefill_batch(&[(1, ext.clone())])
        .expect("warm")
        .remove(0);
    let reused = m.take_prefill_reused(1);
    let (rc, mc) = rel(&warm, &cold);
    let (rb, mb) = rel(&warm, &base);
    let (rbc, _) = rel(&base, &cold);
    eprintln!(
        "resumed over {reused} rows; last logits vs cold: rel rms {rc:.3e} (max {mc:.2}), vs the no-cache baseline: {rb:.3e} (max {mb:.2}); baseline vs cold {rbc:.3e}; top-1 {} / {} / {}",
        argmax(&warm),
        argmax(&base),
        argmax(&cold)
    );
    assert_eq!(reused, cut, "the warm prompt did not resume at the cut");
    // past 2048 positions the sparse MQA's top-k margins make the paths'
    // logits differ at this size whichever path runs (the checkpoint itself
    // is the bit-exact gate above): a resume must stay inside that noise and
    // keep the top-1
    assert!(
        rb <= 1.5 * rbc + 0.05,
        "the resume parts from the no-cache baseline beyond path noise"
    );
    assert_eq!(argmax(&warm), argmax(&base), "the resume moved the top-1");
    // both slots decode on greedily
    let mut t = [argmax(&cold), argmax(&warm)];
    let mut pos = [n as u32, n as u32];
    let mut same = 0;
    for _ in 0..32 {
        let l = m.forward_batch(&t, &pos).expect("tick");
        let v = l.len() / 2;
        t = [argmax(&l[..v]), argmax(&l[v..])];
        if t[0] != t[1] {
            break;
        }
        same += 1;
        pos = [pos[0] + 1, pos[1] + 1];
    }
    eprintln!("decode: the cold and resumed slots agree for {same} greedy tokens");
}
