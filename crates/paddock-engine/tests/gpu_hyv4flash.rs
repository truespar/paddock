//! Hy4.1-flash (hy_v4_flash, the NVFP4 release) on CUDA.
//!
//! - `layers_match_the_reference`: a few layers, each alone on one card, from
//!   the residual state a plain-torch F32 reference of the same served classes
//!   gives it to the state that leaves it. As prompt walks, then the last rows
//!   again as single ticks and as rounds of a few rows.
//!   `HYV4FLASH_GOLDENS=<a.safetensors>[:<b.safetensors>..]`, the release at
//!   `HYV4FLASH_DIR` (default `/llms/hf/Hy4.1-flash-NVFP4`).
//! - `the_pair_reads_transcripts`, `the_pair_drafts`, `the_pair_is_timed`: the
//!   whole model over two cards, heavy. `HYV4FLASH_CHATS=<json>` holds transcripts another
//!   engine wrote on the same weights, with its logprobs.
//! - `the_tower_matches_the_reference`: pictures through the tower alone, one
//!   card. `HYV4FLASH_VIS=<dir>` of a safetensors file a picture: its bytes,
//!   the reference's patches of it and its embeddings in F32.
//! - `the_pair_reads_pictures`: as the transcripts, `HYV4FLASH_VIS_CHATS`, whose
//!   prompts have pictures.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use paddock_engine::generator::{FinishSample, Generator, RowSample};
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::hyv4flash::{HyV4FlashGpu, Kind, LoadOpts};
use paddock_engine::gpu_model::qwen35::vision::VisionModel;
use paddock_engine::sampler::DevicePlan;
use paddock_engine::service::MmChunk;
use paddock_engine::tp_group::TpGroup;
use paddock_models::safetensors::{SafetensorsFile, ShardedSafetensors};

fn release() -> Option<PathBuf> {
    let d = std::env::var_os("HYV4FLASH_DIR")
        .map_or_else(|| "/llms/hf/Hy4.1-flash-NVFP4".into(), PathBuf::from);
    Some(d).filter(|d| d.join("config.json").exists())
}

fn goldens() -> Vec<PathBuf> {
    std::env::var("HYV4FLASH_GOLDENS")
        .map(|v| v.split(':').map(PathBuf::from).collect())
        .unwrap_or_default()
}

fn words<const N: usize>(f: &SafetensorsFile, name: &str) -> Vec<[u8; 4]> {
    let (t, b) = f.bytes(name).unwrap_or_else(|| panic!("no {name}"));
    assert_eq!(t.shape.len(), N, "{name}: {:?}", t.shape);
    b.as_chunks::<4>().0.to_vec()
}

/// `[rows][4][3072]` as the lane lays it out, `[rows][3072][4]`.
fn state(f: &SafetensorsFile, name: &str) -> Vec<f32> {
    let w = 3072;
    let b = words::<3>(f, name);
    let mut out = vec![0.0f32; b.len()];
    for (row, to) in b.chunks_exact(4 * w).zip(out.chunks_exact_mut(4 * w)) {
        for s in 0..4 {
            for c in 0..w {
                to[c * 4 + s] = f32::from_le_bytes(row[s * w + c]);
            }
        }
    }
    out
}

/// Each row's error, as a share of what the layer changed: (median, p99,
/// worst, the worst's row).
fn off(got: &[f32], want: &[f32], from: &[f32]) -> (f32, f32, f32, usize) {
    let w = 4 * 3072;
    let norm = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut e: Vec<(f32, usize)> = got
        .chunks_exact(w)
        .zip(want.chunks_exact(w))
        .zip(from.chunks_exact(w))
        .enumerate()
        .map(|(i, ((g, t), f))| ((norm(g, t) / norm(t, f)) as f32, i))
        .collect();
    assert!(
        e.iter().all(|e| e.0.is_finite()),
        "a row that is not finite"
    );
    e.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = e.len();
    (e[n / 2].0, e[n * 99 / 100].0, e[n - 1].0, e[n - 1].1)
}

/// (median, p99) a row may lie from the reference, as a share of what its
/// layer changed: a layer of bf16 products alone, and one with W4A4 experts,
/// where a bf16 step of an input moves some of its 4-bit codes. The lane's own
/// two routes lie as far from each other there.
const DENSE_OFF: (f32, f32) = (0.003, 0.006);
const EXPERTS_OFF: (f32, f32) = (0.04, 0.12);

/// Rows up to `upto` through one layer, `step` a pass.
fn go(
    m: &mut HyV4FlashGpu,
    (at, ids, from): (usize, &[u32], &[f32]),
    upto: usize,
    step: usize,
    kind: Kind,
) -> Vec<f32> {
    let w = 4 * 3072;
    let mut got = Vec::new();
    for i in (m.held(0)..upto).step_by(step) {
        let j = (i + step).min(upto);
        let s = m.layer_alone(at, &ids[i..j], kind, &from[i * w..j * w]);
        got.extend(s.expect("layer"));
    }
    got
}

#[test]
fn layers_match_the_reference() {
    let (Some(dir), goldens) = (release(), goldens()) else {
        return;
    };
    if goldens.is_empty() {
        eprintln!("skipped: no HYV4FLASH_GOLDENS");
        return;
    }
    let Some(exec) = common::gpu() else {
        return;
    };
    let held = vec![0, 1, 2, 41];
    let rows = 2048;
    let t = std::time::Instant::now();
    let opts = LoadOpts {
        max_ctx: 8192,
        rows,
        layers: Some(held.clone()),
        pictures: false,
    };
    let mut m = HyV4FlashGpu::load(Arc::new(exec), &dir, &opts).expect("release");
    eprintln!("loaded in {:.1} s", t.elapsed().as_secs_f32());
    let w = 4 * 3072;
    let mut bad = Vec::new();
    for path in goldens {
        let f = SafetensorsFile::open(&path).expect("golden");
        let ids: Vec<u32> = words::<1>(&f, "ids.0")
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        for (at, il) in held.iter().enumerate() {
            let (from, want) = (
                state(&f, &format!("in.0.{il}")),
                state(&f, &format!("h.0.{il}")),
            );
            let n = ids.len();
            let seq = (at, ids.as_slice(), from.as_slice());
            let walk = go(&mut m, seq, n, rows, Kind::Prompt);
            let e = off(&walk, &want, &from);
            eprintln!("{n} tokens, layer {il}: walk    {e:?}");
            let mut hold = |what: &str, e: (f32, f32, f32, usize)| {
                let limit = if *il == 0 { DENSE_OFF } else { EXPERTS_OFF };
                if e.0 > limit.0 || e.1 > limit.1 {
                    bad.push(format!("{n} tokens, layer {il}, {what}: {e:?}"));
                }
            };
            hold("walk", e);
            // the last rows again, a row and a few rows at a time
            for (what, step, few) in [("ticks", 1, 24), ("rounds", 4, 48), ("wide", 32, 96)] {
                m.clear();
                go(&mut m, seq, n - few, rows, Kind::Prompt);
                let tail = go(&mut m, seq, n, step, Kind::Tick);
                let k = (n - few) * w;
                let e = off(&tail, &want[k..], &from[k..]);
                let d = off(&tail, &walk[k..], &from[k..]);
                eprintln!("{n} tokens, layer {il}: {what:7} {e:?}, to the walk {d:?}");
                hold(what, e);
            }
            m.clear();
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

const SEATS: usize = 32;

fn ln_softmax_at(l: &[f32], id: usize) -> f64 {
    let m = l.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = l.iter().map(|v| f64::from(v - m).exp()).sum();
    f64::from(l[id] - m) - sum.ln()
}

fn top(l: &[f32]) -> usize {
    (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b })
}

/// The release over two cards.
fn pair(dir: &std::path::Path, layers: Option<Vec<usize>>) -> Option<Box<dyn Generator>> {
    let pack = common::pack()?;
    let dir = dir.to_owned();
    let part = move |e: Arc<GpuExecutor>| -> Result<Box<dyn Generator>, String> {
        let opts = LoadOpts {
            max_ctx: 16384,
            rows: 2048,
            layers: layers.clone(),
            pictures: true,
        };
        let m = HyV4FlashGpu::load(e, &dir, &opts).map_err(|e| e.to_string())?;
        Ok(Box::new(m))
    };
    let t = Instant::now();
    let mut g = TpGroup::load(&[0, 1], Some(&pack), part).expect("the pair");
    assert_eq!(g.enable_batch(SEATS).expect("slots"), SEATS);
    eprintln!("the pair loaded in {:.1} s", t.elapsed().as_secs_f32());
    Some(Box::new(g))
}

struct Chat {
    ids: Vec<u32>,
    prompt: usize,
    /// golden files (`HYV4FLASH_VIS`) of the prompt's pictures, in order
    pictures: Vec<String>,
    /// of token i + 1 after the first i + 1, and the reference's own pick there
    logprobs: Vec<f64>,
    picks: Vec<usize>,
}

fn chats() -> Vec<Chat> {
    chats_of("HYV4FLASH_CHATS")
}

fn chats_of(var: &str) -> Vec<Chat> {
    let Some(path) = std::env::var_os(var) else {
        return Vec::new();
    };
    let text = std::fs::read_to_string(path).expect("transcripts");
    let all: serde_json::Value = serde_json::from_str(&text).expect("json");
    let ints = |v: &serde_json::Value| -> Vec<usize> {
        let a = v.as_array().expect("a list").iter();
        a.map(|x| x.as_u64().expect("an id") as usize).collect()
    };
    let of = |c: &serde_json::Value| Chat {
        ids: ints(&c["ids"]).iter().map(|&i| i as u32).collect(),
        prompt: c["n_prompt"].as_u64().expect("n_prompt") as usize,
        logprobs: c["alone"]["logprobs"]
            .as_array()
            .expect("logprobs")
            .iter()
            .map(|x| x.as_f64().expect("a logprob"))
            .collect(),
        picks: ints(&c["alone"]["top"]),
        pictures: c["pictures"].as_array().map_or_else(Vec::new, |a| {
            a.iter()
                .map(|x| x.as_str().expect("a name").to_owned())
                .collect()
        }),
    };
    all.as_array().expect("chats").iter().map(of).collect()
}

/// The whole model over two cards: transcripts another engine wrote on the
/// same weights, seated together, answer tokens forced; what a prompt comes to
/// alone, beside others and over a cached prefix; and what a tick takes.
#[test]
fn the_pair_reads_transcripts() {
    let (Some(dir), chats) = (release(), chats()) else {
        return;
    };
    if chats.is_empty() || !common::heavy() {
        eprintln!("skipped: no HYV4FLASH_CHATS, or not asked for heavy tests");
        return;
    }
    let Some(mut g) = pair(&dir, None) else {
        return;
    };
    let v = g.vocab();
    let prompts: Vec<(usize, Vec<u32>)> = chats
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c.ids[..c.prompt].to_vec()))
        .collect();
    let t = Instant::now();
    let together = g.forward_prefill_batch(&prompts).expect("prompts");
    let rows: usize = prompts.iter().map(|p| p.1.len()).sum();
    eprintln!("{rows} prompt rows in {:.2} s", t.elapsed().as_secs_f32());
    let mut d: Vec<Vec<f64>> = vec![Vec::new(); chats.len()];
    let mut same = vec![0usize; chats.len()];
    let mut mark = |i: usize, at: usize, l: &[f32]| {
        let c = &chats[i];
        let lp = ln_softmax_at(l, c.ids[at + 1] as usize);
        d[i].push((lp - c.logprobs[at]).abs());
        same[i] += (top(l) == c.picks[at]) as usize;
    };
    for (i, l) in together.iter().enumerate() {
        mark(i, chats[i].prompt - 1, l);
    }
    let (t, mut ticks) = (Instant::now(), 0);
    for s in 0.. {
        let (mut toks, mut pos) = (vec![0u32; chats.len()], vec![0u32; chats.len()]);
        for (i, c) in chats.iter().enumerate() {
            if c.prompt + s + 1 < c.ids.len() {
                toks[i] = c.ids[c.prompt + s];
                pos[i] = (c.prompt + s) as u32;
            }
        }
        if pos.iter().all(|p| *p == 0) {
            break;
        }
        let l = g.forward_batch(&toks, &pos).expect("tick");
        for (i, p) in pos.iter().enumerate().filter(|p| *p.1 > 0) {
            mark(i, *p as usize, &l[i * v..(i + 1) * v]);
        }
        ticks += 1;
    }
    eprintln!("{ticks} ticks in {:.2} s", t.elapsed().as_secs_f32());
    let mut bad = 0;
    for (i, mut d) in d.into_iter().enumerate() {
        d.sort_by(f64::total_cmp);
        let (n, p90) = (d.len(), d[d.len() * 9 / 10]);
        eprintln!(
            "chat {i}: {n} tokens, |d| p50 {:.4} p90 {p90:.4} max {:.3}, top-1 {}/{n}",
            d[n / 2],
            d[n - 1],
            same[i]
        );
        bad += (p90 > 0.4 || same[i] * 100 < n * 90) as usize;
    }
    // over what the cache kept, and alone and cold
    let mut parted = 0;
    for (what, slot) in [("resumed", 6), ("on another slot", 7)] {
        for (i, p) in &prompts {
            let l = g.forward_prefill(slot, p).expect("prompt");
            let kept = g.take_prefill_reused(slot);
            let n = l.iter().zip(&together[*i]).filter(|(a, b)| a != b).count();
            eprintln!("chat {i} {what} over {kept}: {n} logits off");
            parted += n;
        }
    }
    parted += read_in_pieces(&mut *g, &prompts);
    let again = share_a_start(&mut *g, &prompts);
    assert_eq!((bad, parted, again), (0, 0, (0, 0)));
}

/// Prompts that start alike and end differently: one after the other (the same
/// text, another question), and queued together (a system prompt some sessions
/// share). Values that differ from a cold read's, and prompts that reused less
/// than they should.
fn share_a_start(g: &mut dyn Generator, prompts: &[(usize, Vec<u32>)]) -> (usize, usize) {
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let long = prompts.iter().map(|p| &p.1).max_by_key(|p| p.len());
    let long = long.expect("a prompt");
    // the first `keep` tokens, then `more` others
    let ending = |keep: usize, more: usize, seed: u32| -> Vec<u32> {
        let new = (0..more as u32).map(|i| 1000 + (i * 37 + seed * 101) % 50_000);
        long[..keep].iter().copied().chain(new).collect()
    };
    let (mut off, mut short) = (0, 0);
    let mut seen = Vec::new();
    g.release_inactive_slots(&[false; SEATS]);
    for (seed, (back, more)) in [(40, 60), (700, 300), (3000, 900)].into_iter().enumerate() {
        let p = ending(long.len() - back, more, seed as u32);
        let t = Instant::now();
        let l = g.forward_prefill(0, &p).expect("prompt");
        let (took, kept) = (t.elapsed(), g.take_prefill_reused(0));
        eprintln!(
            "another ending {back} tokens before the end of {}: over {kept}, {:.1} ms",
            long.len(),
            took.as_secs_f64() * 1e3
        );
        short += usize::from(kept + 4 * back.max(256) + 16 < long.len());
        seen.push((p, l));
    }
    // five sessions nobody has seen, 6,000 tokens of them the same
    let shared = 6000.min(long.len() / 2);
    let own: Vec<Vec<u32>> = (0..5)
        .map(|i| {
            let p = ending(shared, 500 + 100 * i, 7 + i as u32);
            [&[99], &p[1..]].concat()
        })
        .collect();
    g.release_inactive_slots(&[false; SEATS]);
    for (slot, p) in own.iter().enumerate() {
        g.prefill_begin(slot, p.clone()).expect("queued");
    }
    let mut ends = Vec::new();
    while ends.len() < own.len() {
        g.prefill_prepare(2048).expect("prepared");
        ends.extend(g.forward_mixed(&[], 2048).expect("a mixed tick").1);
    }
    for (slot, l, _) in ends {
        let kept = g.take_prefill_reused(slot);
        eprintln!("session {slot} over {kept} of the {shared} they share");
        // the second may start in the very pass that reads where they part
        let least = [0, shared.saturating_sub(2048)];
        short += usize::from(kept < *least.get(slot).unwrap_or(&(shared / 16 * 16)));
        seen.push((own[slot].clone(), l));
    }
    // against an empty cache
    for (p, l) in &seen {
        g.release_inactive_slots(&[false; SEATS]);
        g.enable_batch(SEATS).expect("seated anew");
        off += differ(l, &g.forward_prefill(1, p).expect("prompt"));
        short += usize::from(g.take_prefill_reused(1) != 0);
    }
    eprintln!(
        "{} prompts that share a start: {off} values off, {short} reused too little",
        seen.len()
    );
    (off, short)
}

/// New prompts read a piece a tick beside a stream that decodes, against each
/// read by itself and the stream without them. Values that differ.
fn read_in_pieces(g: &mut dyn Generator, prompts: &[(usize, Vec<u32>)]) -> usize {
    const BESIDE: usize = 7;
    g.release_inactive_slots(&[false; SEATS]);
    let (v, own) = (g.vocab(), &prompts[0].1);
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let mut alone: Vec<Vec<f32>> = vec![g.forward_prefill(BESIDE, own).expect("prompt")];
    let tick = |l: &[f32], n: usize| (BESIDE, top(l) as u32, (own.len() + n) as u32);
    for n in 0..24 {
        let (slot, t, p) = tick(&alone[n], n);
        let (mut toks, mut pos) = ([0; SEATS], [0; SEATS]);
        (toks[slot], pos[slot]) = (t, p);
        let l = g.forward_batch(&toks, &pos).expect("tick");
        alone.push(l[slot * v..][..v].to_vec());
    }
    let (mut off, mut first) = (0, 100);
    for budget in [2048, 777] {
        // no prefix of theirs has been seen
        first += 1;
        let new = |p: &Vec<u32>| [&[first], &p[1..]].concat();
        let prompts: Vec<(usize, Vec<u32>)> = prompts.iter().map(|(i, p)| (*i, new(p))).collect();
        g.release_inactive_slots(&[false; SEATS]);
        let mut beside = g.forward_prefill(BESIDE, own).expect("prompt");
        for (slot, p) in &prompts {
            g.prefill_begin(*slot, p.clone()).expect("queued");
        }
        let (mut ends, mut ticks) = (Vec::new(), 0);
        while ends.len() < prompts.len() {
            g.prefill_prepare(budget).expect("prepared");
            let dec: Vec<_> = (ticks < 24)
                .then(|| tick(&beside, ticks))
                .into_iter()
                .collect();
            let (l, done) = g.forward_mixed(&dec, budget).expect("a mixed tick");
            if !dec.is_empty() {
                beside = l;
                ticks += 1;
                off += differ(&beside, &alone[ticks]);
            }
            ends.extend(done);
        }
        let order: Vec<usize> = ends.iter().map(|e| e.0).collect();
        g.release_inactive_slots(&[false; SEATS]);
        for (slot, l, n) in &ends {
            let p = &prompts[*slot].1;
            assert_eq!(*n, p.len());
            off += differ(l, &g.forward_prefill(6, p).expect("prompt"));
        }
        eprintln!("pieces of {budget} beside {ticks} ticks, done {order:?}: {off} values off");
    }
    off
}

/// Rounds of drafts against the ticks they stand for, one stream and all of
/// them together: every kept row's logits must be the tick's, bit for bit. And
/// what the drafts are worth: how many a round keeps, what it takes
/// (`PADDOCK_HY4_ALL_DRAFTS`: of all of them, not of those it thinks worth it).
#[test]
fn the_pair_drafts() {
    const TOKENS: usize = 192;
    let (Some(dir), chats) = (release(), chats()) else {
        return;
    };
    if chats.is_empty() || !common::heavy() {
        eprintln!("skipped: no HYV4FLASH_CHATS, or not asked for heavy tests");
        return;
    }
    let Some(mut g) = pair(&dir, None) else {
        return;
    };
    assert!(g.spec_capable(), "the release's drafter is not seated");
    let v = g.vocab();
    let depth = g.spec_fixed_draft_depth().expect("a block drafter");
    let prompt = |c: &Chat| c.ids[..c.prompt].to_vec();
    let groups: Vec<Vec<usize>> = (0..chats.len())
        .map(|i| vec![i])
        .chain([(0..chats.len()).collect()])
        .collect();
    let (mut off, mut alone) = (0, Vec::new());
    for on in groups {
        // (tokens so far, every token's logits) by stream
        let start = |g: &mut dyn Generator| -> Vec<(Vec<u32>, Vec<Vec<f32>>)> {
            g.release_inactive_slots(&[false; SEATS]);
            let items: Vec<_> = on.iter().map(|&i| (i, prompt(&chats[i]))).collect();
            let l = g.forward_prefill_batch(&items).expect("prompts");
            let each = items.into_iter().zip(l);
            each.map(|((_, t), l)| (t, vec![l])).collect()
        };
        let mut ticks = start(&mut *g);
        for _ in 0..TOKENS {
            let (mut toks, mut pos) = ([0; SEATS], [0; SEATS]);
            for (&i, (t, l)) in on.iter().zip(&mut ticks) {
                (toks[i], pos[i]) = (top(&l[l.len() - 1]) as u32, t.len() as u32);
                t.push(toks[i]);
            }
            let l = g.forward_batch(&toks, &pos).expect("tick");
            for (&i, (_, of)) in on.iter().zip(&mut ticks) {
                of.push(l[i * v..][..v].to_vec());
            }
        }
        let mut rounds = start(&mut *g);
        let (mut offered, mut rows, mut kept) = (0, 0, vec![0; depth]);
        // how sure the drafter was that all up to a draft stay, by tenths:
        // (drafts, of them kept)
        let mut sure = [(0u32, 0u32); 10];
        let (mut drafting, mut verifying) = (Vec::new(), Vec::new());
        while rounds.iter().any(|r| r.1.len() <= TOKENS) {
            let next: Vec<(usize, u32)> = on
                .iter()
                .zip(&rounds)
                .map(|(&i, (_, l))| (i, top(&l[l.len() - 1]) as u32))
                .collect();
            for (&i, (t, _)) in on.iter().zip(&rounds) {
                let warm = g.spec_ensure_warm(i, t, t.len() as u32 - 1);
                assert!(warm.expect("warm"), "stream {i} at {}", t.len());
            }
            let t = Instant::now();
            let drafts = g.spec_draft_batch(&next, depth).expect("drafts");
            drafting.push(t.elapsed().as_secs_f64() * 1e3);
            let conf = g.spec_draft_conf().expect("confidences");
            let reqs: Vec<(usize, usize, Vec<u32>)> = next
                .iter()
                .zip(drafts.expect("a drafter"))
                .zip(&rounds)
                .map(|((&(i, first), d), (t, _))| (i, t.len(), [vec![first], d].concat()))
                .collect();
            let t = Instant::now();
            let l = g.forward_spec_verify(&reqs).expect("round").expect("rows");
            verifying.push(t.elapsed().as_secs_f64() * 1e3);
            let (mut row, mut took) = (0, Vec::new());
            for (((_, _, ids), (t, of)), conf) in reqs.iter().zip(&mut rounds).zip(&conf) {
                let mut n = 0;
                for (j, &id) in ids.iter().enumerate() {
                    let l = &l[(row + j) * v..][..v];
                    t.push(id);
                    of.push(l.to_vec());
                    n += 1;
                    if ids.get(j + 1).is_none_or(|&d| d != top(l) as u32) {
                        break;
                    }
                }
                let mut all = 0.0;
                for (j, c) in conf.iter().enumerate().take(ids.len() - 1) {
                    all += c;
                    let at = &mut sure[((all.exp() * 10.0) as usize).min(9)];
                    *at = (at.0 + 1, at.1 + u32::from(j + 1 < n));
                }
                offered += 1;
                rows += ids.len();
                kept[..n - 1].iter_mut().for_each(|k| *k += 1);
                row += ids.len();
                took.push(n as u32);
            }
            g.spec_commit(&took).expect("commit");
        }
        let mut worst = Vec::new();
        for ((a, al), (b, bl)) in ticks.iter().zip(&rounds) {
            let rows = al.iter().zip(bl).position(|(a, b)| a != b);
            worst.push(rows.unwrap_or(TOKENS + 1));
            off += usize::from(rows.is_some());
            let n = a.len().min(b.len());
            off += usize::from(a[..n] != b[..n]);
        }
        let mid = |t: &mut Vec<f64>| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        };
        let rate = |k: &usize| format!("{:.2}", *k as f64 / offered as f64);
        let tokens = offered + kept.iter().sum::<usize>();
        eprintln!(
            "chats {on:?}: {:.2} tokens a round of {:.2} rows, kept {}; a draft {:.2} ms, a round's rows {:.2} ms; the ticks' bits for {worst:?} rows",
            tokens as f64 / offered as f64,
            rows as f64 / offered as f64,
            kept.iter().map(rate).collect::<Vec<_>>().join(" "),
            mid(&mut drafting),
            mid(&mut verifying),
        );
        let share = |(n, k): &(u32, u32)| format!("{:.2}/{n}", f64::from(*k) / f64::from(*n));
        let by: Vec<String> = sure.iter().map(share).collect();
        eprintln!("  kept by how sure, in tenths: {}", by.join(" "));
        alone = ticks;
    }

    // three streams' rounds, each behind a piece of the other three's prompts
    g.release_inactive_slots(&[false; SEATS]);
    let (first, late) = (0..3, 3..chats.len());
    let mut on: Vec<(Vec<u32>, u32)> = Vec::new();
    for i in first {
        let t = prompt(&chats[i]);
        let l = g.forward_prefill(i, &t).expect("prompt");
        on.push((t, top(&l) as u32));
    }
    // whose prefixes have not been seen
    let new = |i: usize| [&[300], &prompt(&chats[i])[1..]].concat();
    for i in late.clone() {
        g.prefill_begin(i, new(i)).expect("queued");
    }
    let (mut ran, mut ended) = (0, Vec::new());
    while !g.prefill_queue().is_empty() {
        g.prefill_prepare(777).expect("prepare");
        for (i, (t, _)) in on.iter().enumerate() {
            let warm = g.spec_ensure_warm(i, t, t.len() as u32 - 1);
            assert!(warm.expect("warm"), "stream {i} at {}", t.len());
        }
        let next: Vec<(usize, u32)> = on.iter().enumerate().map(|(i, s)| (i, s.1)).collect();
        let drafts = g.spec_draft_batch(&next, depth).expect("drafts");
        let reqs: Vec<(usize, usize, Vec<u32>)> = drafts
            .expect("a drafter")
            .into_iter()
            .zip(on.iter().enumerate())
            .map(|(d, (i, (t, n)))| (i, t.len(), [vec![*n], d].concat()))
            .collect();
        let plans = vec![DevicePlan::Greedy; reqs.iter().map(|r| r.2.len()).sum()];
        let (picks, ends) = g
            .forward_mixed_spec_plans(&reqs, 777, &plans, &[])
            .expect("round");
        let picks = picks.expect("a round beside a prompt");
        let mut left = picks.as_slice();
        for ((t, next), (_, _, ids)) in on.iter_mut().zip(&reqs) {
            let (drew, rest) = left.split_at(ids.len());
            left = rest;
            for (j, (&id, &then)) in ids.iter().zip(drew).enumerate() {
                t.push(id);
                *next = then;
                if ids.get(j + 1) != Some(&then) {
                    break;
                }
            }
        }
        for (slot, l, _) in ends {
            let FinishSample::Logits(l) = l else {
                panic!("a finished prompt without logits");
            };
            ended.push((slot, l));
        }
        ran += 1;
    }
    let by = on.iter().zip(&alone).map(|((t, _), (a, _))| {
        let n = t.len().min(a.len());
        (n, t[..n] == a[..n])
    });
    let by: Vec<(usize, bool)> = by.collect();
    off += by.iter().filter(|b| !b.1).count();
    let took: Vec<usize> = by.iter().zip(&chats).map(|(b, c)| b.0 - c.prompt).collect();
    g.release_inactive_slots(&[false; SEATS]);
    for (slot, l) in &ended {
        off += usize::from(*l != g.forward_prefill(7, &new(*slot)).expect("prompt"));
    }
    let n = ended.len();
    eprintln!("{ran} rounds beside {n} prompts: {took:?} tokens, {off} things off");
    assert_eq!(n, late.len());
    assert_eq!(off, 0, "a round is not its ticks");
}

/// What a tick, a round by its depth (`PADDOCK_HY4_ALL_DRAFTS`) and a prompt
/// take over two cards; `HYV4FLASH_LAYERS=0,1,2` of some layers alone,
/// `HYV4FLASH_SHAPES=1024x32` for prompts of 1024 tokens on 32 streams.
#[test]
fn the_pair_is_timed() {
    let Some(dir) = release() else {
        return;
    };
    let some = std::env::var("HYV4FLASH_LAYERS").ok().map(|v| {
        let ids = v.split(',').map(|l| l.parse().expect("a layer"));
        ids.collect::<Vec<usize>>()
    });
    if !common::heavy() {
        eprintln!("skipped: not asked for heavy tests");
        return;
    }
    let Some(mut g) = pair(&dir, some) else {
        return;
    };
    // seconds for a tracer to attach, or for the Engram tables to be read
    if let Some(s) = std::env::var("HYV4FLASH_HOLD")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        std::thread::sleep(std::time::Duration::from_secs(s));
    }
    let plan = vec![RowSample::Device(DevicePlan::Greedy); SEATS];
    let mut seed = 7u32;
    let shapes = std::env::var("HYV4FLASH_SHAPES");
    let shapes = shapes.unwrap_or("128x1,2048x1,2048x8,1024x16,1024x32".into());
    for shape in shapes.split(',') {
        let (n, live) = shape.split_once('x').expect("tokens x streams");
        let (n, live): (usize, usize) = (n.parse().expect("n"), live.parse().expect("live"));
        let mut prompt = || -> Vec<u32> {
            let next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                1000 + (seed >> 8) % 100_000
            };
            std::iter::repeat_with(next).take(n).collect()
        };
        let items: Vec<(usize, Vec<u32>)> = (0..live).map(|s| (s, prompt())).collect();
        let t = Instant::now();
        let l = g.forward_prefill_batch(&items).expect("prompts");
        let read = t.elapsed().as_secs_f64();
        let mut toks: Vec<u32> = l.iter().map(|l| top(l) as u32).collect();
        let ticks = 100;
        let mut took = Vec::new();
        for s in 0..ticks {
            let t = Instant::now();
            let pos = vec![(n + s) as u32; live];
            let out = g.forward_batch_sampled(&toks, &pos, &plan[..live]);
            toks = out.expect("tick").ids;
            took.push(t.elapsed().as_secs_f64() * 1e3);
        }
        took.sort_by(f64::total_cmp);
        eprintln!(
            "{n} tokens x{live}: read in {:.1} ms, a tick {:.2} ms (p10 {:.2}, p90 {:.2})",
            read * 1e3,
            took[ticks / 2],
            took[ticks / 10],
            took[ticks * 9 / 10]
        );
        if g.spec_capable() {
            let mut at = vec![n + ticks; live];
            let (mut drafting, mut rows) = (Vec::new(), Vec::new());
            for k in 0..=7 {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for _ in 0..15 {
                    for (s, &at) in at.iter().enumerate() {
                        let warm = g.spec_ensure_warm(s, &[], at as u32 - 1);
                        assert!(warm.expect("warm"));
                    }
                    let next: Vec<(usize, u32)> = toks.iter().copied().enumerate().collect();
                    let t = Instant::now();
                    let d = g.spec_draft_batch(&next, k).expect("drafts");
                    a.push(t.elapsed().as_secs_f64() * 1e3);
                    let d = d.expect("a drafter").into_iter();
                    let reqs: Vec<(usize, usize, Vec<u32>)> = next
                        .iter()
                        .zip(d)
                        .map(|(&(s, t), d)| (s, at[s], [vec![t], d].concat()))
                        .collect();
                    let t = Instant::now();
                    let drew = g.forward_spec_batch(&reqs).expect("round").expect("picks");
                    b.push(t.elapsed().as_secs_f64() * 1e3);
                    let mut left = drew.as_slice();
                    for (s, _, ids) in &reqs {
                        let (drew, rest) = left.split_at(ids.len());
                        left = rest;
                        let same = ids[1..].iter().zip(drew).take_while(|(a, b)| a == b);
                        let kept = same.count();
                        toks[*s] = drew[kept];
                        at[*s] += kept + 1;
                    }
                }
                for (of, to) in [(&mut a, &mut drafting), (&mut b, &mut rows)] {
                    of.sort_by(f64::total_cmp);
                    to.push(format!("{:.2}", of[of.len() / 2]));
                }
            }
            eprintln!(
                "  by drafts 0..=7: drafting {}; the round {}",
                drafting.join(" "),
                rows.join(" ")
            );
        }
        g.release_inactive_slots(&[false; SEATS]);
    }
}

/// A golden's picture: its bytes, width and height.
fn picture(f: &SafetensorsFile) -> (Vec<u8>, usize, usize) {
    let (t, b) = f.bytes("rgb").expect("rgb");
    (b.to_vec(), t.shape[1], t.shape[0])
}

#[test]
fn the_tower_matches_the_reference() {
    let (Some(dir), Some(at)) = (release(), std::env::var_os("HYV4FLASH_VIS")) else {
        eprintln!("skipped: no HYV4FLASH_VIS");
        return;
    };
    let Some(exec) = common::gpu() else {
        return;
    };
    let exec = Arc::new(exec);
    let st = ShardedSafetensors::open_dir(&dir).expect("release");
    let vm = VisionModel::load_hy(exec.clone(), &st, &dir).expect("the tower");
    let mut files: Vec<PathBuf> = std::fs::read_dir(at)
        .expect("goldens")
        .map(|f| f.expect("a file").path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    files.sort();
    let mut bad = Vec::new();
    for path in files {
        let name = path.file_stem().expect("a name").to_string_lossy();
        let f = SafetensorsFile::open(&path).expect("golden");
        let floats = |n: &str| -> Vec<f32> {
            let b = words::<2>(&f, n);
            b.iter().map(|b| f32::from_le_bytes(*b)).collect()
        };
        let (rgb, w, h) = picture(&f);
        // the canvas against the reference's patches, in steps of a byte
        let (canvas, tw, th) = vm.resize_rgb(&rgb, w, h);
        let want = floats("pixels");
        let (pw, ph) = (tw / 16, th / 16);
        assert_eq!(want.len(), 3 * tw * th, "{name}: {w}x{h} became {tw}x{th}");
        let planar = vm.normalize_rgb(&canvas, tw, th);
        let mut theirs = vec![0.0f32; want.len()];
        for (i, patch) in want.as_chunks::<{ 3 * 256 }>().0.iter().enumerate() {
            let (py, px) = (i / pw, i % pw);
            for (j, v) in patch.iter().enumerate() {
                let (c, y, x) = (j / 256, j / 16 % 16, j % 16);
                theirs[c * tw * th + (py * 16 + y) * tw + px * 16 + x] = *v;
            }
        }
        let steps = |a: &[f32], b: &[f32]| -> (f32, f32) {
            let d = a.iter().zip(b).map(|(a, b)| (a - b).abs() * 127.5);
            let (sum, most) = d.fold((0.0f64, 0.0f32), |s, d| (s.0 + f64::from(d), s.1.max(d)));
            ((sum / a.len() as f64) as f32, most)
        };
        let px = steps(&planar, &theirs);
        // our tower on the reference's pixels, and on our own
        let gold = floats("f32");
        let t = Instant::now();
        let ours = vm.encode_batch_rgb(&[(&canvas, tw, th)]).expect("encode");
        exec.synchronize().expect("sync");
        let took = t.elapsed().as_secs_f64() * 1e3;
        let same_px = vm.encode(&theirs, tw, th).expect("encode");
        assert_eq!((ours[0].nx, ours[0].ny), (pw / 2 + 1, ph / 2), "{name}");
        let rel = |v: &[f32]| -> (f64, f64) {
            let mut each: Vec<f64> = v
                .as_chunks::<3072>()
                .0
                .iter()
                .zip(gold.as_chunks::<3072>().0)
                .map(|(a, b)| {
                    let sq = |x: f32| f64::from(x) * f64::from(x);
                    let d: f64 = a.iter().zip(b).map(|(a, b)| sq(a - b)).sum();
                    (d / b.iter().map(|b| sq(*b)).sum::<f64>()).sqrt()
                })
                .collect();
            each.sort_by(f64::total_cmp);
            (each[each.len() / 2], each[each.len() - 1])
        };
        let host = |v: &paddock_engine::gpu_model::qwen35::vision::VisionOutput| {
            exec.to_host(&v.embd).expect("host")
        };
        let (a, b) = (rel(&host(&same_px)), rel(&host(&ours[0])));
        let c = rel(&floats("bf16"));
        eprintln!(
            "{name}: {w}x{h} on {tw}x{th}, pixels off by {:.3} of 255 (most {:.0}); a row's error (median, worst) {a:.4?} on the reference's pixels, {b:.4?} on ours, {c:.4?} the reference in bf16; {took:.1} ms",
            px.0, px.1
        );
        if a.0 > 0.01 || a.1 > 0.1 || a.0 > c.0 {
            bad.push(name.into_owned());
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Prompts with pictures over two cards: what another engine answered on the
/// same weights, forced; and the same bits of a prompt alone, over its cached
/// prefix, read in pieces, and of its rounds of drafts.
#[test]
fn the_pair_reads_pictures() {
    const IMAGE: u32 = 120120;
    let (Some(dir), chats) = (release(), chats_of("HYV4FLASH_VIS_CHATS")) else {
        return;
    };
    if chats.is_empty() || !common::heavy() {
        eprintln!("skipped: no HYV4FLASH_VIS_CHATS, or not asked for heavy tests");
        return;
    }
    let goldens = PathBuf::from(std::env::var_os("HYV4FLASH_VIS").expect("HYV4FLASH_VIS"));
    let Some(mut g) = pair(&dir, None) else {
        return;
    };
    let v = g.vocab();
    // a run of image tokens is a picture
    let chunks = |c: &Chat, first: u32| -> Vec<MmChunk> {
        let (mut out, mut names) = (Vec::new(), c.pictures.iter());
        for run in c.ids[..c.prompt].chunk_by(|a, b| (*a == IMAGE) == (*b == IMAGE)) {
            out.push(if run[0] == IMAGE {
                let n = goldens.join(names.next().expect("a picture a run"));
                let f = SafetensorsFile::open(&n.with_extension("safetensors")).expect("golden");
                let (rgb, w, h) = picture(&f);
                MmChunk::Image { rgb, w, h }
            } else {
                MmChunk::Text(run.to_vec())
            });
        }
        if let (true, MmChunk::Text(t)) = (first != 0, &mut out[0]) {
            t[0] = first;
        }
        assert!(names.next().is_none());
        out
    };
    let items = chats.iter().enumerate().map(|(i, c)| (i, chunks(c, 0)));
    let items: Vec<(usize, Vec<MmChunk>)> = items.collect();
    let (mut bad, mut off) = (0, 0);
    let mut cold = Vec::new();
    for ((slot, chunks), c) in items.iter().zip(&chats) {
        let t = Instant::now();
        let (l, n) = g
            .forward_prefill_multimodal(*slot, chunks)
            .expect("a prompt with pictures");
        eprintln!(
            "chat {slot}: {n} rows in {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        assert_eq!(n, c.prompt, "chat {slot}: rows");
        cold.push(l);
    }
    let mut ticked: Vec<Vec<Vec<f32>>> = cold.iter().map(|l| vec![l.clone()]).collect();
    for s in 0.. {
        let (mut toks, mut pos) = (vec![0u32; chats.len()], vec![0u32; chats.len()]);
        for (i, c) in chats.iter().enumerate() {
            if c.prompt + s + 1 < c.ids.len() {
                (toks[i], pos[i]) = (c.ids[c.prompt + s], (c.prompt + s) as u32);
            }
        }
        if pos.iter().all(|p| *p == 0) {
            break;
        }
        let l = g.forward_batch(&toks, &pos).expect("tick");
        for (i, _) in pos.iter().enumerate().filter(|p| *p.1 > 0) {
            ticked[i].push(l[i * v..(i + 1) * v].to_vec());
        }
    }
    for (i, (c, l)) in chats.iter().zip(&ticked).enumerate() {
        let first = c.prompt - 1;
        let (mut d, mut same) = (Vec::new(), 0);
        for (j, l) in l.iter().enumerate() {
            let lp = ln_softmax_at(l, c.ids[first + j + 1] as usize);
            d.push((lp - c.logprobs[first + j]).abs());
            same += usize::from(top(l) == c.picks[first + j]);
        }
        d.sort_by(f64::total_cmp);
        let (n, p90) = (d.len(), d[d.len() * 9 / 10]);
        eprintln!(
            "chat {i}: {n} tokens, |d| p50 {:.4} p90 {p90:.4} max {:.3}, top-1 {same}/{n}",
            d[n / 2],
            d[n - 1]
        );
        // the other engine's tower runs in bf16. Its rounding alone moves our
        // own answer to a blurred page by a p90 of 0.46, and 49 picks of 500
        bad += usize::from(p90 > 0.6 || same * 100 < n * 88);
    }

    // over the cached prefix
    for ((slot, chunks), cold) in items.iter().zip(&cold) {
        let t = Instant::now();
        let (l, _) = g.forward_prefill_multimodal(8, chunks).expect("prompt");
        let kept = g.take_prefill_reused(8);
        let n = l.iter().zip(cold).filter(|(a, b)| a != b).count();
        eprintln!(
            "chat {slot} over {kept}: {n} logits off, {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
        off += n;
    }
    // another question about the same pictures
    for (slot, chunks) in &items {
        let end = chats[*slot].ids[..chats[*slot].prompt]
            .iter()
            .rposition(|&t| t == IMAGE)
            .expect("a picture");
        let mut other = chunks.clone();
        other.push(MmChunk::Text(vec![1000, 2000, 3000]));
        let asked = other.len() - 2;
        if let MmChunk::Text(t) = &mut other[asked] {
            t[1] = 4000;
        }
        let t = Instant::now();
        g.forward_prefill_multimodal(8, &other).expect("prompt");
        let (took, kept) = (t.elapsed(), g.take_prefill_reused(8));
        eprintln!(
            "another question after {end} rows over {kept}: {:.1} ms",
            took.as_secs_f64() * 1e3
        );
        off += usize::from(kept + 32 < end);
    }
    // all of them in pieces, no prefix of theirs having been seen, against
    // the same each by itself
    g.release_inactive_slots(&[false; SEATS]);
    let begun = g.prefill_begin_multimodal(
        chats
            .iter()
            .enumerate()
            .map(|(i, c)| (i, chunks(c, 101)))
            .collect(),
    );
    assert_eq!(begun.len(), chats.len());
    let mut ends = Vec::new();
    while ends.len() < chats.len() {
        g.prefill_prepare(777).expect("prepared");
        let (_, done) = g.forward_mixed(&[], 777).expect("a piece");
        ends.extend(done);
    }
    for (slot, l, n) in &ends {
        let c = &chats[*slot];
        assert_eq!(*n, c.prompt);
        g.release_inactive_slots(&[false; SEATS]);
        let (one, _) = g
            .forward_prefill_multimodal(9, &chunks(c, 101))
            .expect("prompt");
        let kept = g.take_prefill_reused(9);
        let n = l.iter().zip(&one).filter(|(a, b)| a != b).count();
        eprintln!("chat {slot} in pieces: {n} logits off one that resumed over {kept}");
        off += n;
    }

    // rounds of drafts against the ticks
    if g.spec_capable() {
        let depth = g.spec_fixed_draft_depth().expect("a block drafter");
        for ((slot, chunks), c) in items.iter().zip(&chats) {
            g.release_inactive_slots(&[false; SEATS]);
            g.forward_prefill_multimodal(*slot, chunks).expect("prompt");
            let (mut at, mut rounds) = (c.prompt, 0);
            while at + 1 < c.ids.len() {
                let t = &c.ids[..at];
                let warm = g.spec_ensure_warm(*slot, t, at as u32 - 1);
                assert!(warm.expect("warm"), "stream {slot} at {at}");
                let d = g.spec_draft_batch(&[(*slot, c.ids[at])], depth);
                let d = d.expect("drafts").expect("a drafter").remove(0);
                let ids = [vec![c.ids[at]], d].concat();
                let l = g.forward_spec_verify(&[(*slot, at, ids.clone())]);
                let l = l.expect("round").expect("rows");
                let mut n = 0;
                for (j, l) in l.chunks_exact(v).enumerate() {
                    if let Some(want) = ticked[*slot].get(at + j + 1 - c.prompt) {
                        off += usize::from(l != want);
                    }
                    n += 1;
                    if ids.get(j + 1).is_none() || ids.get(j + 1) != c.ids.get(at + j + 1) {
                        break;
                    }
                }
                g.spec_commit(&[n]).expect("commit");
                at += n as usize;
                rounds += 1;
            }
            let n = at - c.prompt;
            eprintln!(
                "chat {slot}: {:.2} tokens a round, {off} things off",
                n as f64 / f64::from(rounds)
            );
        }
    }
    assert_eq!((bad, off), (0, 0));
}
