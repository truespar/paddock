//! qwen4exp over two GPUs against the same checkpoint on one.
//!
//! The two are not the same arithmetic - a sum over all columns against the
//! sum of two halves' sums - so the streams may part. What has to hold: each
//! sublayer lands on one card's result to rounding, the logits are no further
//! from one card's than that card's are from its own by another route, the
//! group gives the same bits every time, and speculation commits its ticks.
//!
//! Heavy: `QWEN4EXP_TP_MODEL=<safetensors dir>`, two GPUs of one kind.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use paddock_engine::generator::{Generator, RowSample};
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_engine::sampler::DevicePlan;
use paddock_engine::tp_group::TpGroup;
use paddock_tokenizer::GgufTokenizer;

const SEATS: usize = 8;
const CTX: usize = 8192;
/// How far a sublayer's output may lie from one card's on the same input.
const LAYER_OFF: f64 = 2e-5;
/// ... and the experts' on a prompt walk, whose partials an NVFP4 pair rounds
/// to f16 before they are summed: a rank rounds its columns' part, one card
/// the whole. An f16 step at most.
const LAYER_OFF_F16: f64 = 1.0 / 2048.0;
/// ...and how far it was found to.
const LAYER_FOUND: &str = "3e-6";

const TEXTS: [&str; 4] = [
    "The history of the lighthouse begins with fires lit on hilltops. ",
    "fn merge(a: &[u32], b: &[u32]) -> Vec<u32> {\n    let mut out = Vec::new();\n",
    "Fråga: Vad heter Sveriges huvudstad och hur många bor där? Svar: ",
    "1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, ",
];

/// A model takes what memory the cards have, and the layer gate sets the
/// process's environment: one test at a time.
fn model() -> Option<(std::path::PathBuf, MutexGuard<'static, ()>)> {
    static CARDS: Mutex<()> = Mutex::new(());
    let Some(dir) = std::env::var_os("QWEN4EXP_TP_MODEL") else {
        common::missing("QWEN4EXP_TP_MODEL");
        return None;
    };
    let held = CARDS.lock().unwrap_or_else(|e| e.into_inner());
    Some((dir.into(), held))
}

/// Set or clear a development switch.
fn set(k: &str, v: Option<&std::ffi::OsStr>) {
    // SAFETY: the test holding `model`'s guard is the only one running, and no
    // walk is under way whose threads could be reading the environment
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

/// `n` tokens of `text`, repeated as needed.
fn prompt(tok: &GgufTokenizer, text: &str, n: usize) -> Vec<u32> {
    let ids = tok.encode(text).unwrap();
    ids.iter().copied().cycle().take(n).collect()
}

/// Distance between two rows of logits, relative to the first's size.
fn off(u: &[f32], v: &[f32]) -> f64 {
    let num: f64 = u.iter().zip(v).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = u.iter().map(|a| (*a as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn load(gpus: &[usize], dir: &std::path::Path) -> Box<dyn Generator> {
    load_seats(gpus, dir, SEATS)
}

fn load_seats(gpus: &[usize], dir: &std::path::Path, seats: usize) -> Box<dyn Generator> {
    let pack = common::pack().expect("a kernel pack");
    let dir = dir.to_owned();
    let part = move |e: Arc<GpuExecutor>| -> Result<Box<dyn Generator>, String> {
        let mut m =
            Qwen4ExpGpu::load_with_slots(&e, &dir, CTX, seats).map_err(|e| e.to_string())?;
        if m.has_in_file_mtp() {
            m.attach_mtp_in_file().map_err(|e| e.to_string())?;
        }
        Ok(Box::new(m))
    };
    let mut g: Box<dyn Generator> = if let [one] = gpus {
        part(Arc::new(GpuExecutor::with_pack(*one, Some(&pack)).unwrap())).unwrap()
    } else {
        Box::new(TpGroup::load(gpus, Some(&pack), part).unwrap())
    };
    assert_eq!(g.enable_batch(seats).unwrap(), seats);
    g
}

struct Run {
    /// per prompt: the last row's logits, then those of each forced step
    logits: Vec<Vec<Vec<f32>>>,
    /// per prompt: its greedy continuation
    greedy: Vec<Vec<u32>>,
}

fn top(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

/// Prompt logits and `steps` more, fed `forced` where given.
fn walk(g: &mut dyn Generator, prompts: &[Vec<u32>], steps: usize, forced: Option<&Run>) -> Run {
    let vocab = g.vocab();
    let (mut logits, mut greedy) = (Vec::new(), Vec::new());
    for (i, p) in prompts.iter().enumerate() {
        let mut rows = vec![g.forward_prefill(0, p).unwrap()];
        let mut ids = Vec::new();
        for s in 0..steps {
            let mine = top(rows.last().unwrap()) as u32;
            ids.push(mine);
            let feed = forced.map_or(mine, |f| f.greedy[i][s]);
            let r = g.forward_batch(&[feed], &[(p.len() + s) as u32]).unwrap();
            assert_eq!(r.len(), vocab);
            rows.push(r);
        }
        logits.push(rows);
        greedy.push(ids);
        g.reset();
    }
    Run { logits, greedy }
}

fn speed(g: &mut dyn Generator, prompt: &[u32], what: &str) {
    for n in [1usize, 4, 8] {
        let t0 = Instant::now();
        for s in 0..n {
            // a different first token a slot: no prefix to share
            let mut p = prompt.to_vec();
            p[0] = 1000 + s as u32;
            g.forward_prefill(s, &p).unwrap();
        }
        let pf = t0.elapsed().as_secs_f64();
        let mut toks = vec![100u32; n];
        let plans = vec![RowSample::Device(DevicePlan::Greedy); n];
        let mut lap = Instant::now();
        let (warm, steps) = (30, 200);
        for s in 0..warm + steps {
            if s == warm {
                lap = Instant::now();
            }
            let pos = vec![(prompt.len() + s) as u32; n];
            let r = g.forward_batch_sampled(&toks, &pos, &plans).unwrap();
            toks.copy_from_slice(&r.ids[..n]);
        }
        let ms = lap.elapsed().as_secs_f64() * 1e3 / steps as f64;
        eprintln!(
            "[{what}] c{n}: decode {ms:.3} ms a step, {:.0} tok/s; prefill {} x {} at {:.0} tok/s",
            1e3 * n as f64 / ms,
            n,
            prompt.len(),
            (n * prompt.len()) as f64 / pf,
        );
        g.reset();
    }
}

/// `steps` tokens of slot 0 past `p`, drafted and verified two at a time, and
/// each round's draft with how much of it was taken.
fn speculate(g: &mut dyn Generator, p: &[u32], steps: usize) -> (Vec<u32>, Vec<(Vec<u32>, usize)>) {
    let first = top(&g.forward_prefill(0, p).unwrap()) as u32;
    let (mut hist, mut out) = (p.to_vec(), vec![first]);
    let mut rounds = Vec::new();
    while out.len() < steps {
        let pending = *out.last().unwrap();
        let pos = p.len() + out.len() - 1;
        hist.truncate(p.len());
        hist.extend_from_slice(&out[..out.len() - 1]);
        g.spec_ensure_warm(0, &hist, pos as u32).unwrap();
        let draft = g.spec_draft_batch(&[(0, pending)], 2).unwrap();
        let draft = draft.and_then(|d| d.into_iter().next()).unwrap_or_default();
        let mut toks = vec![pending];
        toks.extend(&draft);
        let picks = g
            .forward_spec_batch(&[(0, pos, toks.clone())])
            .unwrap()
            .unwrap();
        let mut n = 1;
        while n < toks.len() && picks[n - 1] == toks[n] {
            n += 1;
        }
        out.extend_from_slice(&picks[..n]);
        rounds.push((draft, n - 1));
    }
    out.truncate(steps);
    g.reset();
    (out, rounds)
}

/// Greedy speculation on the pair commits the tokens its plain ticks do: the
/// draft, the verify walk and what a rejection replays all cross the link.
#[test]
fn two_gpus_speculate_as_they_tick() {
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let mut g = load(&[0, 1], &dir);
    assert!(g.spec_capable(), "the checkpoint's own head attached");
    let steps = 96;
    let (mut rounds, mut drafted, mut taken) = (0, 0, 0);
    for t in TEXTS {
        let p = tok.encode(t).unwrap(); // once: repeated text drafts itself
        let plain = walk(&mut *g, std::slice::from_ref(&p), steps, None);
        let (out, each) = speculate(&mut *g, &p, steps);
        assert_eq!(out[..], plain.greedy[0][..steps]);
        rounds += each.len();
        drafted += each.iter().map(|(d, _)| d.len()).sum::<usize>();
        taken += each.iter().map(|(_, n)| n).sum::<usize>();
    }
    eprintln!("speculation: {rounds} rounds, {drafted} drafted, {taken} accepted");
    assert!(0 < taken && taken < drafted, "neither path may go untried");
}

/// Every sublayer on the pair, on the input one card's had: the split itself,
/// with nothing amplified. Prompt walks and the tick after each; the long
/// prompt reaches the sparse attention, at the attention layers alone.
#[test]
fn two_gpus_compute_each_layer_as_one_does() {
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let tmp = std::env::temp_dir().join(format!("qwen4exp-tp-{}", std::process::id()));
    set(
        "PADDOCK_Q38FN_DUMP_TAGS",
        Some("attn_bi,mix_out,mlp_bi,moe_out".as_ref()),
    );
    // every row of a sublayer's output on rank 0, which is who dumps
    set("PADDOCK_Q4X_HC_ROWS", Some("0".as_ref()));
    // a dump reads the tick back, which a captured one cannot
    set("PADDOCK_Q38FN_NO_GRAPH", Some("1".as_ref()));
    let cases = [
        ("short", 40, None),
        ("long", 2500, Some("3,7,11,15,19,23,27,31,35,39")),
    ];
    let at = |case: &str, who: &str| tmp.join(case).join(who);
    for (who, gpus) in [("one", &[0usize][..]), ("two", &[0, 1])] {
        let mut g = load(gpus, &dir);
        for (case, len, layers) in cases {
            set(
                "PADDOCK_Q38FN_DUMP_LAYERS",
                layers.map(|l: &str| l.as_ref()),
            );
            set(
                "PADDOCK_Q38FN_DUMP",
                Some(at(case, who).join("{n}").as_os_str()),
            );
            if who == "two" {
                set(
                    "PADDOCK_Q38FN_FEED",
                    Some(at(case, "one").join("{n}").as_os_str()),
                );
            }
            g.forward_prefill(0, &prompt(&tok, TEXTS[0], len)).unwrap();
            g.forward_batch(&[198], &[len as u32]).unwrap();
            g.reset();
        }
        drop(g);
        set("PADDOCK_Q38FN_DUMP", None);
        set("PADDOCK_Q38FN_FEED", None);
    }
    let mut worst = Vec::new();
    for (case, ..) in cases {
        for width in std::fs::read_dir(at(case, "one")).unwrap() {
            let width = width.unwrap().file_name();
            for tag in ["mix_out", "moe_out"] {
                let mut far = (0f64, 0);
                for li in 0..64 {
                    let name = format!("L{li}.{tag}.bin");
                    let read = |who: &str| -> Option<Vec<f32>> {
                        let b = std::fs::read(at(case, who).join(&width).join(&name)).ok()?;
                        let le = |c: &[u8; 4]| f32::from_le_bytes(*c);
                        Some(b.as_chunks::<4>().0.iter().map(le).collect())
                    };
                    let Some(u) = read("one") else { continue };
                    let d = off(&u, &read("two").expect("the pair dumped the layer too"));
                    if d >= far.0 {
                        far = (d, li);
                    }
                }
                let n = width.to_string_lossy();
                eprintln!("{case}, {n} rows, {tag}: {:.1e} at layer {}", far.0, far.1);
                let f16 = tag == "moe_out" && n != "1";
                let bound = if f16 { LAYER_OFF_F16 } else { LAYER_OFF };
                worst.push((format!("{case} {n} {tag}"), far.0, bound));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    for k in ["DUMP_LAYERS", "DUMP_TAGS", "NO_GRAPH"] {
        set(&format!("PADDOCK_Q38FN_{k}"), None);
    }
    set("PADDOCK_Q4X_HC_ROWS", None);
    assert!(worst.len() >= 8, "both walks of both prompts: {worst:?}");
    for (what, d, bound) in worst {
        assert!(d < bound, "{what}: {d:.1e}");
    }
}

/// A prompt walk that deals its hyper-connection state out by rows computes
/// what one that keeps it whole on both cards does: over exact wires the same
/// bits - the prompt's logits, alone or packed with others, the ticks after
/// it, and every draft of the head that reads the state the walk left.
#[test]
fn two_gpus_deal_the_state_out_bit_for_bit() {
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    // the state in f32: every part crosses exactly
    set("PADDOCK_Q4X_HC_F32", Some("1".as_ref()));
    let mut g = load(&[0, 1], &dir);
    set("PADDOCK_Q4X_HC_F32", None);
    let bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
        let row = |r: &Vec<f32>| r.iter().map(|v| v.to_bits()).collect();
        rows.iter().map(row).collect()
    };
    let mut both = |what: &str, run: &mut dyn FnMut(&mut dyn Generator) -> Seen| {
        let mut of = |rows: &str| {
            set("PADDOCK_Q4X_HC_ROWS", Some(rows.as_ref()));
            let r = run(&mut *g);
            set("PADDOCK_Q4X_HC_ROWS", None);
            r
        };
        let (whole, dealt) = (of("0"), of("2"));
        assert!(whole == dealt, "{what}: the bits moved");
        eprintln!("{what}: the same bits");
    };
    for (n, t) in [257, 1000, 3001, 5000].into_iter().zip(TEXTS) {
        let p = prompt(&tok, t, n);
        both(&format!("{n} rows and 4 ticks"), &mut |g| {
            let r = walk(g, std::slice::from_ref(&p), 4, None);
            (bits(&r.logits[0]), Vec::new())
        });
    }
    let pack: Vec<_> = [70, 401, 333]
        .into_iter()
        .zip(TEXTS)
        .enumerate()
        .map(|(s, (n, t))| (s, prompt(&tok, t, n)))
        .collect();
    both("three prompts in a walk", &mut |g| {
        let r = g.forward_prefill_batch(&pack).unwrap();
        g.reset();
        (bits(&r), Vec::new())
    });
    let mut p = prompt(&tok, TEXTS[1], 700);
    p.extend(tok.encode(TEXTS[2]).unwrap());
    both("the drafts behind a prompt", &mut |g| {
        let (out, rounds) = speculate(g, &p, 48);
        (vec![out], rounds)
    });
}

/// What a run answered, and what it drafted on the way.
type Seen = (Vec<Vec<u32>>, Vec<(Vec<u32>, usize)>);

/// The pair on its own: it answers, at every prompt length and batch.
#[test]
fn two_gpus_walk() {
    let Some((dir, _held)) = model() else { return };
    let mut two = load(&[0, 1], &dir);
    let vocab = two.vocab();
    for n in [1usize, 40, 300, 700, 2500] {
        let p: Vec<u32> = (0..n).map(|i| 1000 + (i as u32 * 37) % 5000).collect();
        let v = two.forward_prefill(0, &p).unwrap();
        assert!(
            v.len() == vocab && v.iter().all(|x| x.is_finite()),
            "{n} tokens"
        );
        two.reset();
    }
}

/// The checkpoint amplifies rounding: its 4-bit activations and top-k routing
/// turn a last-digit difference into other codes and other experts. So the
/// pair is held to what one card does when its own sublayer outputs are moved
/// as far as [`two_gpus_compute_each_layer_as_one_does`] finds the split's.
#[test]
fn two_gpus_answer_as_one_does() {
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let lens = [40usize, 300, 700, 2500];
    let prompts: Vec<_> = lens
        .iter()
        .zip(TEXTS)
        .map(|(&n, t)| prompt(&tok, t, n))
        .collect();

    // both of one card's walks uncaptured: a captured tick keeps its launches
    set("PADDOCK_Q38FN_NO_GRAPH", Some("1".as_ref()));
    let mut one = load(&[0], &dir);
    let a = walk(&mut *one, &prompts, 48, None);
    set("PADDOCK_Q4X_NUDGE", Some(LAYER_FOUND.as_ref()));
    let moved = walk(&mut *one, &prompts, 48, Some(&a));
    set("PADDOCK_Q4X_NUDGE", None);
    set("PADDOCK_Q38FN_NO_GRAPH", None);
    drop(one);

    let mut two = load(&[0, 1], &dir);
    let b = walk(&mut *two, &prompts, 48, Some(&a));
    let again = walk(&mut *two, &prompts, 48, Some(&a));
    // (squared distance, rows, rows of the same pick, largest margin overturned)
    let tally = |r: &Run| {
        let mut t = (0f64, 0usize, 0usize, 0f32);
        let rows = a.logits.iter().flatten().zip(r.logits.iter().flatten());
        for (u, v) in rows {
            let (i, j) = (top(u), top(v));
            t.0 += off(u, v).powi(2);
            t.1 += 1;
            t.2 += usize::from(i == j);
            t.3 = t.3.max(u[i] - u[j]);
        }
        t
    };
    let (own, pair) = (tally(&moved), tally(&b));
    let rms = |t: &(f64, usize, usize, f32)| (t.0 / t.1 as f64).sqrt();
    let agree = |t: &(f64, usize, usize, f32)| t.2 as f64 / t.1 as f64;
    for (what, t) in [("one card, nudged", &own), ("the pair against one", &pair)] {
        eprintln!(
            "{what}: rms distance {:.3}, top-1 {} of {}, largest margin overturned {:.2}",
            rms(t),
            t.2,
            t.1,
            t.3
        );
    }
    for (p, (x, y)) in b.logits.iter().zip(&again.logits).enumerate() {
        for (s, (u, v)) in x.iter().zip(y).enumerate() {
            let bits = |r: &[f32]| r.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert!(
                bits(u) == bits(v),
                "prompt {p} step {s}: a second run gave other bits"
            );
        }
    }
    assert!(
        rms(&pair) < 1.25 * rms(&own),
        "further off than one card from itself"
    );
    assert!(agree(&pair) > agree(&own) - 0.05, "picks differ more often");
}

/// Not a gate: decode and prompt speed on `QWEN4EXP_TP_SPEED=1|2` GPUs.
#[test]
fn speed_of() {
    let Ok(n) = std::env::var("QWEN4EXP_TP_SPEED") else {
        return;
    };
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let gpus: &[usize] = if n == "2" { &[0, 1] } else { &[0] };
    let mut g = load(gpus, &dir);
    speed(&mut *g, &prompt(&tok, TEXTS[0], 4096), &n);
    // short prompts, where a walk pays for its exchanges with the fewest rows
    for rows in [128, 256, 512, 1024] {
        let mut p = prompt(&tok, TEXTS[1], rows);
        let mut best = f64::MAX;
        for i in 0..24 {
            p[0] = 2000 + rows as u32 + i; // no prefix the cache has seen
            let t0 = Instant::now();
            g.forward_prefill(0, &p).unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
            g.reset();
        }
        eprintln!("[{n}] a prompt of {rows}: {best:.2} ms, decode apart");
    }
}

/// Not a gate: what admitting short prompts costs on `QWEN4EXP_TP_PROMPTS=1|2`
/// GPUs, in the queue's own walks: `QWEN4EXP_TP_SHAPES=<prompts>x<tokens>,..`.
#[test]
fn speed_of_prompts() {
    let Ok(cards) = std::env::var("QWEN4EXP_TP_PROMPTS") else {
        return;
    };
    let shapes = std::env::var("QWEN4EXP_TP_SHAPES").unwrap_or("1x128,3x128,8x128,1x1024".into());
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let gpus: &[usize] = if cards == "2" { &[0, 1] } else { &[0] };
    let mut g = load_seats(gpus, &dir, 32);
    g.spec_fuse_hint(true);
    let mut salt = 0;
    for shape in shapes.split(',') {
        let (n, rows) = shape.split_once('x').expect("prompts x tokens");
        let (n, rows): (usize, usize) = (n.parse().unwrap(), rows.parse().unwrap());
        let mut took = Vec::new();
        for _ in 0..16 {
            for slot in 0..n {
                let mut p = prompt(&tok, TEXTS[slot % TEXTS.len()], rows);
                salt += 1;
                p[0] = 2000 + salt; // no prefix the cache has seen
                g.prefill_begin(slot, p).unwrap();
            }
            let (t0, mut left) = (Instant::now(), n);
            while left > 0 {
                left -= g.forward_mixed(&[], 4096).unwrap().1.len();
            }
            took.push(t0.elapsed().as_secs_f64() * 1e3);
            g.reset();
        }
        took.sort_by(f64::total_cmp);
        eprintln!(
            "[{cards}] {n} prompts of {rows}: {:.2} ms (best {:.2})",
            took[took.len() / 2],
            took[0]
        );
    }
}

/// A forked tick runs planes on two streams at once. Whatever scratch two of
/// them share shows as tokens that change from run to run: Qwen4's batched
/// ticks did, at every width from 4 up, while the split bf16 planes added up
/// their parts in one buffer a card.
#[test]
fn a_batched_tick_repeats() {
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let mut g = load_seats(&[0], &dir, 32);
    // every stream's tokens over `steps` greedy ticks
    let mut walk = |n: usize, steps: usize| -> Vec<Vec<u32>> {
        let prompts: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                let ask = format!("Item {}: {}", i * 37 + 11, TEXTS[i % TEXTS.len()]);
                tok.encode(&ask).unwrap()
            })
            .collect();
        let mut out: Vec<Vec<u32>> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| vec![top(&g.forward_prefill(i, p).unwrap()) as u32])
            .collect();
        let plans = vec![RowSample::Device(DevicePlan::Greedy); n];
        for s in 0..steps {
            let last: Vec<u32> = out.iter().map(|o| o[s]).collect();
            let at: Vec<u32> = prompts.iter().map(|p| (p.len() + s) as u32).collect();
            let r = g.forward_batch_sampled(&last, &at, &plans).unwrap();
            for (o, &id) in out.iter_mut().zip(&r.ids) {
                o.push(id);
            }
        }
        g.reset();
        out
    };
    let mut changed = 0;
    for n in [4, 8, 16, 32] {
        let first = walk(n, 32);
        let again = walk(n, 32);
        let off = (0..n).filter(|&i| first[i] != again[i]).count();
        eprintln!("{n} streams: {off} changed between two runs of the same prompts");
        eprintln!("  the first: {:?}", tok.decode(&first[0], true));
        changed += off;
    }
    assert_eq!(changed, 0, "streams that changed");
}

/// What a speculative round costs against the ticks it stands in for, by live
/// streams and draft depth: `QWEN4EXP_TP_ROUNDS=<1|2 cards>`, the widths and
/// depths in `QWEN4EXP_TP_WIDTHS` / `QWEN4EXP_TP_DEPTHS` (`8,32` / `1,2,3`).
/// The streams read different text and take their own greedy tokens, so the
/// acceptance is the head's; what serving adds to a round is not in here.
#[test]
fn speed_of_rounds() {
    let Ok(cards) = std::env::var("QWEN4EXP_TP_ROUNDS") else {
        return;
    };
    let list = |k: &str, d: &str| -> Vec<usize> {
        let v = std::env::var(k).unwrap_or_else(|_| d.into());
        v.split(',').map(|x| x.parse().unwrap()).collect()
    };
    let widths = list("QWEN4EXP_TP_WIDTHS", "1,4,8,16,32");
    let depths = list("QWEN4EXP_TP_DEPTHS", "1");
    // tokens a prompt has at least: past 2048 a row's attention is sparse
    let long = list("QWEN4EXP_TP_LONG", "0")[0];
    let Some((dir, _held)) = model() else { return };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let gpus: &[usize] = if cards == "2" { &[0, 1] } else { &[0] };
    let mut g = load_seats(gpus, &dir, 32);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for n in widths {
        let prompts: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                let ask = format!("Item {}: {}", i * 37 + 11, TEXTS[i % TEXTS.len()]);
                let ask = tok.encode(&ask).unwrap();
                ask.iter()
                    .copied()
                    .cycle()
                    .take(long.max(ask.len()))
                    .collect()
            })
            .collect();
        let start = |g: &mut dyn Generator| -> (Vec<u32>, Vec<usize>) {
            let first = |(i, p): (usize, &Vec<u32>)| top(&g.forward_prefill(i, p).unwrap()) as u32;
            let next = prompts.iter().enumerate().map(first).collect();
            (next, prompts.iter().map(Vec::len).collect())
        };
        let (skip, count) = (8, 48);
        let (mut next, mut at) = start(&mut *g);
        g.spec_fuse_hint(false);
        let plans = vec![RowSample::Device(DevicePlan::Greedy); n];
        // the tokens' own hash: two passes over one width must agree
        let (mut tick, mut sum) = (0.0, 0xcbf2_9ce4_8422_2325u64);
        for s in 0..skip + count {
            let pos: Vec<u32> = at.iter().map(|&p| p as u32).collect();
            let t = Instant::now();
            let r = g.forward_batch_sampled(&next, &pos, &plans).unwrap();
            tick += if s < skip { 0.0 } else { ms(t) };
            next.copy_from_slice(&r.ids[..n]);
            at.iter_mut().for_each(|p| *p += 1);
            for &id in &next {
                sum = (sum ^ id as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
        g.reset();
        g.spec_fuse_hint(true);
        let tick = tick / count as f64;
        eprintln!(
            "[{cards}] c{n}: a tick {tick:.2} ms, {:.0} tok/s, tokens {sum:016x}",
            1e3 * n as f64 / tick
        );
        for &k in &depths {
            let (mut next, mut at) = start(&mut *g);
            let (mut draft, mut verify, mut taken, mut rows) = (0.0, 0.0, 0, 0);
            for s in 0..skip + count {
                let t = Instant::now();
                let ask: Vec<(usize, u32)> = next.iter().copied().enumerate().collect();
                for (i, &at) in at.iter().enumerate() {
                    g.spec_ensure_warm(i, &[], at as u32).unwrap();
                }
                let drafts = g.spec_draft_batch(&ask, k).unwrap().unwrap();
                let t_draft = ms(t);
                let chunk = |i: usize| [&[next[i]][..], &drafts[i]].concat();
                let reqs: Vec<_> = (0..n).map(|i| (i, at[i], chunk(i))).collect();
                let t = Instant::now();
                let picks = g.forward_spec_batch(&reqs).unwrap().unwrap();
                let t_verify = ms(t);
                let mut base = 0;
                for (i, (_, _, c)) in reqs.iter().enumerate() {
                    let mut m = 1;
                    while m < c.len() && picks[base + m - 1] == c[m] {
                        m += 1;
                    }
                    next[i] = picks[base + m - 1];
                    at[i] += m;
                    base += c.len();
                    if s >= skip {
                        taken += m;
                        rows += c.len();
                    }
                }
                if s >= skip {
                    draft += t_draft;
                    verify += t_verify;
                }
            }
            g.reset();
            let of = count as f64;
            let round = (draft + verify) / of;
            eprintln!(
                "[{cards}] c{n} depth {k}: draft {:.2} + verify {:.2} ms ({:.0} rows), {:.2} \
                 tokens a stream, {:.0} tok/s, {:.2}x the ticks",
                draft / of,
                verify / of,
                rows as f64 / of,
                taken as f64 / of / n as f64,
                taken as f64 / of / round * 1e3,
                taken as f64 / of / n as f64 * tick / round,
            );
        }
    }
}
