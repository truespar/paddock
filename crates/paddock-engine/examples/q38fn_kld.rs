//! KL divergence of one weight class against another on the same token
//! stream - the quality gate beside `q38fn_ppl` for a lossy class election
//! (dense planes, the output head, anything a load-time switch moves in the
//! prompt walk or the one-row decode tick).
//!
//! Two passes over one set of prompts:
//!
//! - the REFERENCE pass (`KLD_REF_OUT`) prefills each prompt and writes the
//!   model's own continuation, drawn from its nucleus at temperature 1,
//!   top-k 20, top-p 0.95 (what Qwen4 publishes in its
//!   `generation_config.json`) with a fixed seed, and beside every drawn
//!   token the `KLD_TOPK` most likely tokens with their log-probabilities;
//! - the CANDIDATE pass (`KLD_REF_IN`) prefills the same prompts, feeds the
//!   reference's tokens through the decode tick and compares its
//!   distribution with the recorded one at every position.
//!
//! The divergence is over the recorded tokens plus one bucket for all the
//! rest, so it is a lower bound of the full-vocabulary value; `rest=` is the
//! mass the reference left in that bucket, a position's mean. Run the
//! reference class against itself first: it must print zero, or the two runs
//! are not on one stream.
//!
//! The reference file binds itself to what it was made from: its header
//! holds the draws, the seed and a hash of every prompt's ids, and a footer
//! counts its records. The candidate pass refuses a file cut short, one made
//! from other prompts, and a prompt without records, rather than score a
//! part of them; `KLD_MAX_ITEMS` below the reference's count scores the
//! first prompts and says so.
//!
//! The prompts are one of:
//!
//! - `KLD_CORPUS=text`: a text file (wikitext-2-raw's wiki.test.raw, as
//!   `q38fn_ppl` takes it), read by the model's own tokenizer and cut into
//!   prompts of `KLD_PROMPT` tokens, one after another;
//! - `KLD_ITEMS=items.tsv`: prompts rendered elsewhere (a chat template, a
//!   recorded request), `name <tab> kind <tab> id id id ...` a line; `kind`
//!   groups the report.
//!
//! Usage:
//!   QWEN4EXP_DIR=... KLD_CORPUS=wiki.test.raw KLD_REF_OUT=ref.bin q38fn_kld
//!   QWEN4EXP_DIR=... KLD_CORPUS=wiki.test.raw KLD_REF_IN=ref.bin [KLD_CSV=pos.csv] q38fn_kld
//!   [KLD_PROMPT=1024] [KLD_MAX_ITEMS=n] [KLD_GEN=256] [KLD_TOPK=128] [KLD_SEED=1]
//!   [KLD_LABEL=name] [PADDOCK_PACK=...]
//!
//! Each pass runs the classes its load elects. `PADDOCK_Q38FN_DENSE=<class>`
//! (bf16, f16, dual, b8, nvfp4 ...; the runner's `dense_dtype` sets it) picks
//! the dense planes'. A pass's lines are labelled `dense-<class>`, or
//! `KLD_LABEL` for a pass that moves something else (the output head, the
//! experts).
//!
//! What this harness does not reach: a tick of several rows and a verify
//! walk, which run kernels of their own and write most of a served stream
//! once speculation is on; the GGUF lane (`q38fn_ppl`'s `QWEN4EXP_GGUF`); and
//! another checkpoint's sampling settings, which the reference pass does not
//! read.
// A development probe: it runs on a box its author is looking at, and a
// failure should stop it where it happened rather than be reported.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::sync::Arc;

use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_tokenizer::GgufTokenizer;

const MAGIC: &[u8; 4] = b"KLD2";
/// In a record's item word: the footer, which counts the records before it.
const END: u32 = u32::MAX;

struct Item {
    name: String,
    kind: String,
    ids: Vec<u32>,
}

/// `key` as a number, `default` where it is not set. A value that is no
/// number stops the run: the default in its place would score something
/// other than what was asked for.
fn env_usize(key: &str, default: usize) -> usize {
    match std::env::var(key) {
        Ok(s) => s
            .parse()
            .unwrap_or_else(|_| panic!("{key}={s:?} is no number")),
        Err(std::env::VarError::NotPresent) => default,
        Err(e) => panic!("{key}: {e}"),
    }
}

/// The prompts of `path`, the first `max` of them. A line that is not a
/// prompt stops the run: skipped, it would leave the report a prompt short.
fn read_items(path: &str, max: usize) -> Vec<Item> {
    let f = BufReader::new(std::fs::File::open(path).expect("KLD_ITEMS"));
    let mut out = Vec::new();
    for (no, line) in f.lines().enumerate() {
        let line = line.unwrap();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, '\t');
        let (Some(name), Some(kind), Some(ids)) = (parts.next(), parts.next(), parts.next()) else {
            panic!("{path}:{}: not `name <tab> kind <tab> ids`", no + 1);
        };
        let ids: Vec<u32> = ids
            .split(' ')
            .map(|t| {
                t.parse()
                    .unwrap_or_else(|_| panic!("{path}:{}: {t:?} is no token id", no + 1))
            })
            .collect();
        out.push(Item {
            name: name.to_owned(),
            kind: kind.to_owned(),
            ids,
        });
        if out.len() == max {
            break;
        }
    }
    out
}

/// The prompts of the text at `path`: the first `max` runs of `len` tokens,
/// as the tokenizer of the model at `dir` reads the text. What is left
/// after the last whole prompt is not scored.
fn corpus_items(path: &str, dir: &std::path::Path, len: usize, max: usize) -> Vec<Item> {
    assert!(len >= 1, "KLD_PROMPT=0 leaves nothing to prefill");
    let text = std::fs::read_to_string(path).expect("KLD_CORPUS");
    let tok = GgufTokenizer::from_hf_dir(dir).expect("tokenizer from QWEN4EXP_DIR");
    let ids = tok.encode(&text).expect("encode KLD_CORPUS");
    ids.chunks_exact(len)
        .take(max)
        .enumerate()
        .map(|(n, ids)| Item {
            name: format!("corpus-{n}"),
            kind: "corpus".to_owned(),
            ids: ids.to_vec(),
        })
        .collect()
}

/// A row's most likely token (the first of equals) and its log-sum-exp - in
/// f64, since a 248320-wide vocabulary loses bits to an f32 sum.
fn argmax_lse(logits: &[f32]) -> (u32, f64) {
    let (mut max, mut argmax) = (f32::NEG_INFINITY, 0u32);
    for (i, &v) in logits.iter().enumerate() {
        if v > max {
            (max, argmax) = (v, i as u32);
        }
    }
    let sum: f64 = logits.iter().map(|&v| ((v - max) as f64).exp()).sum();
    (argmax, max as f64 + sum.ln())
}

/// The `k` largest logits as (id, log-probability), most likely first.
fn top_logprobs(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let (_, lse) = argmax_lse(logits);
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    let k = k.min(idx.len());
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        logits[b as usize]
            .total_cmp(&logits[a as usize])
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx.sort_unstable_by(|&a, &b| {
        logits[b as usize]
            .total_cmp(&logits[a as usize])
            .then(a.cmp(&b))
    });
    idx.into_iter()
        .map(|i| (i, (logits[i as usize] as f64 - lse) as f32))
        .collect()
}

/// FNV-1a over a prompt's ids: what binds a reference's records to it.
fn ids_hash(ids: &[u32]) -> u64 {
    ids.iter()
        .flat_map(|t| t.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// A reference pass's file, read whole: the top-k a record holds, the draws
/// and the seed it was made with, and per prompt the drawn tokens, each with
/// the reference's top-k.
struct Reference {
    topk: usize,
    draws: usize,
    seed: u64,
    by_item: Vec<Vec<(u32, Vec<(u32, f32)>)>>,
}

fn read_word<const N: usize>(r: &mut impl Read, what: &str) -> [u8; N] {
    let mut b = [0u8; N];
    r.read_exact(&mut b)
        .unwrap_or_else(|e| panic!("the reference ends inside {what} ({e}): a pass cut short?"));
    b
}

/// The reference at `path` for `items`, which must be its prompts, in its
/// order (the first of them, under `KLD_MAX_ITEMS`).
fn read_reference(path: &std::ffi::OsStr, items: &[Item]) -> Reference {
    let mut rf = BufReader::new(std::fs::File::open(path).expect("KLD_REF_IN"));
    let magic = read_word::<4>(&mut rf, "the header");
    assert_eq!(
        &magic,
        MAGIC,
        "not a q38fn_kld reference of this version ({}): make it again",
        String::from_utf8_lossy(MAGIC)
    );
    let topk = u32::from_le_bytes(read_word(&mut rf, "the header")) as usize;
    let draws = u32::from_le_bytes(read_word(&mut rf, "the header")) as usize;
    let seed = u64::from_le_bytes(read_word(&mut rf, "the header"));
    let n_ref = u32::from_le_bytes(read_word(&mut rf, "the header")) as usize;
    assert!(topk >= 1, "a reference of top-{topk} records");
    assert!(
        items.len() <= n_ref,
        "{} prompts here, the reference was made from {n_ref}",
        items.len()
    );
    for n in 0..n_ref {
        let hash = u64::from_le_bytes(read_word(&mut rf, "the header"));
        if let Some(item) = items.get(n) {
            assert_eq!(
                ids_hash(&item.ids),
                hash,
                "prompt {n} ({}) is not the reference's: another text, items file or KLD_PROMPT?",
                item.name
            );
        }
    }
    if items.len() < n_ref {
        eprintln!(
            "scoring the first {} of the reference's {n_ref} prompts (KLD_MAX_ITEMS)",
            items.len()
        );
    }
    let mut by_item: Vec<Vec<(u32, Vec<(u32, f32)>)>> = vec![Vec::new(); items.len()];
    // every record: item, token, k ids, k log-probabilities
    let mut rec = vec![0u8; 4 + 8 * topk];
    let (mut records, mut last) = (0u64, 0usize);
    loop {
        let item = u32::from_le_bytes(read_word(&mut rf, "a record: no footer"));
        if item == END {
            let total = u64::from_le_bytes(read_word(&mut rf, "the footer"));
            assert_eq!(
                total, records,
                "the footer counts {total} records, the file holds {records}"
            );
            assert_eq!(
                rf.read(&mut [0u8; 1]).expect("KLD_REF_IN"),
                0,
                "bytes past the footer"
            );
            break;
        }
        let item = item as usize;
        assert!(
            item < n_ref && item >= last,
            "record {records} names prompt {item}, after prompt {last} of {n_ref}"
        );
        last = item;
        rf.read_exact(&mut rec)
            .unwrap_or_else(|e| panic!("the reference ends inside record {records} ({e})"));
        records += 1;
        let Some(steps) = by_item.get_mut(item) else {
            continue; // KLD_MAX_ITEMS below the reference's, said above
        };
        let word = |i: usize| u32::from_le_bytes(rec[4 * i..4 * i + 4].try_into().unwrap());
        let top = (0..topk)
            .map(|j| (word(1 + j), f32::from_bits(word(1 + topk + j))))
            .collect();
        steps.push((word(0), top));
        assert!(
            steps.len() <= draws,
            "prompt {item} holds more than its {draws} draws"
        );
    }
    for (n, steps) in by_item.iter().enumerate() {
        assert!(
            !steps.is_empty(),
            "no records for prompt {n} ({})",
            items[n].name
        );
    }
    Reference {
        topk,
        draws,
        seed,
        by_item,
    }
}

/// splitmix64, mapped to [0, 1).
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// The reference draws' top-k: a reference keeps at least these tokens.
const DRAW_K: usize = 20;
/// The reference draws' top-p.
const DRAW_P: f64 = 0.95;

/// One draw at temperature 1 from the nucleus of `top` (sorted,
/// log-probabilities) as the server cuts it (`sampler.rs`, `nucleus`): the
/// `DRAW_K` most likely tokens, their mass renormalised to one, cut where it
/// first reaches `DRAW_P`.
fn draw(top: &[(u32, f32)], state: &mut u64) -> u32 {
    let head = &top[..top.len().min(DRAW_K)];
    let head_mass: f64 = head.iter().map(|&(_, lp)| (lp as f64).exp()).sum();
    let p = |lp: f32| (lp as f64).exp() / head_mass;
    let mut keep = 0;
    let mut mass = 0.0f64;
    for &(_, lp) in head {
        mass += p(lp);
        keep += 1;
        if mass >= DRAW_P {
            break;
        }
    }
    let mut u = uniform(state) * mass;
    for &(id, lp) in &head[..keep] {
        u -= p(lp);
        if u <= 0.0 {
            return id;
        }
    }
    head[keep - 1].0
}

#[derive(Default)]
struct Stat {
    kld: Vec<f64>,
    top1: usize,
    dnll: f64,
    ref_nll: f64,
    /// The reference's mass outside its recorded tokens, summed.
    rest: f64,
}

impl Stat {
    fn line(&mut self, label: &str) -> String {
        let n = self.kld.len();
        if n == 0 {
            return format!("KLD[{label}] no positions");
        }
        self.kld.sort_unstable_by(|a, b| a.total_cmp(b));
        let q = |p: f64| self.kld[((n - 1) as f64 * p) as usize];
        format!(
            "KLD[{label}] positions={n} mean={:.5} median={:.5} p90={:.5} p99={:.4} max={:.3} \
             top1_agree={:.4} ppl_ratio={:.4} ref_nll={:.4} rest={:.5}",
            self.kld.iter().sum::<f64>() / n as f64,
            q(0.5),
            q(0.9),
            q(0.99),
            self.kld[n - 1],
            self.top1 as f64 / n as f64,
            (self.dnll / n as f64).exp(),
            self.ref_nll / n as f64,
            self.rest / n as f64,
        )
    }
}

fn main() {
    let dir = std::path::PathBuf::from(std::env::var("QWEN4EXP_DIR").expect("QWEN4EXP_DIR"));
    let pack = std::env::var_os("PADDOCK_PACK").map(std::path::PathBuf::from);
    let max_items = env_usize("KLD_MAX_ITEMS", usize::MAX);
    let items = match (std::env::var("KLD_CORPUS"), std::env::var("KLD_ITEMS")) {
        (Ok(text), Err(_)) => corpus_items(&text, &dir, env_usize("KLD_PROMPT", 1024), max_items),
        (Err(_), Ok(tsv)) => read_items(&tsv, max_items),
        _ => panic!("set exactly one of KLD_CORPUS (a text) and KLD_ITEMS (token ids)"),
    };
    let ref_out = std::env::var_os("KLD_REF_OUT");
    let ref_in = std::env::var_os("KLD_REF_IN");
    assert!(
        ref_out.is_some() != ref_in.is_some(),
        "set exactly one of KLD_REF_OUT (reference pass) and KLD_REF_IN (candidate pass)"
    );
    let longest = items.iter().map(|i| i.ids.len()).max().expect("no prompts");
    // the candidate reads its reference before the load: one that does not
    // fit these prompts fails here, and the draws it holds size the load
    let reference = ref_in.as_deref().map(|p| read_reference(p, &items));
    let (draws, topk, seed) = match &reference {
        // the candidate pass takes them from its reference: one set to
        // something else is a mistake, not a choice
        Some(r) => {
            let bound = [
                ("KLD_GEN", r.draws as u64),
                ("KLD_TOPK", r.topk as u64),
                ("KLD_SEED", r.seed),
            ];
            for (key, made) in bound {
                if let Ok(given) = std::env::var(key) {
                    assert_eq!(
                        given.parse().ok(),
                        Some(made),
                        "{key}={given}, but the reference was made with {made}"
                    );
                }
            }
            (r.draws, r.topk, r.seed)
        }
        None => (
            env_usize("KLD_GEN", 256),
            env_usize("KLD_TOPK", 128),
            env_usize("KLD_SEED", 1) as u64,
        ),
    };
    assert!(draws >= 1, "KLD_GEN=0 draws nothing to score");
    assert!(
        topk >= DRAW_K,
        "KLD_TOPK={topk}: the draws take the {DRAW_K} most likely tokens, a record keeps them all"
    );

    let exec = Arc::new(GpuExecutor::with_pack(0, pack.as_deref()).expect("executor"));
    let t0 = std::time::Instant::now();
    let mut m = Qwen4ExpGpu::load(&exec, &dir, longest + draws + 8).expect("load qwen4exp");
    eprintln!(
        "loaded in {:.1}s - dense class {}, {} items, longest prompt {longest}",
        t0.elapsed().as_secs_f32(),
        m.dense_class(),
        items.len()
    );
    let eos = m.config().eos_ids.clone();
    let label = std::env::var("KLD_LABEL").unwrap_or_else(|_| format!("dense-{}", m.dense_class()));

    if let Some(path) = ref_out {
        let mut f = BufWriter::new(std::fs::File::create(path).expect("KLD_REF_OUT"));
        f.write_all(MAGIC).unwrap();
        f.write_all(&(topk as u32).to_le_bytes()).unwrap();
        f.write_all(&(draws as u32).to_le_bytes()).unwrap();
        f.write_all(&seed.to_le_bytes()).unwrap();
        f.write_all(&(items.len() as u32).to_le_bytes()).unwrap();
        for item in &items {
            f.write_all(&ids_hash(&item.ids).to_le_bytes()).unwrap();
        }
        let mut total = 0usize;
        for (n, item) in items.iter().enumerate() {
            let t = std::time::Instant::now();
            let mut logits = m.prefill_slot(0, &item.ids).expect("prefill");
            let mut rng = seed ^ ((n as u64 + 1) << 32);
            let mut steps = 0usize;
            for s in 0..draws {
                let top = top_logprobs(&logits, topk);
                let tok = draw(&top, &mut rng);
                f.write_all(&(n as u32).to_le_bytes()).unwrap();
                f.write_all(&tok.to_le_bytes()).unwrap();
                for &(id, _) in &top {
                    f.write_all(&id.to_le_bytes()).unwrap();
                }
                for &(_, lp) in &top {
                    f.write_all(&lp.to_le_bytes()).unwrap();
                }
                steps += 1;
                if eos.contains(&tok) || s + 1 == draws {
                    break;
                }
                logits = m.decode_step(tok).expect("decode step");
            }
            total += steps;
            eprintln!(
                "ref {n:3} {:<44} prompt {:6} drew {steps:4} in {:.1}s",
                item.name,
                item.ids.len(),
                t.elapsed().as_secs_f32()
            );
        }
        f.write_all(&END.to_le_bytes()).unwrap();
        f.write_all(&(total as u64).to_le_bytes()).unwrap();
        f.flush().unwrap();
        println!(
            "REF[{label}] items={} positions={total} topk={topk} draws={draws} seed={seed}",
            items.len()
        );
        return;
    }

    eprintln!("reference: top-{topk} records, up to {draws} draws a prompt, seed {seed}");
    let by_item = reference.unwrap().by_item;
    let mut csv = std::env::var_os("KLD_CSV").map(|p| {
        let mut f = BufWriter::new(std::fs::File::create(p).expect("KLD_CSV"));
        writeln!(f, "item,step,token,kld,ref_lp,cand_lp,ref_top1,cand_top1").unwrap();
        f
    });
    let mut all = Stat::default();
    let mut kinds: BTreeMap<String, Stat> = BTreeMap::new();
    for (n, item) in items.iter().enumerate() {
        let t = std::time::Instant::now();
        let steps = &by_item[n];
        let mut logits = m.prefill_slot(0, &item.ids).expect("prefill");
        let mut item_kld = 0.0f64;
        for (s, (tok, top)) in steps.iter().enumerate() {
            let (argmax, lse) = argmax_lse(&logits);
            let (mut kld, mut p_in, mut q_in) = (0.0f64, 0.0f64, 0.0f64);
            let mut cand_tok_lp = f64::NEG_INFINITY;
            let mut ref_tok_lp = f64::NEG_INFINITY;
            for &(id, lp) in top {
                let lq = logits[id as usize] as f64 - lse;
                let p = (lp as f64).exp();
                kld += p * (lp as f64 - lq);
                p_in += p;
                q_in += lq.exp();
                if id == *tok {
                    cand_tok_lp = lq;
                    ref_tok_lp = lp as f64;
                }
            }
            let (p_out, q_out) = ((1.0 - p_in).max(1e-12), (1.0 - q_in).max(1e-12));
            kld += p_out * (p_out.ln() - q_out.ln());
            let kld = kld.max(0.0);
            let agree = argmax == top[0].0;
            for st in [&mut all, kinds.entry(item.kind.clone()).or_default()] {
                st.kld.push(kld);
                st.top1 += agree as usize;
                st.dnll += ref_tok_lp - cand_tok_lp;
                st.ref_nll -= ref_tok_lp;
                st.rest += 1.0 - p_in;
            }
            item_kld += kld;
            if let Some(f) = csv.as_mut() {
                writeln!(
                    f,
                    "{n},{s},{tok},{kld:.6},{ref_tok_lp:.5},{cand_tok_lp:.5},{},{argmax}",
                    top[0].0
                )
                .unwrap();
            }
            if s + 1 < steps.len() {
                logits = m.decode_step(*tok).expect("decode step");
            }
        }
        eprintln!(
            "cand {n:3} {:<44} prompt {:6} scored {:4} mean kld {:.5} in {:.1}s",
            item.name,
            item.ids.len(),
            steps.len(),
            item_kld / steps.len() as f64,
            t.elapsed().as_secs_f32()
        );
    }
    for (kind, st) in kinds.iter_mut() {
        println!("{}", st.line(&format!("{label} {kind}")));
    }
    println!("{}", all.line(&format!("{label} all")));
}
