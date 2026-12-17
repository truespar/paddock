//! The draft head's pass over several slots drafts what each slot's own pass
//! does (`mtp_draft_multi` against `mtp_draft`), in the dense classes whose
//! mixes leave the block's last combine to the head mixer's launch (B8 and
//! NVFP4 on GB10). After a round whose drafts were accepted, a slot's first
//! pass is a run of several rows, and the mix behind them must take every row
//! of every run, not one a slot. Two loads walk the same rounds: one drafts
//! for its four slots at once, the other slot by slot over the rows the first
//! one verified. A pass over several rows takes other kernels than one over a
//! single row, so a near tie can part a chain (12 of 240 did where this test
//! came in). One in five may: a mix that takes one row a slot parts two in
//! five. The load must say it serves the class asked for.
//!
//! Heavy: `QWEN4_FP8_DIR=<the NVFP4 checkpoint with its MTP head>`, on GB10. A
//! process reads the dense class once: `PADDOCK_Q38FN_DENSE` picks it, b8 where
//! it is unset.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use paddock_engine::generator::Generator;
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::qwen4exp::{Qwen4ExpGpu, dense_class_from_env};
use paddock_tokenizer::GgufTokenizer;

const TEXT: &str = "The Roman Empire was the post-Republican state of ancient Rome. It is \
    generally understood to mean the period and territory ruled by the Romans following \
    Octavian's assumption of sole rule under the Principate in 27 BC.";

const ASKS: [&str; 4] = [
    "Explain, step by step, how its provinces were governed and taxed.",
    "List its emperors of the first century in order.",
    "Write a short poem about its roads.",
    "Answer in Swedish: why did the western half fall?",
];

const ROUNDS: usize = 12;
const DEPTH: usize = 3;

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &x)| if x > b.1 { (i, x) } else { b },
        )
        .0 as u32
}

fn prefill_slot(m: &mut Qwen4ExpGpu, slot: usize, toks: Vec<u32>) -> Vec<f32> {
    m.prefill_begin(slot, toks).expect("prefill_begin");
    loop {
        let (_, fin) = m.forward_mixed(&[], 4096).expect("mixed tick");
        if let Some((_, l, _)) = fin.into_iter().find(|f| f.0 == slot) {
            return l;
        }
    }
}

/// A round's drafts, a chain a slot.
type Chains = Vec<Vec<u32>>;

/// Greedy rounds on every slot: each round's drafts, and how many the rounds
/// accepted before their last. The head drafts for all slots at once; or slot
/// by slot, over the rounds of such a walk (`behind`), whose drafts are
/// verified again: a chain that parts leaves the rounds behind it the same.
fn rounds(
    exec: &Arc<GpuExecutor>,
    dir: &std::path::Path,
    tok: &GgufTokenizer,
    behind: Option<&[Chains]>,
) -> (Vec<Chains>, usize) {
    let mut m = Qwen4ExpGpu::load_with_slots(exec, dir, 8192, ASKS.len()).expect("load checkpoint");
    m.attach_mtp_in_file().expect("attach the in-file MTP head");
    // the class the load serves is the one asked for, and says so
    assert_eq!(m.dense_class(), dense_class_from_env().label());
    let vocab = m.config().vocab;
    let mut pend: Vec<u32> = ASKS
        .iter()
        .enumerate()
        .map(|(s, ask)| {
            let p = tok.encode(&format!("{TEXT} {ask}")).expect("encode");
            argmax(&prefill_slot(&mut m, s, p))
        })
        .collect();
    let (mut all, mut accepted) = (Vec::with_capacity(ROUNDS), 0usize);
    for round in 0..ROUNDS {
        let pendings: Vec<(usize, u32)> = pend.iter().copied().enumerate().collect();
        let drafts: Chains = if behind.is_none() {
            m.spec_draft_batch(&pendings, DEPTH)
                .expect("draft")
                .expect("the head drafts")
        } else {
            pendings
                .iter()
                .map(|&p| {
                    m.spec_draft_batch(&[p], DEPTH)
                        .expect("draft")
                        .expect("the head drafts")
                        .remove(0)
                })
                .collect()
        };
        let reqs: Vec<(usize, usize, Vec<u32>)> = behind
            .map_or(&drafts, |walk| &walk[round])
            .iter()
            .enumerate()
            .map(|(s, d)| {
                let mut chunk = vec![pend[s]];
                chunk.extend(d.iter().copied());
                (s, m.slot_position(s), chunk)
            })
            .collect();
        let lv = m
            .forward_spec_verify(&reqs)
            .expect("verify round")
            .expect("the verify round declined");
        let mut off = 0usize;
        let mut commits = Vec::with_capacity(reqs.len());
        for (s, (_, _, chunk)) in reqs.iter().enumerate() {
            // a draft holds while it is the argmax of the row before it
            let mut a = 0usize;
            let next = loop {
                let row = &lv[(off + a) * vocab..(off + a + 1) * vocab];
                let best = argmax(row);
                if a + 1 < chunk.len() && chunk[a + 1] == best {
                    a += 1;
                } else {
                    break best;
                }
            };
            off += chunk.len();
            commits.push((a + 1) as u32);
            pend[s] = next;
            if round + 1 < ROUNDS {
                accepted += a;
            }
        }
        m.spec_commit(&commits).expect("commit");
        all.push(drafts);
    }
    (all, accepted)
}

#[test]
fn drafts_for_several_slots_are_each_slots_own() {
    if !common::heavy() {
        return;
    }
    let Some(dir) = std::env::var_os("QWEN4_FP8_DIR").map(std::path::PathBuf::from) else {
        common::missing("QWEN4_FP8_DIR");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if exec.compute_capability() != (12, 1) {
        common::not_on_this_device("the mixes that leave their combine to the head mixer (GB10's)");
        return;
    }
    if std::env::var_os("PADDOCK_Q38FN_DENSE").is_none() {
        // SAFETY: this file's one test sets it before its first load; the
        // engine reads it at load, on this thread
        unsafe { std::env::set_var("PADDOCK_Q38FN_DENSE", "b8") };
    }
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let (together, accepted) = rounds(&exec, &dir, &tok, None);
    exec.trim_mem_pool();
    let (alone, again) = rounds(&exec, &dir, &tok, Some(&together));
    assert!(
        accepted > 0,
        "no draft was accepted: no first pass had a run of several rows"
    );
    assert_eq!(
        accepted, again,
        "the second walk's rounds are not the first's"
    );
    let parted: Vec<(usize, usize, &Vec<u32>, &Vec<u32>)> = together
        .iter()
        .zip(&alone)
        .enumerate()
        .flat_map(|(r, (t, a))| {
            t.iter()
                .zip(a)
                .enumerate()
                .filter(|(_, (t, a))| t != a)
                .map(move |(s, (t, a))| (r, s, t, a))
        })
        .collect();
    let chains = ROUNDS * ASKS.len();
    eprintln!(
        "{chains} chains, {accepted} drafts accepted before the last round, {} chains parted \
         (round, slot, together, alone): {parted:?}",
        parted.len()
    );
    assert!(
        parted.len() <= chains / 5,
        "drafts for several slots parted from each slot's own in {} of {chains} chains",
        parted.len()
    );
}
