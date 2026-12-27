//! The host-sampled speculative round under a DFlash drafter: Muse Glimmer
//! 1.5's NVFP4 checkpoint with its own assistant. A request with tools rides
//! this round (its grammar samples every verify row on the host), and the
//! drafter's feature ring may take in only the rows the round commits, which
//! it learns from `spec_commit`.
//!
//! Two prompts, and a pair of slots for each. One pair of streams is verified
//! by the device-sampled round, its twin by the host-sampled one: the two walk
//! the same rows and commit the same ones, so in every round the twins draft
//! the same block, pick the same tokens and stay warm. The prompts accept
//! different counts, so one commit carries spans of different lengths; every
//! third round leaves one request undrafted, as a cold slot's is.
//!
//! Heavy (30B, 4 slots): PADDOCK_HEAVY_TESTS=1, --release. `MUSE_NVFP4_DIR`
//! names the checkpoint's folder, `MUSE_DFLASH_DIR` the assistant's.

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::gemma4::GpuGemma4;
use paddock_models::muse_view::open_nvfp4;
use paddock_tokenizer::GgufTokenizer;

const PROMPTS: [&str; 2] = [
    "The Roman Empire was the post-Republican state of ancient Rome. It is generally \
     understood to mean the period and territory ruled by the Romans following Octavian's \
     assumption of sole rule under the Principate in 27 BC. Its provinces were governed and",
    "The numbers from one to one hundred, in words, one on each line:\none\ntwo\nthree\nfour\n\
     five\nsix\nseven\neight\nnine\nten\neleven\ntwelve\nthirteen\nfourteen\n",
];
/// The slots of the two prompts, by the round that verifies them.
const DEVICE: [usize; 2] = [0, 1];
const HOST: [usize; 2] = [2, 3];
const ROUNDS: usize = 30;

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b as u32
}

#[test]
fn host_sampled_rounds_feed_the_drafter() {
    if !common::heavy() {
        return;
    }
    let Some(dir) = common::model_dir("MUSE_NVFP4_DIR", &["Muse-Glimmer-1.5-30B-NVFP4"]) else {
        return;
    };
    let Some(assistant) =
        common::model_dir("MUSE_DFLASH_DIR", &["Muse-Glimmer-1.5-30B-NVFP4-assistant"])
    else {
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let map = open_nvfp4(&dir).expect("open the checkpoint");
    let mut m = GpuGemma4::load(exec, &map, 4096).expect("load");
    m.attach_dflash(&assistant).expect("attach the assistant");
    assert_eq!(Generator::enable_batch(&mut m, 4).expect("enable_batch"), 4);
    let vocab = m.vocab();
    let depth = m.spec_fixed_draft_depth().expect("a fixed draft depth");

    let ids = PROMPTS.map(|text| tok.encode(text).expect("encode"));
    // each prompt by itself, so that a slot and its twin start from the same walk
    let [device, host] = [DEVICE, HOST].map(|slots| {
        [0, 1].map(|i| {
            let rows = m
                .forward_prefill_batch(&[(slots[i], ids[i].clone())])
                .expect("prefill");
            argmax(&rows[0])
        })
    });
    assert_eq!(device, host, "the twins start apart");
    let (mut pending, mut pos) = (device, [ids[0].len(), ids[1].len()]);
    // the scheduler's word on plain ticks: a round's rows are read all the same
    m.spec_fuse_hint(false);

    let (mut drafted, mut accepted) = (0usize, 0usize);
    for round in 0..ROUNDS {
        for (i, &at) in pos.iter().enumerate() {
            for slot in [DEVICE[i], HOST[i]] {
                assert!(
                    m.spec_ensure_warm(slot, &[], (at - 1) as u32)
                        .expect("warm probe"),
                    "round {round}: slot {slot} is cold at {at}"
                );
            }
        }
        let ask: Vec<(usize, u32)> = (0..4)
            .map(|q| ([DEVICE, HOST][q / 2][q % 2], pending[q % 2]))
            .collect();
        let drafts = m
            .spec_draft_batch(&ask, depth)
            .expect("draft")
            .expect("warm slots are drafted for");
        assert_eq!(
            drafts[..2],
            drafts[2..],
            "round {round}: the twins' rings hold different rows"
        );
        let mut chunks: [Vec<u32>; 2] = [vec![pending[0]], vec![pending[1]]];
        for (i, c) in chunks.iter_mut().enumerate() {
            if round % 3 != 2 || i != round / 3 % 2 {
                c.extend(&drafts[i]);
            }
        }
        let reqs = |slots: [usize; 2]| -> Vec<(usize, usize, Vec<u32>)> {
            (0..2)
                .map(|i| (slots[i], pos[i], chunks[i].clone()))
                .collect()
        };
        // what a round's picks commit: a chunk's pending token and the drafts
        // up to the first that its pick is not
        let committed = |picks: &[u32]| -> Vec<u32> {
            let mut base = 0usize;
            chunks
                .iter()
                .map(|c| {
                    let rows = &picks[base..base + c.len()];
                    base += c.len();
                    let taken = c[1..].iter().zip(rows).take_while(|(d, p)| d == p);
                    taken.count() as u32 + 1
                })
                .collect()
        };
        // the twins take turns in front: the second walks the same rows, so a
        // round that took no features of its own would find the right ones
        let mut picks = [Vec::new(), Vec::new()];
        for twin in [round % 2, 1 - round % 2] {
            if twin == 0 {
                picks[0] = m
                    .forward_spec_batch(&reqs(DEVICE))
                    .expect("device-sampled round")
                    .expect("the device-sampled round is taken");
            } else {
                let rows = m
                    .forward_spec_verify(&reqs(HOST))
                    .expect("host-sampled round")
                    .expect("the host-sampled round is taken");
                picks[1] = rows.chunks(vocab).map(argmax).collect();
                m.spec_commit(&committed(&picks[1])).expect("commit");
            }
        }
        assert_eq!(
            picks[0], picks[1],
            "round {round}: the two rounds pick apart"
        );

        let mut base = 0usize;
        for (i, c) in committed(&picks[0]).into_iter().enumerate() {
            pending[i] = picks[0][base + c as usize - 1];
            pos[i] += c as usize;
            base += chunks[i].len();
            drafted += chunks[i].len() - 1;
            accepted += c as usize - 1;
        }
    }
    eprintln!("{ROUNDS} rounds of two: {accepted} of {drafted} drafts taken in either pair");
    // both kinds of row went by, taken into the ring and kept out of it; and
    // what is in it is what walked, for a ring of anything else drafts badly
    assert!(accepted * 5 > drafted && accepted < drafted);
}
