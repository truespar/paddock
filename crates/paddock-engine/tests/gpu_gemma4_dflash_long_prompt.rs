//! A long prompt beside a stream, under a DFlash drafter: Muse Glimmer 1.5's
//! NVFP4 checkpoint with its own assistant. A prompt can fit the scheduler's
//! budget for a tick, but not, beside the stream's rows, the buffers that take
//! a tick's features to the drafter's ring. It has to span ticks then, or both
//! slots go without drafts for a window's worth of tokens.
//!
//! A prompt repeats one line. What follows it is certain, and the drafter,
//! which sees nothing of a prompt but the ring, must draft just that.
//!
//! Heavy (30B, 4 slots): PADDOCK_HEAVY_TESTS=1, --release. `MUSE_NVFP4_DIR`
//! names the checkpoint's folder, `MUSE_DFLASH_DIR` the assistant's.

mod common;

use paddock_engine::generator::{FinishSample, Generator};
use paddock_engine::gpu_model::gemma4::GpuGemma4;
use paddock_engine::sampler::DevicePlan;
use paddock_models::muse_view::open_nvfp4;
use paddock_tokenizer::GgufTokenizer;

/// The prompts: a slot, a line, the tokens it is repeated to, and the ticks
/// they take. With 4 slots the buffers hold 2,180 rows (`tick_row_cap`): the
/// first prompt and a round's 16 rows just fill them.
const PROMPTS: [(usize, &str, usize, usize); 3] = [
    (1, "Pack my box with five dozen big liquor jugs.\n", 2164, 1),
    (2, "How vexingly quick daft zebras jump!\n", 2165, 2),
    (3, "The quick brown fox jumps over the lazy dog.\n", 2400, 2),
];

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b as u32
}

/// `slot`, about to go on at position `at` with `pending`, is warm; its drafts.
fn drafts(m: &mut GpuGemma4, slot: usize, pending: u32, at: usize) -> Vec<u32> {
    assert!(
        m.spec_ensure_warm(slot, &[], (at - 1) as u32)
            .expect("warm probe"),
        "slot {slot} is cold at {at}"
    );
    let depth = m.spec_fixed_draft_depth().expect("a fixed draft depth");
    m.spec_draft_batch(&[(slot, pending)], depth)
        .expect("draft")
        .expect("a warm slot is drafted for")
        .remove(0)
}

#[test]
fn a_long_prompt_beside_a_stream_leaves_both_warm() {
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
    let text = tok.encode("Once upon a time there was").expect("encode");
    let rows = m
        .forward_prefill_batch(&[(0, text.clone())])
        .expect("prefill");
    let (mut pending, mut at) = (argmax(&rows[0]), text.len());

    for (slot, line, tokens, ticks) in PROMPTS {
        let text = tok.encode(&line.repeat(tokens / 4)).expect("encode");
        let (prompt, next) = text.split_at(tokens);
        m.prefill_begin(slot, prompt.to_vec()).expect("queue");
        let mut walked = 0;
        let first = loop {
            walked += 1;
            let mut chunk = vec![pending];
            chunk.extend(drafts(&mut m, 0, pending, at));
            let plans = vec![DevicePlan::Greedy; chunk.len()];
            let (picks, done) = m
                .forward_mixed_spec_plans(&[(0, at, chunk.clone())], 8191, &plans, &[])
                .expect("the tick of a round and a prompt");
            let picks = picks.expect("the round is taken");
            let taken = chunk[1..].iter().zip(&picks).take_while(|(d, p)| d == p);
            let taken = taken.count();
            (pending, at) = (picks[taken], at + taken + 1);
            if let Some((_, FinishSample::Logits(row), _)) = done.first() {
                break argmax(row);
            }
        };
        drafts(&mut m, 0, pending, at);
        assert_eq!(walked, ticks, "ticks for a prompt of {tokens}");
        assert_eq!(first, next[0], "the line does not go on");
        let drafted = drafts(&mut m, slot, first, tokens);
        assert_eq!(
            drafted,
            next[1..=drafted.len()],
            "the ring does not hold the prompt of {tokens}"
        );
    }
}
