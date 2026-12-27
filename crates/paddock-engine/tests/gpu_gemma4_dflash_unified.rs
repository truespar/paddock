//! A prompt walked beside a stream, under a DFlash drafter: Muse Glimmer 1.5's
//! NVFP4 checkpoint with its own assistant. A stream whose rows are sampled on
//! the host, as a request's with tools are, shares its plain tick with the
//! prompt (`forward_unified_sampled`), and the rows of that tick belong in the
//! drafter's feature ring like any other walk's.
//!
//! A prompt here repeats one line. What follows it is certain, and the
//! drafter, which sees nothing of a prompt but the ring, must draft just that.
//! Two more prompts are longer than the ring can record at once: what their
//! ticks leave behind must not reach the next one, which is the stream's alone,
//! with `spec_fuse_hint` on or off.
//!
//! Heavy (30B, 4 slots): PADDOCK_HEAVY_TESTS=1, --release. `MUSE_NVFP4_DIR`
//! names the checkpoint's folder, `MUSE_DFLASH_DIR` the assistant's.

mod common;

use paddock_engine::generator::{FinishSample, Generator, RowSample};
use paddock_engine::gpu_model::gemma4::GpuGemma4;
use paddock_models::muse_view::open_nvfp4;
use paddock_tokenizer::GgufTokenizer;

/// The prompts: a line, and how many times.
const SHORT: (&str, usize) = ("The quick brown fox jumps over the lazy dog.\n", 100);
const LONG: (&str, usize) = ("Pack my box with five dozen big liquor jugs.\n", 240);
const UNREAD: (&str, usize) = ("How vexingly quick daft zebras jump!\n", 270);

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b as u32
}

/// The stream in slot 0: its pending token and that token's position.
struct Stream(u32, usize);

impl Stream {
    /// A plain tick of the stream alone.
    fn alone(&mut self, m: &mut GpuGemma4) {
        let step = m
            .forward_batch_sampled(&[self.0], &[self.1 as u32], &[RowSample::Host])
            .expect("a tick of one row");
        *self = Stream(argmax(&step.host_rows[0].1), self.1 + 1);
    }

    /// `prompt` into slot 1, in the stream's ticks. Its first token.
    fn beside(&mut self, m: &mut GpuGemma4, prompt: &[u32]) -> u32 {
        m.prefill_begin(1, prompt.to_vec()).expect("queue");
        loop {
            let row = (0, self.0, self.1 as u32);
            let (step, done) = m
                .forward_unified_sampled(&[row], 8191, &[RowSample::Host], &[])
                .expect("the tick of a stream and a prompt");
            *self = Stream(argmax(&step.host_rows[0].1), self.1 + 1);
            if let Some((_, FinishSample::Logits(row), _)) = done.first() {
                return argmax(row);
            }
        }
    }
}

/// Both slots are warm, and the drafter goes on with the prompt's line.
fn assert_fed(m: &mut GpuGemma4, stream: &Stream, prompt: &[u32], lines: usize, first: u32) {
    for (slot, at) in [(0, stream.1), (1, prompt.len())] {
        assert!(
            m.spec_ensure_warm(slot, &[], (at - 1) as u32)
                .expect("warm probe"),
            "slot {slot} is cold at {at}"
        );
    }
    let depth = m.spec_fixed_draft_depth().expect("a fixed draft depth");
    let line = &prompt[prompt.len() - prompt.len() / lines..];
    let next: Vec<u32> = line.iter().cycle().copied().take(1 + depth).collect();
    assert_eq!(first, next[0], "the line does not start again");
    let drafts = m
        .spec_draft_batch(&[(1, first)], depth)
        .expect("draft")
        .expect("a warm slot is drafted for");
    assert_eq!(drafts[0], next[1..], "the ring does not hold the prompt");
}

#[test]
fn a_prompt_beside_a_stream_feeds_the_drafter() {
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
    let [text, short, long, unread] = [("Once upon a time there was", 1), SHORT, LONG, UNREAD]
        .map(|(line, times)| tok.encode(&line.repeat(times)).expect("encode"));

    // the stream alone, long enough for its tick to be a captured graph
    let rows = m
        .forward_prefill_batch(&[(0, text.clone())])
        .expect("prefill");
    let mut stream = Stream(argmax(&rows[0]), text.len());
    for _ in 0..4 {
        stream.alone(&mut m);
    }

    let first = stream.beside(&mut m, &short);
    assert_fed(&mut m, &stream, &short, SHORT.1, first);

    for (prompt, hint) in [(&long, true), (&unread, false)] {
        assert!((2200..3600).contains(&prompt.len()), "{}", prompt.len());
        m.spec_fuse_hint(hint);
        stream.beside(&mut m, prompt);
        stream.alone(&mut m);
    }
}
