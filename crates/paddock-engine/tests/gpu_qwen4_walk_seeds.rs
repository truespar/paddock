//! Qwen4-35B-A3B: every prompt of a packed walk seeds the draft head with its
//! own rows (`mtp_seed`, gpu_model/qwen4exp/forward/mtp.rs).
//!
//! The same prompt goes into two slots and walks in one packed walk. Each
//! slot then drafts alone, and the two must draft the same tokens. The walk's
//! second prompt was once seeded off the f32 plane, where the head's passes
//! for the first had left their own rows.
//!
//! Both prompts have to walk cold, so this binary turns the prefix cache off
//! for its one test: the switch is the whole process's.
//!
//! Heavy: `QWEN4_FP8_DIR=<checkpoint dir>` (its in-file MTP head).

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_tokenizer::GgufTokenizer;

const TEXT: &str = "The Roman Empire was the post-Republican state of ancient Rome. It is \
    generally understood to mean the period and territory ruled by the Romans following \
    Octavian's assumption of sole rule under the Principate in 27 BC. Explain, step by step, \
    how its provinces were governed and taxed.";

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
fn fp8_checkpoint_prompts_of_one_walk_seed_their_own_drafts() {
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
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let p: Vec<u32> = tok.encode(TEXT).expect("encode");
    // SAFETY: the binary's one test, and set before its load reads the
    // switch: both prompts then walk cold
    unsafe { std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1") };
    let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2).expect("load checkpoint");
    m.attach_mtp_in_file().expect("attach the in-file MTP head");
    m.prefill_begin(0, p.clone()).expect("prefill_begin");
    m.prefill_begin(1, p).expect("prefill_begin");
    let (_, fin) = m.forward_mixed(&[], 4096).expect("one walk");
    let row = |slot: usize| {
        fin.iter()
            .find(|f| f.0 == slot)
            .map(|f| f.1.clone())
            .expect("both prompts end in the one walk")
    };
    let (l0, l1) = (row(0), row(1));
    assert!(l0 == l1, "the walk's two rows of one prompt differ");
    let pending = argmax(&l0);
    let mut draft = |slot: usize| {
        m.spec_draft_batch(&[(slot, pending)], 3)
            .expect("draft")
            .expect("a head")
            .remove(0)
    };
    let (d0, d1) = (draft(0), draft(1));
    assert_eq!(d0, d1, "the walk's second prompt drafts off other rows");
    assert_eq!(d0.len(), 3, "the head drafted {d0:?}");
}
