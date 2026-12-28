//! Qwen4-35B-A3B: a resumed read walks in pieces from its resume point
//! (`piece_bound`, gpu_model/qwen4exp/forward.rs).
//!
//! A conversation's next turn resumes at a cut inside its last walk. Read in
//! pieces from that row, a turn that fits a walk is ONE walk wherever it lies
//! (it used to split at the absolute multiple of the walk it crossed, a walk
//! of 16 rows and one of the rest), and a longer turn splits a walk's rows on
//! from its resume point. What has to hold through that is the prefix cache's
//! contract: an exact re-send repeats its first run's LAST walk alone, from
//! the resume point or from the checkpoint filed where the piece before it
//! ended, and lands on that run's logits bit for bit. Where the re-send
//! resumes is therefore where the first run's last walk began, which is what
//! this gate reads the pieces from.
//!
//! Three turns of one conversation, the walk capped at 1024 rows: a cold
//! prompt of one walk; a turn that crosses the walk's first multiple and
//! fits a walk; a turn longer than a walk. Then a cold prompt longer than a
//! walk, whose pieces are the absolute multiples. Both prefill paths: the
//! blocking walk (`prefill_slot`) and the served chunked one
//! (`prefill_begin` + riderless mixed ticks).
//!
//! Heavy: `QWEN4_FP8_DIR=<checkpoint dir>`.

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_tokenizer::GgufTokenizer;

/// The walk this gate splits at, whichever the checkpoint's own is.
const W: usize = 1024;

const TEXT_A: &str = "A lighthouse keeper's log from the winter of 1887 records the weather \
    four times a day, the ships that passed and the oil the lamp burned. Summarise what such \
    a log tells a historian about trade along that coast, and what it leaves out. ";

const TEXT_B: &str = "The recipe asks for rye flour, water, salt and a starter kept alive \
    for eleven years. Explain why the dough is folded rather than kneaded, and how the baker \
    knows from the crust alone that the loaf is done. ";

const TEXT_C: &str = "Two surveyors measured the same valley forty years apart and their \
    maps disagree by a hundred metres at the northern end. List the ways such a difference \
    can arise without either of them having made a mistake. ";

/// The first `n` tokens of `text` over and over.
fn stream(tok: &GgufTokenizer, text: &str, n: usize) -> Vec<u32> {
    let mut ids = tok.encode(&text.repeat(160)).expect("encode");
    assert!(ids.len() >= n, "{} tokens of {n}", ids.len());
    ids.truncate(n);
    ids
}

/// Where the last walk of a read of rows `from..to` begins: the pieces are a
/// walk's rows from the read's first row on, each ending on a KV page
/// boundary.
fn last_walk(from: usize, to: usize) -> usize {
    let mut a = from;
    loop {
        let b = (a + W) / 16 * 16;
        if b >= to {
            return a;
        }
        a = b;
    }
}

/// Reads `ids` into `slot` on one of the two prefill paths: the last row's
/// logits and the rows the read resumed past.
fn read(m: &mut Qwen4ExpGpu, chunked: bool, slot: usize, ids: &[u32]) -> (Vec<f32>, usize) {
    let logits = if chunked {
        m.prefill_begin(slot, ids.to_vec()).expect("prefill_begin");
        loop {
            let (_, fin) = m.forward_mixed(&[], 4 * W).expect("mixed tick");
            if let Some((_, l, _)) = fin.into_iter().find(|f| f.0 == slot) {
                break l;
            }
        }
    } else {
        m.prefill_slot(slot, ids).expect("prefill")
    };
    (logits, m.take_prefill_reused(slot))
}

#[test]
fn a_resumed_read_walks_in_pieces_from_its_resume_point() {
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
    let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2).expect("load checkpoint");
    m.cap_walk_rows(W).expect("cap");
    // one cold walk; across the walk's first multiple, inside a walk; longer
    // than a walk
    let turns = [W - 24, W + 586, 2 * W + 886];
    for (chunked, text) in [(false, TEXT_A), (true, TEXT_B)] {
        let path = if chunked { "chunked" } else { "blocking" };
        let ids = stream(&tok, text, turns[2]);
        let mut resumed = Vec::new();
        for (t, &n) in turns.iter().enumerate() {
            let p = &ids[..n];
            let (l, r) = read(&mut m, chunked, 0, p);
            let (lb, rb) = read(&mut m, chunked, 1, p);
            if t == 0 {
                assert_eq!(r, 0, "{path}: the first turn is cold");
            } else {
                assert!(
                    r < turns[t - 1] && r + 64 >= turns[t - 1],
                    "{path}: turn {} resumed at {r}, not at the end of the {} rows before it",
                    t + 1,
                    turns[t - 1]
                );
            }
            let want = last_walk(r, n);
            assert_eq!(
                rb,
                want,
                "{path}: turn {} read rows {r}..{n}; its re-send did not resume where the \
                 last of its walks began",
                t + 1
            );
            assert!(
                lb == l,
                "{path}: turn {}'s re-send does not land on its first run's logits",
                t + 1
            );
            resumed.push((r, rb));
        }
        // the middle turn crossed the walk's multiple inside one walk's rows
        let (r, rb) = resumed[1];
        assert!(r < W && turns[1] > W && turns[1] - r <= W);
        assert_eq!(rb, r, "{path}: a turn that fits a walk is one walk");
        println!(
            "{path}: turns of {turns:?} rows resumed at {:?}, their re-sends at {:?} - each \
             re-send its first run's last walk, bit for bit",
            resumed.iter().map(|x| x.0).collect::<Vec<_>>(),
            resumed.iter().map(|x| x.1).collect::<Vec<_>>()
        );
    }
    // a cold prompt's pieces are the absolute multiples
    let n = 2 * W + 300;
    let ids = stream(&tok, TEXT_C, n);
    for chunked in [false, true] {
        let path = if chunked { "chunked" } else { "blocking" };
        // the chunked path's prompt is its own: another first token
        let p = &ids[usize::from(chunked)..];
        let (l, r) = read(&mut m, chunked, 0, p);
        let (lb, rb) = read(&mut m, chunked, 1, p);
        assert_eq!(r, 0, "{path}: the long prompt is cold");
        assert_eq!(rb, 2 * W, "{path}: the cold prompt's re-send");
        assert!(lb == l, "{path}: the cold prompt's re-send, bit for bit");
        println!(
            "{path}: a cold prompt of {} rows re-sent from {rb}, bit for bit",
            p.len()
        );
    }
}
