//! Qwen4 on its checkpoint lane: the decode lane
//! (gpu_model/qwen4exp/forward/lane.rs) must not move a bit. Three loads walk
//! one workload. Slots 1 and 2 decode a prompt each while slot 0's long
//! prompt prefills in spans, and slot 3 - slot 1's prompt and a question, so
//! it resumes off slot 1's published prefix - is admitted right after the
//! first span starts. The lane load launches the spans that no round has
//! launched for it (`unified_span_launch`), admits slot 3 and ticks slots 1
//! and 2 beside them (on the lane) until their walk is done, then finishes it.
//! The interleaved load walks each span as the mixed tick without decode rows
//! and then ticks as many times as the lane load ticked beside it - about the
//! lane's schedule with the lane idle. The after load ticks only once the
//! prompts are in. The ticks
//! take four faces in turn: `forward_batch`, `forward_batch_sampled` with
//! host rows and with greedy device plans, and a greedy speculative round
//! (`spec_draft_batch` one deep, `forward_spec_verify`, `spec_commit`) - so
//! a flight carries the drafter's head passes, verify walks and commits on
//! the lane as well, and a span may land and the next one start while a
//! round walks (`unified_span_live`). Then slots 1 and 2 take another turn,
//! which resumes off a checkpoint that their replies filed, some beside a
//! span taking its own, and slot 3 reads a picture, whose tower runs as its
//! span is launched. Every tick's logits (ids for the device rows, every
//! verify row for a round), both prompts' last logits, the lone ticks that
//! follow them and the resumed prompts' last logits must match bit for bit
//! across the three. So must the rounds that start beside a prompt in spans
//! short enough to end within them (`short_spans`). On the lane load a tick of
//! each face must have gone beside a span and left one in flight, and a round
//! must have launched one of the short spans. Behind all that the lane load
//! gives up a prompt while a span walks it (`give_up`), and seven slots read a
//! prompt each and take plain ticks until the drafter is further behind them
//! than the lane's planes hold rows: the round that follows, beside a span on
//! the lane load, must draft for all of them (`behind`).
//!
//! The long prompt is in spans of 1,024 rows there. Once more, as far as the
//! lone ticks, slot 0 reads one that is little more than one walk of 8,192
//! rows, the widest span there is beside a lane.
//!
//! Bisection switches: `QWEN4_LANE_NO_ADMIT=1` (no slot 3) and
//! `QWEN4_LANE_NO_MTP=1` (no MTP head).
//!
//! Heavy: `QWEN4_FP8_DIR=<the NVFP4 checkpoint's dir>` (no other expert path
//! has a lane). GB10 only, the one board that builds the lane: elsewhere the
//! gate says so and skips, as it does over a load the lane is not built for
//! (`lane_load`).

mod common;

use std::sync::Arc;

use paddock_engine::generator::{FinishSample, Generator, MmAdmit, RowSample};
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_engine::sampler::DevicePlan;
use paddock_engine::service::MmChunk;
use paddock_tokenizer::GgufTokenizer;

const TEXT: &str = "The Roman Empire was the post-Republican state of ancient Rome. It is \
    generally understood to mean the period and territory ruled by the Romans following \
    Octavian's assumption of sole rule under the Principate in 27 BC. Explain, step by step, \
    how its provinces were governed and taxed.";

const SLOTS: usize = 8;
/// prompt rows a span takes
const BUDGET: usize = 1024;
/// slots 1 and 2's ticks
const TICKS: usize = 48;
/// slot 0's and then slot 3's lone ticks once their prompts are in
const AFTER: usize = 6;
/// slot 0's prompt in short spans: their rows, how many, and the rounds of
/// slots 1 and 2 that start beside them
const SHORT: usize = 128;
const SPANS: usize = 8;
const ROUNDS: usize = 64;

/// Slot 0's prompt, in repeats of `TEXT`, the rows of its spans, and the
/// context that holds it.
#[derive(Clone, Copy)]
struct Long {
    repeats: usize,
    span: usize,
    ctx: usize,
}
const IN_SPANS: Long = Long {
    repeats: 100,
    span: BUDGET,
    ctx: 8192,
};
const IN_A_WALK: Long = Long {
    repeats: 180,
    span: 8192,
    ctx: 16384,
};

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sched {
    Lane,
    Interleave,
    After,
}

fn on(var: &str) -> bool {
    std::env::var(var).is_ok_and(|v| v == "1")
}

/// Whether `m` is a load the lane is built for on GB10 (`lane_on`): Qwen4 on
/// NVFP4 experts, not in the f16 dense class, the development switch not off.
/// Another load is not this gate's, and it says so.
fn lane_load(m: &Qwen4ExpGpu) -> bool {
    let off = std::env::var("PADDOCK_Q4X_LANE").as_deref() == Ok("0");
    let ok = m.config().qwen4 && m.nvf4_experts() && m.dense_class() != "f16" && !off;
    if !ok {
        common::not_for_this_load(
            "the decode lane (Qwen4, NVFP4 experts, not the f16 dense class)",
        );
    }
    ok
}

#[derive(Default)]
struct Walked {
    /// ticks after each span (lane: from a launch here to the finish, beside
    /// the spans that the rounds between them launched as well)
    per_span: Vec<usize>,
    /// slots 1 and 2's rows, per tick
    ticks: Vec<Vec<Vec<f32>>>,
    /// where slot 0's cursor stood in its long prompt, a span further each time
    cursor: Vec<usize>,
    /// slot 0's and slot 3's last prompt logits
    a: Vec<f32>,
    d: Vec<f32>,
    /// slot 0's, then slot 3's lone ticks
    after: Vec<Vec<f32>>,
    /// slots 1 and 2's replies, the token they would feed next included
    text: [Vec<u32>; 2],
    /// their next turns: the rows the prefix cache had, the last logits
    resumed: Vec<(usize, Vec<f32>)>,
    /// the rounds that go beside slot 0's short spans, and behind them the
    /// last logits of its prompt
    short: Vec<Vec<f32>>,
    /// the last logits of slot 3's prompt with a picture
    picture: Vec<f32>,
    /// what the round that found the drafter behind picked each slot's next
    /// token from
    behind: Vec<Vec<f32>>,
    /// the spans launched from here, of the long prompts and of the one in
    /// short spans: all of them without a lane, while the lane load's rounds
    /// launch some themselves
    launched: [usize; 2],
    /// the ticks that went beside a long span and left one in flight, by face
    /// (`tick`): one that waits the span out leaves none
    beside: [usize; 4],
    /// the rounds that went beside a short one
    beside_short: usize,
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &x)| if x > b.1 { (i, x) } else { b },
        )
        .0 as u32
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Face `i` of the tick on the `live` rows (slot, token, position), the
/// other slots holes: per live row, in `live` order, what it carries (its
/// logits; a device row's id alone; a round's verify rows) and the tokens
/// behind the one it fed, the last of them the next to feed. The faces take
/// turns: the plain tick, the sampled tick with host rows, with greedy
/// device plans, and a greedy speculative round (the head's drafts one deep,
/// verified with the logits out, each slot keeping its accepted run).
fn tick(m: &mut Qwen4ExpGpu, i: usize, live: &[(usize, u32, u32)]) -> Vec<(Vec<f32>, Vec<u32>)> {
    let v = m.vocab();
    let (mut toks, mut pos) = (vec![0u32; SLOTS], vec![0u32; SLOTS]);
    for &(s, t, p) in live {
        toks[s] = t;
        pos[s] = p;
    }
    let plan = |row: RowSample| -> Vec<RowSample> {
        (0..SLOTS)
            .map(|s| {
                if live.iter().any(|r| r.0 == s) {
                    row
                } else {
                    RowSample::Hole
                }
            })
            .collect()
    };
    let one = |l: Vec<f32>| {
        let next = argmax(&l);
        (l, vec![next])
    };
    match i % 4 {
        0 => {
            let l = m.forward_batch(&toks, &pos).expect("tick");
            live.iter()
                .map(|&(s, _, _)| one(l[s * v..(s + 1) * v].to_vec()))
                .collect()
        }
        1 => {
            let st = m
                .forward_batch_sampled(&toks, &pos, &plan(RowSample::Host))
                .expect("host-row tick");
            live.iter()
                .map(|&(s, _, _)| {
                    let r = st.host_rows.iter().find(|r| r.0 == s).expect("host row");
                    one(r.1.clone())
                })
                .collect()
        }
        2 => {
            let st = m
                .forward_batch_sampled(&toks, &pos, &plan(RowSample::Device(DevicePlan::Greedy)))
                .expect("device-row tick");
            live.iter()
                .map(|&(s, _, _)| (vec![st.ids[s] as f32], vec![st.ids[s]]))
                .collect()
        }
        _ => {
            let pend: Vec<(usize, u32)> = live.iter().map(|&(s, t, _)| (s, t)).collect();
            let drafts = m
                .spec_draft_batch(&pend, 1)
                .expect("draft")
                .unwrap_or_else(|| vec![Vec::new(); pend.len()]);
            let reqs: Vec<(usize, usize, Vec<u32>)> = live
                .iter()
                .zip(&drafts)
                .map(|(&(s, t, p), d)| {
                    let mut chunk = vec![t];
                    chunk.extend(d);
                    (s, p as usize, chunk)
                })
                .collect();
            // (every second round: a row's best, and then the row)
            let lv = if i % 8 == 7 {
                by_heads(m, &reqs, i % 16 == 15)
            } else {
                m.forward_spec_verify(&reqs)
                    .expect("verify round")
                    .expect("the verify round declined")
            };
            let (mut off, mut out, mut commits) = (0, Vec::new(), Vec::new());
            for (_, _, chunk) in &reqs {
                let rows = &lv[off * v..(off + chunk.len()) * v];
                let row = |r: usize| &rows[r * v..(r + 1) * v];
                let mut a = 0;
                while a + 1 < chunk.len() && argmax(row(a)) == chunk[a + 1] {
                    a += 1;
                }
                let mut took = chunk[1..=a].to_vec();
                took.push(argmax(row(a)));
                commits.push(took.len() as u32);
                out.push((rows.to_vec(), took));
                off += chunk.len();
            }
            m.spec_commit(&commits).expect("commit");
            out
        }
    }
}

/// A round's verify rows, asked for one by one behind their best tokens
/// (`forward_spec_verify_heads`), whose logits must be the rows' own.
fn by_heads(m: &mut Qwen4ExpGpu, reqs: &[(usize, usize, Vec<u32>)], far: bool) -> Vec<f32> {
    // as far as top-k 20 and top-p 0.95 reach at temperature 1; or `far` past
    // what the head's copy has over its floor or reads for a row: such a round
    // makes its logits after all
    let reach = vec![if far { 29.0 } else { 400f32.ln() }; reqs.len()];
    let mut heads = Vec::new();
    let open = m.forward_spec_verify_heads(reqs, &reach, &mut heads);
    assert!(open.expect("verify round"), "the verify round declined");
    let rows: usize = reqs.iter().map(|r| r.2.len()).sum();
    let (mut out, mut row) = (Vec::new(), Vec::new());
    for (r, head) in heads.chunks_exact(heads.len() / rows).enumerate() {
        m.spec_verify_row(r, &mut row).expect("a row, whole");
        let best = head
            .iter()
            .fold(head[0], |b, &h| if h.1 > b.1 { h } else { b });
        assert_eq!(
            row[best.0 as usize],
            row[argmax(&row) as usize],
            "row {r}'s best"
        );
        for &(id, l) in head.iter().filter(|h| h.1.is_finite()) {
            assert_eq!(
                row[id as usize].to_bits(),
                l.to_bits(),
                "row {r}, token {id}"
            );
        }
        out.extend_from_slice(&row);
    }
    out
}

/// Note where slot 0's cursor stands, if it has moved: a span that lands within
/// a round moves it there.
fn look(m: &Qwen4ExpGpu, w: &mut Walked) {
    let long = m.prefill_queue().into_iter().find(|q| q.0 == 0);
    if let Some((_, at, _)) = long
        && w.cursor.last() != Some(&at)
    {
        w.cursor.push(at);
    }
}

/// Slots 1 and 2's next tick.
fn step(m: &mut Qwen4ExpGpu, w: &mut Walked, live: &mut [(usize, u32, u32)]) {
    let rows = tick(m, w.ticks.len(), live);
    w.beside[w.ticks.len() % 4] += usize::from(m.unified_span_live());
    look(m, w);
    for ((r, text), (_, took)) in live.iter_mut().zip(&mut w.text).zip(&rows) {
        *r = fed(*r, took);
        text.extend(took);
    }
    w.ticks.push(rows.into_iter().map(|r| r.0).collect());
}

/// The row a slot feeds after `took`.
fn fed((slot, _, pos): (usize, u32, u32), took: &[u32]) -> (usize, u32, u32) {
    (
        slot,
        *took.last().expect("a token"),
        pos + took.len() as u32,
    )
}

/// Prefill `toks` into `slot` through mixed ticks: the logits after the last.
fn prefill_slot(m: &mut Qwen4ExpGpu, slot: usize, toks: Vec<u32>) -> Vec<f32> {
    m.prefill_begin(slot, toks).expect("prefill_begin");
    for _ in 0..64 {
        let (_, fin) = m.forward_mixed(&[], 4096).expect("mixed tick");
        if let Some((_, l, _)) = fin.into_iter().find(|f| f.0 == slot) {
            return l;
        }
    }
    panic!("slot {slot}'s prompt never finished")
}

/// The `live` slots' `i`th round: their verify rows.
fn round(m: &mut Qwen4ExpGpu, i: usize, live: &mut [(usize, u32, u32)]) -> Vec<f32> {
    let rows = tick(m, 4 * i + 3, live);
    let mut out = Vec::new();
    for (r, (l, took)) in live.iter_mut().zip(rows) {
        *r = fed(*r, &took);
        out.extend(l);
    }
    out
}

/// Slot 0 reads `prompt`, SPANS spans of SHORT rows, and the `live` slots take
/// ROUNDS rounds: from beside the spans on, or once the prompt is in. A span
/// this short ends while a round walks, which lands it and launches the next
/// one itself. Where it ends between two rounds the next of them does: a round
/// more goes before the span is finished from here. Into `w` go the rounds'
/// rows and then the prompt's last logits, the spans launched from here, and
/// the rounds that went beside one.
fn short_spans(
    m: &mut Qwen4ExpGpu,
    w: &mut Walked,
    live: &mut [(usize, u32, u32)],
    prompt: Vec<u32>,
    beside: bool,
) {
    let (mut last, mut launched) = (None, 0);
    m.prefill_begin(0, prompt).expect("admit slot 0");
    while last.is_none() {
        assert!(launched < SPANS, "slot 0's prompt never finished");
        if !beside {
            let (_, mut fins) = m.forward_mixed(&[], SHORT).expect("mixed tick");
            launched += 1;
            last = fins.pop().map(|f| f.1);
            continue;
        }
        if !m.unified_span_live() {
            assert!(m.unified_span_launch(SHORT, &[]).expect("launch"));
            launched += 1;
        }
        let mut over = false;
        while !over && w.short.len() < ROUNDS {
            let ended = m.unified_span_done();
            w.short.push(round(m, w.short.len(), live));
            over = ended && m.unified_span_done();
            w.beside_short += usize::from(m.unified_span_live() && !over);
        }
        last = match m.unified_span_finish().expect("finish").pop() {
            Some((0, FinishSample::Logits(l), _)) => Some(l),
            None => None,
            _ => panic!("another prompt, or a sampled one"),
        };
    }
    assert!(beside || launched == SPANS, "{launched} spans of {SHORT}");
    while w.short.len() < ROUNDS {
        w.short.push(round(m, w.short.len(), live));
    }
    w.short.extend(last);
    w.launched[1] = launched;
}

/// Slot 3 reads a picture that no tower has seen: the last logits of its
/// prompt, which takes one span, with rounds beside it or alone.
fn picture(
    m: &mut Qwen4ExpGpu,
    live: &mut [(usize, u32, u32)],
    ask: [Vec<u32>; 2],
    beside: bool,
) -> Vec<f32> {
    let (w, h) = (896, 672);
    let rgb = (0..w * h * 3).map(|i| (i * i / 7 + i / w) as u8).collect();
    let [lead, question] = ask.map(MmChunk::Text);
    let chunks = vec![lead, MmChunk::Image { rgb, w, h }, question];
    let admitted = m.prefill_begin_multimodal(vec![(3, chunks)]);
    assert!(matches!(admitted[0].1, MmAdmit::Queued));
    if !beside {
        let (_, mut fins) = m.forward_mixed(&[], BUDGET).expect("mixed tick");
        return fins.remove(0).1;
    }
    assert!(m.unified_span_launch(BUDGET, &[]).expect("launch"));
    while !m.unified_span_done() {
        round(m, 0, live);
    }
    match m.unified_span_finish().expect("finish").remove(0) {
        (3, FinishSample::Logits(l), _) => l,
        _ => panic!("another prompt, or a sampled one"),
    }
}

/// Slot 0's `prompt` is given up while its first span is in flight, which
/// holds the slot. With rounds beside it the span ends, as like as not while
/// one of them walks: no other is launched for the prompt, and the slot lets
/// go of it.
fn give_up(m: &mut Qwen4ExpGpu, live: &mut [(usize, u32, u32)], prompt: Vec<u32>) {
    let n = prompt.len();
    m.prefill_begin(0, prompt).expect("admit slot 0");
    assert!(m.unified_span_launch(BUDGET, &[]).expect("launch"));
    assert!(!m.prefill_abort(0), "a span in flight holds its slot");
    while !m.unified_span_done() {
        round(m, 0, live);
    }
    assert!(m.unified_span_finish().expect("finish").is_empty());
    assert_eq!(
        m.prefill_queue(),
        [(0, BUDGET, n - BUDGET)],
        "one span of it"
    );
    assert!(m.prefill_abort(0) && m.prefill_queue().is_empty());
}

/// The drafter falls behind: every slot but 0 reads a prompt of `asks` and
/// takes plain ticks, whose rows wait for a head pass. The round after them
/// has more of those than the lane's planes hold rows, so that some slots
/// draft together and the rest alone, and walks beside `span`, a prompt for
/// slot 0, where there is one. Every slot must get its draft. The logits of
/// each one's first row.
fn behind(m: &mut Qwen4ExpGpu, asks: Vec<Vec<u32>>, span: Option<Vec<u32>>) -> Vec<Vec<f32>> {
    // one row waits from the prompt and one more from each tick; a tick that
    // finds eight has the head take all but the newest. So 13 ticks leave
    // seven a slot, 49 in all, and the planes hold 32
    const PLAIN: usize = 13;
    let mut live = Vec::new();
    for (slot, ask) in (1..).zip(asks) {
        let n = ask.len() as u32;
        live.push((slot, argmax(&prefill_slot(m, slot, ask)), n));
    }
    for _ in 0..PLAIN {
        let rows = tick(m, 0, &live);
        for (r, (_, took)) in live.iter_mut().zip(&rows) {
            *r = fed(*r, took);
        }
    }
    let beside = span.is_some();
    if let Some(prompt) = span {
        m.prefill_begin(0, prompt).expect("admit slot 0");
        assert!(m.unified_span_launch(BUDGET, &[]).expect("launch"));
    }
    let v = m.vocab();
    let rows = tick(m, 3, &live);
    if beside {
        assert!(m.unified_span_live(), "the round waited the span out");
        let fins = m.unified_span_finish().expect("finish");
        assert!(matches!(fins[..], [(0, FinishSample::Logits(_), _)]));
    }
    assert!(
        on("QWEN4_LANE_NO_MTP") || rows.iter().all(|(l, _)| l.len() == 2 * v),
        "a slot went without a draft"
    );
    rows.into_iter().map(|(l, _)| l[..v].to_vec()).collect()
}

fn walk(
    exec: &Arc<GpuExecutor>,
    dir: &std::path::Path,
    tok: &GgufTokenizer,
    sched: Sched,
    plan: &[usize],
    long: Long,
) -> Option<Walked> {
    let mut m = Qwen4ExpGpu::load_with_slots(exec, dir, long.ctx, SLOTS).expect("load checkpoint");
    if !lane_load(&m) {
        return None;
    }
    if !on("QWEN4_LANE_NO_MTP") {
        m.attach_mtp_in_file().expect("attach the in-file MTP head");
        // (`by_heads` cannot tell a head read off the copy from one off the row)
        let class = m.dense_class();
        let copied =
            matches!(class, "b8" | "nvfp4") && std::env::var_os("PADDOCK_Q4X_HEAD_PICK").is_none();
        assert_eq!(m.head_copied(), copied, "the copy of a head in {class}");
    }
    m.attach_vision_hf(dir).expect("the checkpoint's tower");
    assert!(
        m.supports_span_lane(),
        "the load built no decode lane, though it is one the lane is built for"
    );
    // (three loads that all fell back would agree; none of the layers does with
    // the KV pools in fp8, the default)
    let off = m.layers_off_halves();
    assert!(
        off.is_empty(),
        "layers whose prompt walks fell back: {off:?}"
    );
    let enc = |s: &str| tok.encode(s).expect("encode");
    let b = enc(&TEXT.repeat(12));
    let c = enc(&format!(
        "Write a short poem about the sea. {}",
        TEXT.repeat(3)
    ));
    let a = enc(&TEXT.repeat(long.repeats));
    assert!(a.len() > long.span, "a prompt of {} tokens", a.len());
    let mut d = b.clone();
    d.extend(enc("\n\nNow answer the same in Swedish, in one sentence."));
    let admit = !on("QWEN4_LANE_NO_ADMIT");
    let mut w = Walked::default();
    let lb = prefill_slot(&mut m, 1, b.clone());
    let lc = prefill_slot(&mut m, 2, c.clone());
    let mut live = [
        (1, argmax(&lb), b.len() as u32),
        (2, argmax(&lc), c.len() as u32),
    ];
    w.text = live.map(|r| vec![r.1]);
    m.prefill_begin(0, a.clone()).expect("admit slot 0");
    look(&m, &mut w);
    let mut admitted = !admit;
    while w.a.is_empty() || (admit && w.d.is_empty()) {
        let before = w.ticks.len();
        let fins: Vec<(usize, Vec<f32>)> = if sched == Sched::Lane {
            if !m.unified_span_live() {
                w.launched[0] += 1;
                assert!(
                    m.unified_span_launch(long.span, &[]).expect("launch"),
                    "nothing to launch"
                );
            }
            if !admitted {
                m.prefill_begin(3, d.clone())
                    .expect("admit slot 3 beside the span");
                assert!(m.unified_span_live(), "the admission waited the span out");
                admitted = true;
            }
            while !m.unified_span_done() && w.ticks.len() < TICKS {
                step(&mut m, &mut w, &mut live);
            }
            m.unified_span_finish()
                .expect("finish")
                .into_iter()
                .map(|(s, f, _)| match f {
                    FinishSample::Logits(l) => (s, l),
                    _ => panic!("slot {s} finished sampled; the span had no plans"),
                })
                .collect()
        } else {
            let (_, fins) = m.forward_mixed(&[], long.span).expect("mixed tick");
            if !admitted {
                m.prefill_begin(3, d.clone()).expect("admit slot 3");
                admitted = true;
            }
            w.launched[0] += 1;
            if sched == Sched::Interleave {
                let k = plan.get(w.per_span.len()).copied().unwrap_or(0);
                for _ in 0..k {
                    if w.ticks.len() < TICKS {
                        step(&mut m, &mut w, &mut live);
                    }
                }
            }
            fins.into_iter().map(|(s, l, _)| (s, l)).collect()
        };
        look(&m, &mut w);
        w.per_span.push(w.ticks.len() - before);
        for (s, l) in fins {
            match s {
                0 => w.a = l,
                3 => w.d = l,
                _ => panic!("slot {s} finished a prompt it never had"),
            }
        }
        assert!(w.per_span.len() < 64, "the prompts never finished");
    }
    let first = w.cursor.get(1).map(|at| at - w.cursor[0]);
    assert_eq!(first, Some(long.span), "the rows of slot 0's first span");
    assert!(
        !admit || m.take_prefill_reused(3) > 0,
        "slot 3's prompt did not resume off slot 1's"
    );
    while w.ticks.len() < TICKS {
        step(&mut m, &mut w, &mut live);
    }
    let lone: Vec<(usize, Vec<f32>, usize)> = if admit {
        vec![(0, w.a.clone(), a.len()), (3, w.d.clone(), d.len())]
    } else {
        vec![(0, w.a.clone(), a.len())]
    };
    for (s, l, n) in lone {
        let mut row = (s, argmax(&l), n as u32);
        for i in 0..AFTER {
            let (out, took) = tick(&mut m, i, &[row]).remove(0);
            row = fed(row, &took);
            w.after.push(out);
        }
    }
    if long.span > BUDGET {
        return Some(w); // (what follows does not hang on a span's width)
    }
    for (i, prompt) in [&b, &c].into_iter().enumerate() {
        let mut turn = prompt.clone();
        turn.extend(&w.text[i]);
        turn.extend(enc("\n\nNow the same in one sentence."));
        let n = turn.len() as u32;
        let l = prefill_slot(&mut m, i + 1, turn);
        live[i] = (i + 1, argmax(&l), n);
        w.resumed.push((m.take_prefill_reused(i + 1), l));
    }
    // (from another first token on, each time slot 0 reads of its prompt
    // again: nothing of it is in the prefix cache then)
    let short = a[1..1 + SPANS * SHORT].to_vec();
    short_spans(&mut m, &mut w, &mut live, short, sched == Sched::Lane);
    let ask = ["Look at this picture.", " Describe it."].map(enc);
    w.picture = picture(&mut m, &mut live, ask, sched == Sched::Lane);
    if sched == Sched::Lane {
        give_up(&mut m, &mut live, a[2..].to_vec());
    }
    let asks = (1..SLOTS).map(|i| enc(&format!("{i}. {TEXT}"))).collect();
    let span = (sched == Sched::Lane).then(|| a[3..3 + BUDGET].to_vec());
    w.behind = behind(&mut m, asks, span);
    for (i, n) in [b.len(), c.len()].into_iter().enumerate() {
        let (slot, at) = (i + 1, w.resumed[i].0);
        assert!(at > n, "slot {slot} resumed at {at}, before its reply: {n}");
    }
    Some(w)
}

/// Where two loads part: the ticks, the prompts' last logits, the lone ticks.
fn parted(x: &Walked, y: &Walked) -> Vec<String> {
    let mut out = Vec::new();
    let ticks: Vec<usize> = (0..TICKS)
        .filter(|&i| {
            x.ticks[i].len() != y.ticks[i].len()
                || x.ticks[i]
                    .iter()
                    .zip(&y.ticks[i])
                    .any(|(p, q)| bits(p) != bits(q))
        })
        .collect();
    if !ticks.is_empty() {
        out.push(format!("ticks {ticks:?}"));
    }
    if bits(&x.a) != bits(&y.a) {
        out.push("slot 0's prompt".into());
    }
    if bits(&x.d) != bits(&y.d) {
        out.push("slot 3's prompt".into());
    }
    let short: Vec<usize> = (0..x.short.len().max(y.short.len()))
        .filter(|&i| x.short.get(i).map(|l| bits(l)) != y.short.get(i).map(|l| bits(l)))
        .collect();
    if !short.is_empty() {
        out.push(format!(
            "rounds beside short spans {short:?} ({ROUNDS}: slot 0's prompt)"
        ));
    }
    if bits(&x.picture) != bits(&y.picture) {
        out.push("the picture".into());
    }
    let all = |w: &Walked| w.behind.iter().map(|l| bits(l)).collect::<Vec<_>>();
    if all(x) != all(y) {
        out.push("the round behind plain ticks".into());
    }
    let after: Vec<usize> = (0..x.after.len().min(y.after.len()))
        .filter(|&i| bits(&x.after[i]) != bits(&y.after[i]))
        .collect();
    if !after.is_empty() {
        out.push(format!("lone ticks {after:?}"));
    }
    for (i, (p, q)) in x.resumed.iter().zip(&y.resumed).enumerate() {
        if p.0 != q.0 || bits(&p.1) != bits(&q.1) {
            let (s, p, q) = (i + 1, p.0, q.0);
            out.push(format!("slot {s}'s next turn (resumed at {p} and {q})"));
        }
    }
    out
}

#[test]
fn lane_ticks_beside_a_span_are_the_serial_ticks() {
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
        common::not_on_this_device("the decode lane (built on GB10 alone, lane_on)");
        return;
    }
    // a reply's checkpoint at every page: more of them beside a span
    // SAFETY: this file's one test sets it before its first load; the engine
    // reads it at load, on this thread
    unsafe { std::env::set_var("PADDOCK_Q4X_REPLY_CKPT_PAGES", "1") };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    for long in [IN_SPANS, IN_A_WALK] {
        if !same_three_ways(&exec, &dir, &tok, long) {
            return;
        }
        exec.trim_mem_pool();
    }
}

/// The three loads over `long`, bit for bit; false where the load is not the
/// gate's.
fn same_three_ways(
    exec: &Arc<GpuExecutor>,
    dir: &std::path::Path,
    tok: &GgufTokenizer,
    long: Long,
) -> bool {
    let Some(lane) = walk(exec, dir, tok, Sched::Lane, &[], long) else {
        return false;
    };
    exec.trim_mem_pool();
    let inter = walk(exec, dir, tok, Sched::Interleave, &lane.per_span, long)
        .expect("the load the first walk took");
    exec.trim_mem_pool();
    let after =
        walk(exec, dir, tok, Sched::After, &[], long).expect("the load the first walk took");
    let turned = [0, 1].map(|i| inter.launched[i].saturating_sub(lane.launched[i]));
    eprintln!(
        "lane, spans of {} rows: {} spans, {} launched within a round, {:?} of {TICKS} ticks \
         beside one, by face, per launch from here {:?} (interleaved {:?})",
        long.span, inter.launched[0], turned[0], lane.beside, lane.per_span, inter.per_span,
    );
    if long.span == BUDGET {
        eprintln!(
            "lane: {} short spans, {} launched within a round, {} of {ROUNDS} rounds beside one; \
             next turns resumed at {:?}",
            inter.launched[1],
            turned[1],
            lane.beside_short,
            lane.resumed.iter().map(|r| r.0).collect::<Vec<_>>()
        );
    }
    let li = parted(&lane, &inter);
    let ia = parted(&inter, &after);
    let verdict = |p: &[String]| match p {
        [] => "bit for bit".to_string(),
        _ => p.join(", "),
    };
    eprintln!("lane vs interleaved: {}", verdict(&li));
    eprintln!("interleaved vs after: {}", verdict(&ia));
    assert!(
        li.is_empty(),
        "the lane parted from its serial twin: {li:?}"
    );
    assert!(
        ia.is_empty(),
        "the ticks moved with the prompts' walks: {ia:?}"
    );
    assert!(
        lane.beside.iter().all(|&n| n > 0),
        "a face of the tick went untested beside a span: {:?}",
        lane.beside
    );
    assert!(
        turned[1] > 0 || long.span > BUDGET,
        "no span was launched within a round: that went untested"
    );
    true
}
