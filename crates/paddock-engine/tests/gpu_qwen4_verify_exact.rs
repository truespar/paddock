//! Qwen4-35B-A3B Q8_0 GGUF: a speculative verify row must carry the decode
//! tick's logits bit for bit - the lane's contract that a spec stream IS the
//! greedy stream. One slot walks the plain stream on batch-1 decode ticks; then
//! `slots` other slots walk the same prompt through draft + verify rounds and
//! every verify row is compared with the tick's logits at its position (rows
//! past the first rejected draft are not the plain stream's context and are
//! skipped). Three widths: 1 slot at depth 3 (2..4-row walks), 8 slots at
//! depth 1 (16-row walks - the decode-band arms) and 32 at depth 1 (64-row
//! walks - the widest round the serve runs). Where a width takes the batched
//! tick's kernels (`Qwen4ExpGpu::verify_wide`) its rows are held to that tick
//! instead (`wide_gate`).
//!
//! A width can also verify COPY chunks (`slots:depth:copies:len`): the serve
//! lengthens a copying slot's chunk with the tokens that followed the same
//! text before (service/copy_draft.rs), up to 8 rows beside the head's 2 or 3.
//! The first `copies` slots verify the plain stream's own next `len` tokens,
//! one of them made wrong at a position that moves round to round (or none),
//! so the rounds accept every run length from 0 to `len`, and the rollbacks
//! behind each partial accept meet the rounds and the tick that follow; the
//! other slots draft with the head as the serve does. The checkpoint's leg
//! runs three such widths by default (1:3:1:7, 4:2:1:7 and 8:1:2:7): on the
//! NVFP4 checkpoint the serve elects copies (`spec_copy_drafts`). The cost leg
//! (ignored, as a measurement is: `-- --ignored` runs it) times
//! device-sampled rounds by their rows - the price a copy chunk pays.
//!
//! The picture leg walks a prompt carrying a synthetic picture the same way: a
//! picture slot's rows sit at multimodal rope positions and its head passes
//! splice the picture's embeddings; at one slot it also interleaves k=0
//! anchor ticks with the rounds, as the serve's controller does.
//!
//! Switches (all optional): `QWEN4_VERIFY_LONG=0|1` one prompt length,
//! `QWEN4_VERIFY_WIDTHS=slots:depth[:copies:len],..`, `QWEN4_VERIFY_N=<tokens>` (picture
//! leg), `QWEN4_VERIFY_PIC_LONG=1` a page-sized picture past QSA's window,
//! `QWEN4_VERIFY_PIC_ADMIT=1` the service's batched admission.
//!
//! Heavy: `QWEN4_GGUF=<first shard of the Q8_0 file>` (its own MTP block);
//! the picture leg also `QWEN4_MMPROJ=<mmproj GGUF>`. The FP8 checkpoint's
//! lane (bf16 dense planes, the 128x128 FP8 expert tile, its in-file MTP
//! head) walks the text gate too: `QWEN4_FP8_DIR=<checkpoint dir>`.

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_engine::sampler::DevicePlan;
use paddock_models::mapped::MappedGguf;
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

/// One width of a gate: `slots` slots drafting with the head at `depth`, the
/// first `copies` of them verifying copy chunks of `len` drafts instead.
#[derive(Clone, Copy, Debug)]
struct Width {
    slots: usize,
    depth: usize,
    copies: usize,
    len: usize,
}

const fn width(slots: usize, depth: usize, copies: usize, len: usize) -> Width {
    Width {
        slots,
        depth,
        copies,
        len,
    }
}

/// `var` as `slots:depth[:copies:len],..`, or `default`.
fn widths_from_env(var: &str, default: &[Width]) -> Vec<Width> {
    let Ok(v) = std::env::var(var) else {
        return default.to_vec();
    };
    let ws: Vec<Width> = v
        .split(',')
        .filter_map(|w| {
            let f: Vec<usize> = w
                .split(':')
                .map(|x| x.parse().ok())
                .collect::<Option<_>>()?;
            match f[..] {
                [s, d] => Some(width(s, d, 0, 0)),
                [s, d, c, l] => Some(width(s, d, c, l)),
                _ => None,
            }
        })
        .collect();
    for w in &ws {
        // a copy chunk is pending + len rows, inside the serve's 16-row chunk
        assert!(w.copies <= w.slots && w.len < 16, "{var}: {w:?}");
    }
    ws
}

/// Prefill `toks` into `slot` through mixed ticks: the logits after the last.
fn prefill_slot(m: &mut Qwen4ExpGpu, slot: usize, toks: Vec<u32>) -> Vec<f32> {
    m.prefill_begin(slot, toks).expect("prefill_begin");
    loop {
        let (_, fin) = m.forward_mixed(&[], 4096).expect("mixed tick");
        if let Some((_, l, _)) = fin.into_iter().find(|f| f.0 == slot) {
            return l;
        }
    }
}

/// A copy chunk's drafts: the plain stream's next `len` tokens, the one at
/// `miss` made wrong when `miss < len` - a round accepts exactly `miss` of
/// them (all, past the end).
fn copy_drafts(next: &[u32], len: usize, miss: usize, vocab: usize) -> Vec<u32> {
    next[..len]
        .iter()
        .enumerate()
        .map(|(j, &t)| if j == miss { (t + 1) % vocab as u32 } else { t })
        .collect()
}

#[test]
fn gguf_verify_rows_carry_the_decode_logits() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("QWEN4_GGUF", &[]) else {
        common::missing("QWEN4_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    // a short prompt, and a ~2.3K-token one: past 2051 visible tokens the
    // attention walks QSA's selection (the indexer's scores, the top 512, the
    // split partials), where this gate's first two findings hid.
    // `QWEN4_VERIFY_LONG=0|1` runs one of them.
    let lengths: Vec<bool> = match std::env::var("QWEN4_VERIFY_LONG").as_deref() {
        Ok("0") => vec![false],
        Ok("1") => vec![true],
        _ => vec![false, true],
    };
    // `QWEN4_VERIFY_WIDTHS=slots:depth[:copies:len],..` narrows a failure
    // (default 1:3,8:1,32:1)
    let widths = widths_from_env(
        "QWEN4_VERIFY_WIDTHS",
        &[width(1, 3, 0, 0), width(8, 1, 0, 0), width(32, 1, 0, 0)],
    );
    let n = slots_for(&widths);
    let mut m = Qwen4ExpGpu::load_gguf_with_slots(&exec, &path, 8192, n).expect("load gguf");
    banded_where_measured(&m, &exec);
    // the GGUF's own nextn block, attached off the file as the runner does
    m.attach_mtp(std::path::Path::new(&path))
        .expect("attach the file's MTP head");
    let mut fails = Vec::new();
    for long in lengths {
        let text = if long {
            TEXT.repeat(40)
        } else {
            TEXT.to_string()
        };
        let p: Vec<u32> = tok.encode(&text).expect("encode");
        for (w, off) in text_gate(&mut m, n, &p, &widths) {
            fails.push((p.len(), w, off));
        }
        // every slot back for the next prompt
        m.release_inactive_slots(&vec![false; n]);
    }
    assert!(
        fails.is_empty(),
        "verify rows parted from the decode tick (prompt, width, rows): {fails:?}"
    );
}

/// The linear attention's state of Qwen 4's decode walks is in the band on GB10
/// alone (forward/gdn_band.rs), whatever the checkpoint's form.
fn banded_where_measured(m: &Qwen4ExpGpu, exec: &paddock_engine::gpu::GpuExecutor) {
    let switches = ["PADDOCK_Q4X_GDN_BAND", "PADDOCK_Q38FN_VERIFY_EXACT"];
    if let Some(v) = switches.iter().find(|v| std::env::var_os(v).is_some()) {
        eprintln!("{v} is set: the band's election is not checked");
        return;
    }
    // (the state's class, not its variable: the load sets that one itself)
    if paddock_engine::gpu::GpuExecutor::dn_state_esz() != 2 {
        eprintln!("the state is not f16: the band's election is not checked");
        return;
    }
    assert_eq!(
        m.gdn_state_banded(),
        exec.compute_capability() == (12, 1),
        "the band of the linear attention's state is elected on GB10 alone"
    );
}

#[test]
fn fp8_checkpoint_verify_rows_carry_the_decode_logits() {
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
    // (default 1:3,8:1,32:1,1:3:1:7,4:2:1:7,8:1:2:7): the NVFP4 checkpoint's
    // serve elects copy drafts (`spec_copy_drafts`), so three widths verify copy
    // chunks: a slot alone, one beside drafted slots, and two
    let widths = widths_from_env(
        "QWEN4_VERIFY_WIDTHS",
        &[
            width(1, 3, 0, 0),
            width(8, 1, 0, 0),
            width(32, 1, 0, 0),
            width(1, 3, 1, 7),
            width(4, 2, 1, 7),
            width(8, 1, 2, 7),
        ],
    );
    let n = slots_for(&widths);
    let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, n).expect("load checkpoint");
    banded_where_measured(&m, &exec);
    // the 12-bit copies come with the head, and the cost knee with them
    assert_eq!(m.spec_row_knee(), None);
    m.attach_mtp_in_file().expect("attach the in-file MTP head");
    let mut fails = Vec::new();
    for long in [false, true] {
        let text = if long {
            TEXT.repeat(40)
        } else {
            TEXT.to_string()
        };
        let p: Vec<u32> = tok.encode(&text).expect("encode");
        for (w, off) in text_gate(&mut m, n, &p, &widths) {
            fails.push((p.len(), w, off));
        }
        m.release_inactive_slots(&vec![false; n]);
    }
    assert!(
        fails.is_empty(),
        "verify rows parted from the decode tick (prompt, width, rows): {fails:?}"
    );
}

/// What a verify round costs by its rows - the price a copy chunk pays, and
/// what the copy policy's row room is set from. Each width prefills its
/// slots, then times 16 device-sampled greedy rounds (the serve's round for
/// unconstrained slots) whose drafts are the plain stream itself, every one
/// accepted: `slots` slots `depth` deep, the first `copies` of them `len`
/// deep instead. Prints the median and fastest round a width with the rows it
/// verified; asserts only that the rounds accepted what they were given.
/// `-- --ignored` with `QWEN4_FP8_DIR`; `QWEN4_VERIFY_COST_WIDTHS` in the
/// gate's `slots:depth:copies:len` form.
#[test]
#[ignore = "measurement, not a gate"]
fn fp8_checkpoint_verify_round_cost() {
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
    let widths = widths_from_env(
        "QWEN4_VERIFY_COST_WIDTHS",
        &[
            width(1, 2, 0, 0),
            width(1, 2, 1, 4),
            width(1, 2, 1, 7),
            width(4, 2, 0, 0),
            width(4, 2, 1, 4),
            width(4, 2, 1, 6),
            width(4, 2, 1, 7),
            width(4, 2, 2, 6),
            width(4, 2, 2, 7),
            width(4, 2, 4, 7),
            width(8, 1, 0, 0),
            width(8, 1, 1, 7),
            width(8, 1, 2, 7),
        ],
    );
    let n = slots_for(&widths);
    let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, n).expect("load checkpoint");
    m.attach_mtp_in_file().expect("attach the in-file MTP head");
    let p: Vec<u32> = tok.encode(TEXT).expect("encode");
    const ROUNDS: usize = 16;
    let l0 = prefill_slot(&mut m, 0, p.to_vec());
    let mut plain = vec![argmax(&l0)];
    while plain.len() < ROUNDS * run_rows(&widths) + 2 {
        let d = m
            .decode_step_batch(&[(0, *plain.last().expect("one"))])
            .expect("decode")
            .remove(0);
        plain.push(argmax(&d));
    }
    for w in widths {
        let ss: Vec<usize> = (1..=w.slots).collect();
        for &s in &ss {
            prefill_slot(&mut m, s, p.to_vec());
        }
        let mut done = vec![1usize; w.slots];
        let (mut ms, mut rows, mut parted) = (Vec::with_capacity(ROUNDS), 0usize, 0usize);
        for _ in 0..ROUNDS {
            let reqs: Vec<(usize, usize, Vec<u32>)> = (0..w.slots)
                .map(|i| {
                    let k = if i < w.copies { w.len } else { w.depth };
                    let chunk = plain[done[i] - 1..done[i] + k].to_vec();
                    (ss[i], m.slot_position(ss[i]), chunk)
                })
                .collect();
            rows = reqs.iter().map(|r| r.2.len()).sum();
            let plans = vec![DevicePlan::Greedy; rows];
            let t = std::time::Instant::now();
            let picks = m
                .forward_spec_batch_plans(&reqs, &plans)
                .expect("verify round")
                .expect("the verify round declined");
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            let mut base = 0usize;
            for (i, r) in reqs.iter().enumerate() {
                let len = r.2.len();
                // the drafts are the plain stream, so every row picks the
                // stream's next token, the last row's bonus pick included
                if picks[base..base + len] != plain[done[i]..done[i] + len] {
                    parted += 1;
                }
                done[i] += len;
                base += len;
            }
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "cost {} slot(s), depth {}, {} copying {}: {rows} rows, median {:.2} ms a round \
             (fastest {:.2})",
            w.slots,
            w.depth,
            w.copies,
            w.len,
            ms[ROUNDS / 2],
            ms[0]
        );
        assert_eq!(parted, 0, "{w:?}: rounds parted from the plain stream");
        let keep: Vec<bool> = (0..n).map(|s| s == 0).collect();
        m.release_inactive_slots(&keep);
    }
}

/// Slots a load needs for `widths`: the plain stream's slot 0 beside the
/// widest width (the cold reference prefill borrows the last one).
fn slots_for(widths: &[Width]) -> usize {
    widths.iter().map(|w| w.slots).max().unwrap_or(1).max(8) + 1
}

/// The rows of the longest run that `widths` verify: a token and its drafts.
fn run_rows(widths: &[Width]) -> usize {
    let deepest = widths.iter().map(|w| w.depth.max(w.len)).max();
    deepest.unwrap_or(0) + 1
}

/// One prompt: the plain stream on slot 0, then each width on slots 1.. of the
/// `n` the model holds - the widths whose verify rows parted from the tick,
/// with how many did (`usize::MAX`: the tick after the rounds did).
fn text_gate(m: &mut Qwen4ExpGpu, n: usize, p: &[u32], widths: &[Width]) -> Vec<(Width, usize)> {
    let vocab = m.config().vocab;
    eprintln!("prompt {} tokens", p.len());
    let prefill = prefill_slot;
    const N: usize = 96;
    let l0 = prefill(m, 0, p.to_vec());
    let mut plain = vec![argmax(&l0)];
    let mut logits = vec![l0];
    // (the last round starts before N and reads a run's rows on)
    while plain.len() < N + run_rows(widths) {
        let d = m
            .decode_step_batch(&[(0, *plain.last().expect("one"))])
            .expect("decode")
            .remove(0);
        plain.push(argmax(&d));
        logits.push(d);
    }
    // an independent path to the logits at stream index 1: a cold prefill of
    // the prompt plus the first generated token (prefill numerics - close to,
    // not equal to, the tick's): which of tick / verify is off when they part
    let reference1 = {
        let mut q = p.to_vec();
        q.push(plain[0]);
        let l = prefill(m, n - 1, q);
        let keep: Vec<bool> = (0..n).map(|s| s == 0).collect();
        m.release_inactive_slots(&keep);
        l
    };
    let maxd = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    eprintln!(
        "  stream index 1: the tick is {:.4} off a cold prefill of the same tokens",
        maxd(&logits[1], &reference1)
    );
    let mut fails = Vec::new();
    for &w in widths {
        let Width {
            slots,
            depth,
            copies,
            len,
        } = w;
        assert!(
            slots < n,
            "the model holds {} spec slots beside the plain one",
            n - 1
        );
        let ss: Vec<usize> = (1..=slots).collect();
        // the batched tick's gate knows the head's drafts only: a width
        // with copy chunks walks the per-slot rounds below
        if copies == 0 && m.verify_wide(slots, slots * (depth + 1)) {
            let parted = wide_gate(m, (n, &ss), depth, p, &plain, &logits, N);
            if parted > 0 {
                fails.push((w, parted));
            }
            continue;
        }
        for &s in &ss {
            let l = prefill(m, s, p.to_vec());
            assert!(
                l == logits[0],
                "slot {s} does not start on the plain prefill's bits"
            );
        }
        let (mut rows, mut exact) = (0usize, 0usize);
        // the head's drafts, and beside them the copy chunks'
        let (mut drafted, mut taken) = (0usize, 0usize);
        let (mut copied, mut kept) = (0usize, 0usize);
        let mut first_off: Option<(usize, usize, usize, f32)> = None;
        let mut done = vec![1usize; slots];
        let mut round = 0usize;
        while done.iter().any(|&d| d < N) {
            let live: Vec<usize> = (0..slots).filter(|&i| done[i] < N).collect();
            let pend: Vec<(usize, u32)> =
                live.iter().map(|&i| (ss[i], plain[done[i] - 1])).collect();
            let drafts = m
                .spec_draft_batch(&pend, depth)
                .expect("draft")
                .unwrap_or_else(|| vec![Vec::new(); pend.len()]);
            let reqs: Vec<(usize, usize, Vec<u32>)> = live
                .iter()
                .zip(&drafts)
                .map(|(&i, d)| {
                    let mut chunk = vec![plain[done[i] - 1]];
                    if i < copies {
                        // the head drafted for it too, as in the serve; the
                        // copy takes its place
                        let miss = (round + i) % (len + 2);
                        chunk.extend(copy_drafts(&plain[done[i]..], len, miss, vocab));
                    } else {
                        chunk.extend(d.iter().copied());
                    }
                    (ss[i], m.slot_position(ss[i]), chunk)
                })
                .collect();
            round += 1;
            let lv = m
                .forward_spec_verify(&reqs)
                .expect("verify round")
                .expect("the verify round declined");
            let mut off = 0usize;
            let mut commits = Vec::with_capacity(reqs.len());
            for (j, &i) in live.iter().enumerate() {
                let chunk = &reqs[j].2;
                let mut a = 0usize;
                for r in 0..chunk.len() {
                    let row = &lv[(off + r) * vocab..(off + r + 1) * vocab];
                    let want = &logits[done[i] + r];
                    rows += 1;
                    if row == &want[..] {
                        exact += 1;
                    } else if first_off.is_none() {
                        first_off = Some((done[i] + r, r, reqs.len(), maxd(row, want)));
                        if done[i] + r == 1 {
                            eprintln!(
                                "  the verify row there is {:.4} off the cold prefill",
                                maxd(row, &reference1)
                            );
                        }
                    }
                    if r + 1 < chunk.len() && chunk[r + 1] == plain[done[i] + r] {
                        a += 1;
                    } else {
                        break;
                    }
                }
                off += chunk.len();
                if i < copies {
                    copied += chunk.len() - 1;
                    kept += a;
                } else {
                    drafted += chunk.len() - 1;
                    taken += a;
                }
                commits.push((a + 1) as u32);
                done[i] += a + 1;
            }
            m.spec_commit(&commits).expect("commit");
        }
        eprintln!(
            "  {slots} slot(s), depth {depth}, {copies} copying {len}: {exact} of {rows} verify \
             rows bit-identical to the decode tick; first deviating row {first_off:?} (stream \
             index, chunk row, runs, max |d|); {taken} of {drafted} drafts taken, {kept} of \
             {copied} copied tokens"
        );
        if exact != rows {
            fails.push((w, rows - exact));
        }
        // A head that drafts nothing, or nothing the target takes, passes all
        // of the above: every row is right and every round commits its one
        // token. The serve would not say so either (a failed draft pass is
        // no draft), so it is said here. Of the head's drafts alone: a copy
        // chunk is the plain stream's own tokens, which the target takes
        // whatever the head does, so the copying slots are counted apart, and
        // a width of them alone verifies no draft of the head's.
        assert!(
            taken > 0 || copies == slots,
            "{slots} slot(s), depth {depth}: the target took none of {drafted} drafts"
        );
        // a plain decode tick on a slot the rounds just walked: its state is
        // whatever they committed (with the GDN fold, the last round's kept rows
        // land only when a reader settles them) - the tick must still be the
        // plain stream's
        let s0 = done[0];
        let tick = m
            .decode_step_batch(&[(ss[0], plain[s0 - 1])])
            .expect("tick after the rounds")
            .remove(0);
        if tick != logits[s0] {
            eprintln!(
                "  {slots} slot(s): the decode tick after the rounds is {:.4} off at stream index {s0}",
                maxd(&tick, &logits[s0])
            );
            fails.push((w, usize::MAX));
        }
        // free the spec slots (slot 0 keeps the plain stream) for the next width
        let keep: Vec<bool> = (0..n).map(|s| s == 0).collect();
        m.release_inactive_slots(&keep);
    }
    fails
}

/// The last prompt row's logits of `toks`, prefilled into `slot`.
fn prefill(m: &mut Qwen4ExpGpu, slot: usize, toks: Vec<u32>) -> Vec<f32> {
    m.prefill_begin(slot, toks).expect("prefill_begin");
    loop {
        let (_, fin) = m.forward_mixed(&[], 4096).expect("mixed tick");
        if let Some((_, l, _)) = fin.into_iter().find(|f| f.0 == slot) {
            return l;
        }
    }
}

/// A width whose verify walks take the batched tick's kernels, fed the plain
/// stream's tokens. Which kernels a batched tick runs follows its row count,
/// so a verify row carries the bits of a tick as wide as the walk, not of the
/// one at its own slots. It is held to what such a tick is held to, one over
/// 8 slots at least (the NVFP4 experts' W4A4 class starts there): on average
/// over the stream it lies no further from the one-row tick than that tick
/// does, within a tenth, and no place in the chunk lies further off than the
/// others (numerics do not know the place, a wrong state would). Returns what
/// broke.
fn wide_gate(
    m: &mut Qwen4ExpGpu,
    (n, ss): (usize, &[usize]),
    depth: usize,
    p: &[u32],
    plain: &[u32],
    one: &[Vec<f32>],
    upto: usize,
) -> usize {
    let vocab = m.config().vocab;
    let far = |a: &[f32], b: &[f32]| {
        let gaps = a.iter().zip(b).map(|(x, y)| (x - y).abs());
        gaps.fold(0f32, f32::max)
    };
    let only_plain: Vec<bool> = (0..n).map(|s| s == 0).collect();
    // the last slot's rows on both sides: a tile's far column
    let last = ss.len() - 1;
    let beside: Vec<usize> = (1..=ss.len().max(8)).collect();
    for &s in &beside {
        prefill(m, s, p.to_vec());
    }
    let mut ticks = vec![one[0].clone()];
    for &t in &plain[..upto - 1] {
        let rows: Vec<(usize, u32)> = beside.iter().map(|&s| (s, t)).collect();
        ticks.push(m.decode_step_batch(&rows).expect("tick").swap_remove(last));
    }
    m.release_inactive_slots(&only_plain);
    for &s in ss {
        prefill(m, s, p.to_vec());
    }
    let mut wide = vec![one[0].clone()];
    while wide.len() < upto {
        // the plain stream's own tokens as drafts: every row is in context
        let at = wide.len() - 1;
        let chunk = &plain[at..(at + depth + 1).min(upto - 1)];
        let reqs: Vec<_> = ss
            .iter()
            .map(|&s| (s, m.slot_position(s), chunk.to_vec()))
            .collect();
        let lv = m
            .forward_spec_verify(&reqs)
            .expect("verify round")
            .expect("the verify round declined");
        let rows = &lv[last * chunk.len() * vocab..];
        wide.extend(rows.chunks(vocab).map(<[f32]>::to_vec));
        m.spec_commit(&vec![chunk.len() as u32; ss.len()])
            .expect("commit");
    }
    m.release_inactive_slots(&only_plain);
    let mean = |d: &[f32]| d.iter().sum::<f32>() / d.len().max(1) as f32;
    let off = |v: &[Vec<f32>], by: &[Vec<f32>]| -> (Vec<f32>, usize) {
        let d = (1..upto).map(|i| far(&v[i], &by[i])).collect();
        let picks = (1..upto).filter(|&i| argmax(&v[i]) != argmax(&by[i]));
        (d, picks.count())
    };
    let ((tick, tick_picks), (row, row_picks)) = (off(&ticks, one), off(&wide, one));
    let (apart, apart_picks) = off(&wide, &ticks);
    let places: Vec<f32> = (0..=depth)
        .map(|r| {
            mean(
                &row.iter()
                    .skip(r)
                    .step_by(depth + 1)
                    .copied()
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let by = |d: &[f32], picks: usize| format!("{:.2} ({picks} of {} picks)", mean(d), upto - 1);
    eprintln!(
        "  {} slots, depth {depth}, batched kernels, mean distance: the tick to the one-row tick \
         {}, the verify rows to it {}, to the tick {}; by place in the chunk {places:.2?}",
        ss.len(),
        by(&tick, tick_picks),
        by(&row, row_picks),
        by(&apart, apart_picks),
    );
    usize::from(mean(&row) > 1.1 * mean(&tick))
        + places.iter().filter(|&&p| p > 1.25 * mean(&row)).count()
}

/// A deterministic synthetic page: gradients, bars and noise - content only
/// has to be a picture, the gate compares the engine with itself.
fn synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let n = (s >> 59) as u8;
            let bar = if (y / 24) % 2 == 0 && x % 97 < 60 {
                0u8
            } else {
                255u8
            };
            out.push(bar.wrapping_sub(n));
            out.push(((x * 255) / w) as u8 ^ n);
            out.push(((y * 255) / h) as u8);
        }
    }
    out
}

#[test]
fn gguf_picture_verify_rows_carry_the_decode_logits() {
    use paddock_engine::service::MmChunk;
    if !common::heavy() {
        return;
    }
    let (Some(path), Some(mmproj)) = (
        common::model("QWEN4_GGUF", &[]),
        common::model("QWEN4_MMPROJ", &[]),
    ) else {
        common::missing("QWEN4_GGUF / QWEN4_MMPROJ");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    let mut m = Qwen4ExpGpu::load_gguf_with_slots(&exec, &path, 8192, 5).expect("load gguf");
    banded_where_measured(&m, &exec);
    m.attach_vision(&MappedGguf::open(&mmproj).expect("open mmproj"))
        .expect("attach the tower");
    m.attach_mtp(std::path::Path::new(&path))
        .expect("attach the file's MTP head");
    let vocab = m.config().vocab;
    // `QWEN4_VERIFY_PIC_LONG=1`: a page-sized picture (~1.8K rows) behind
    // ~470 tokens of text - the walk crosses 2051 visible tokens, where the
    // picture's rows feed QSA's indexer at their multimodal positions
    let long = std::env::var_os("QWEN4_VERIFY_PIC_LONG").is_some();
    let (w, h) = if long {
        (1568usize, 1176usize)
    } else {
        (448, 336)
    };
    let lead = if long {
        TEXT.repeat(8)
    } else {
        "Look at this picture.".to_string()
    };
    let chunks = vec![
        MmChunk::Text(tok.encode(&lead).expect("encode")),
        MmChunk::Image {
            rgb: synthetic_rgb(w, h),
            w,
            h,
        },
        MmChunk::Text(
            tok.encode(" Describe every part of it in detail.")
                .expect("encode"),
        ),
    ];
    // `QWEN4_VERIFY_N=<tokens>` walks longer streams
    let n_tok: usize = std::env::var("QWEN4_VERIFY_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    // `QWEN4_VERIFY_PIC_ADMIT=1`: admit the way the service does - the
    // batched multimodal admission, the prompt walked by mixed ticks (the
    // drafter seeded as the waves go) - instead of the direct prefill
    let admit = std::env::var_os("QWEN4_VERIFY_PIC_ADMIT").is_some();
    let prefill_pic = |m: &mut Qwen4ExpGpu, slot: usize| -> (Vec<f32>, usize) {
        if !admit {
            return m
                .prefill_multimodal(slot, &chunks)
                .expect("prefill picture");
        }
        let r = m.prefill_begin_multimodal(vec![(slot, chunks.clone())]);
        assert!(
            matches!(r[0].1, paddock_engine::generator::MmAdmit::Queued),
            "the picture prompt was not admitted"
        );
        loop {
            let (_, fin) = m.forward_mixed(&[], 4096).expect("mixed tick");
            if let Some((_, l, _)) = fin.into_iter().find(|f| f.0 == slot) {
                return (l, m.slot_position(slot));
            }
        }
    };
    let (l0, rows0) = prefill_pic(&mut m, 0);
    eprintln!("picture prompt {rows0} rows (admitted: {admit})");
    let mut plain = vec![argmax(&l0)];
    let mut logits = vec![l0];
    while plain.len() < n_tok + 8 {
        let d = m
            .decode_step_batch(&[(0, *plain.last().expect("one"))])
            .expect("decode")
            .remove(0);
        plain.push(argmax(&d));
        logits.push(d);
    }
    let mut fails = Vec::new();
    for slots in [1usize, 4] {
        let ss: Vec<usize> = (1..=slots).collect();
        for &s in &ss {
            let (l, r) = prefill_pic(&mut m, s);
            assert_eq!(r, rows0);
            assert!(
                l == logits[0],
                "slot {s} does not start on the plain prefill's bits"
            );
        }
        let (mut rows, mut exact, mut drafted) = (0usize, 0usize, 0usize);
        let (mut rows_seen, mut exact_anchor) = (0usize, 0usize);
        let mut first_off: Option<(usize, usize, f32)> = None;
        let mut done = vec![1usize; slots];
        let mut round = 0usize;
        while done.iter().any(|&d| d < n_tok) {
            let live: Vec<usize> = (0..slots).filter(|&i| done[i] < n_tok).collect();
            round += 1;
            // every 4th round a k=0 anchor, as the serve's controller places
            // them: the slot decodes one token on the tick instead. One slot
            // only - a tick at width is the batched class, not batch 1's.
            if slots == 1 && round.is_multiple_of(4) {
                let rows: Vec<(usize, u32)> =
                    live.iter().map(|&i| (ss[i], plain[done[i] - 1])).collect();
                let out = m.decode_step_batch(&rows).expect("anchor tick");
                for (j, &i) in live.iter().enumerate() {
                    rows_seen += 1;
                    if out[j] == logits[done[i]] {
                        exact_anchor += 1;
                    }
                    done[i] += 1;
                }
                continue;
            }
            let pend: Vec<(usize, u32)> =
                live.iter().map(|&i| (ss[i], plain[done[i] - 1])).collect();
            let drafts = m
                .spec_draft_batch(&pend, 1)
                .expect("draft")
                .unwrap_or_else(|| vec![Vec::new(); pend.len()]);
            let reqs: Vec<(usize, usize, Vec<u32>)> = live
                .iter()
                .zip(&drafts)
                .map(|(&i, d)| {
                    let mut chunk = vec![plain[done[i] - 1]];
                    chunk.extend(d.iter().copied());
                    (ss[i], m.slot_position(ss[i]), chunk)
                })
                .collect();
            drafted += drafts.iter().map(Vec::len).sum::<usize>();
            let lv = m
                .forward_spec_verify(&reqs)
                .expect("verify round")
                .expect("the verify round declined");
            let mut off = 0usize;
            let mut commits = Vec::with_capacity(reqs.len());
            for (j, &i) in live.iter().enumerate() {
                let chunk = &reqs[j].2;
                let mut a = 0usize;
                for r in 0..chunk.len() {
                    let row = &lv[(off + r) * vocab..(off + r + 1) * vocab];
                    let want = &logits[done[i] + r];
                    rows += 1;
                    if row == &want[..] {
                        exact += 1;
                    } else if first_off.is_none() {
                        let d = row
                            .iter()
                            .zip(want)
                            .map(|(x, y)| (x - y).abs())
                            .fold(0f32, f32::max);
                        first_off = Some((done[i] + r, r, d));
                    }
                    if r + 1 < chunk.len() && chunk[r + 1] == plain[done[i] + r] {
                        a += 1;
                    } else {
                        break;
                    }
                }
                off += chunk.len();
                commits.push((a + 1) as u32);
                done[i] += a + 1;
            }
            m.spec_commit(&commits).expect("commit");
        }
        eprintln!(
            "picture, {slots} slot(s): {exact} of {rows} verify rows bit-identical to the decode \
             tick ({drafted} drafts); first deviating row {first_off:?}; k=0 anchor ticks \
             {exact_anchor} of {rows_seen} on the plain stream's bits"
        );
        assert!(drafted > 0, "the head never drafted for a picture slot");
        if exact != rows || exact_anchor != rows_seen {
            fails.push((slots, rows - exact + rows_seen - exact_anchor));
        }
        let keep: Vec<bool> = (0..=4).map(|s| s == 0).collect();
        m.release_inactive_slots(&keep);
    }
    assert!(
        fails.is_empty(),
        "picture verify rows parted from the decode tick: {fails:?}"
    );
}
