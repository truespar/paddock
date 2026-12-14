//! Flash-Next chunked prefill (forward/chunked.rs): the scheduler's mixed
//! tick against the walks it replaces. Heavy: `QWEN38FN_GGUF=<first shard>`
//! names the file, as in gpu_qwen4exp_gguf.rs.
//!
//! On a unified-memory box set `QWEN38FN_MOE_DEVICE=1` (the lane that
//! serves there; the host-mapped expert lane pins ~50 GB and takes the
//! better part of an hour to load).

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_models::mapped::MappedGguf;
use paddock_tokenizer::GgufTokenizer;

fn moe_lane() {
    if std::env::var_os("QWEN38FN_MOE_DEVICE").is_none() {
        unsafe { std::env::set_var("PADDOCK_MOE_HOST", "1") };
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold(0usize, |b, (i, &x)| if x > v[b] { i } else { b })
}

fn rel(x: &[f32], y: &[f32]) -> f32 {
    let num: f64 = x.iter().zip(y).map(|(p, q)| ((p - q) as f64).powi(2)).sum();
    let den: f64 = y.iter().map(|p| (*p as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

/// Logits whose bits differ.
fn bits_off(x: &[f32], y: &[f32]) -> usize {
    x.iter()
        .zip(y)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

fn load(
    exec: &std::sync::Arc<paddock_engine::gpu::GpuExecutor>,
    path: &std::path::Path,
) -> Qwen4ExpGpu {
    load_seats(exec, path, 3)
}

fn load_seats(
    exec: &std::sync::Arc<paddock_engine::gpu::GpuExecutor>,
    path: &std::path::Path,
    seats: usize,
) -> Qwen4ExpGpu {
    common::qwen4exp_exact_kv();
    let mut m = Qwen4ExpGpu::load_gguf_with_slots(exec, path, 4096, seats).expect("load gguf");
    let headroom = exec.vram_headroom().unwrap_or(0);
    m.enable_moe_cache(headroom.saturating_sub(512 << 20))
        .expect("cache");
    m
}

/// Drive `slot`'s queued prompt to its end through mixed ticks of `budget`
/// rows while `rider` (slot, first token) decodes greedily in every tick.
/// Returns the prompt's last logits, the rider's tokens and each tick's
/// rider logits, and the tick count.
fn chunk_with_rider(
    m: &mut Qwen4ExpGpu,
    slot: usize,
    budget: usize,
    rider: Option<(usize, u32)>,
) -> (Vec<f32>, (Vec<u32>, Vec<Vec<f32>>), usize) {
    let mut toks = Vec::new();
    let mut lgs = Vec::new();
    let mut cur = rider;
    let mut ticks = 0usize;
    loop {
        let decodes: Vec<(usize, u32, u32)> = cur
            .map(|(s, t)| vec![(s, t, m.slot_position(s) as u32)])
            .unwrap_or_default();
        let before = m.prefill_queue();
        let (logits, finished) = m.forward_mixed(&decodes, budget).expect("mixed tick");
        ticks += 1;
        let after = m.prefill_queue();
        assert_ne!(before, after, "a mixed tick made no prefill progress");
        if let Some((s, _)) = cur {
            let t = argmax(&logits) as u32;
            toks.push(t);
            lgs.push(logits);
            cur = Some((s, t));
        }
        if let Some((_, l, _)) = finished.into_iter().find(|f| f.0 == slot) {
            return (l, (toks, lgs), ticks);
        }
        assert!(ticks < 10_000, "prefill never finished");
    }
}

/// ~220 tokens of varied text, deliberately not page-aligned.
fn prompt(tok: &GgufTokenizer, text: &str, n: usize) -> Vec<u32> {
    let base = tok.encode(text).expect("enc");
    base.iter().copied().cycle().take(n).collect()
}

/// A prompt prefilled through the mixed tick - budget-sized spans, a decode
/// row riding every one - lands on the single-slot walk's bits, and the rider
/// decodes what it decodes alone. Cache OFF, so both sides are cold walks and
/// span boundaries are the budget's (pages, under a narrow GDN state).
///
/// Bit-exact because prompt walks are batch-invariant (`DenseStage::inv`):
/// the dense and MoE planes read one association whatever the span's rows,
/// and the GDN walk continues a span as the unchunked walk does. Under
/// `PADDOCK_Q4X_NO_INV` a span boundary moves the dense GEMMs' row counts
/// (the prefix gate's class) and the bar is the argmax, a loose L2, the
/// greedy continuation's first token and the rider's greedy stream.
#[test]
fn gguf_chunked_prefill_matches_single_slot() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("QWEN38FN_GGUF", &[]) else {
        common::missing("QWEN38FN_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    moe_lane();
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    let a = prompt(
        &tok,
        "The reference manual describes a distributed consensus protocol in which \
         every participant maintains a monotonically increasing term counter and \
         exchanges signed heartbeat messages over authenticated channels. ",
        221,
    );
    let r = tok
        .encode("Write a short story about a lighthouse keeper who collects clocks.")
        .expect("enc");
    const K: usize = 8;
    unsafe { std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1") };
    let mut m = load(&exec, &path);
    unsafe { std::env::remove_var("PADDOCK_NO_PREFIX_CACHE") };
    assert!(m.supports_chunked_prefill(), "chunked prefill not served");

    // references: the prompt through the single-slot walk, the rider alone
    let reference = m.prefill_slot(0, &a).expect("single-slot prefill");
    let mut chain_ref = vec![argmax(&reference) as u32];
    for _ in 1..K {
        let l = m
            .decode_step_batch(&[(0, *chain_ref.last().unwrap())])
            .expect("decode");
        chain_ref.push(argmax(&l[0]) as u32);
    }
    let lr = m.prefill_slot(1, &r).expect("rider prefill");
    let mut rider_ref = vec![argmax(&lr) as u32];
    let mut rider_ref_lg: Vec<Vec<f32>> = Vec::new();
    for _ in 0..64 {
        let l = m
            .decode_step_batch(&[(1, *rider_ref.last().unwrap())])
            .expect("decode");
        rider_ref.push(argmax(&l[0]) as u32);
        rider_ref_lg.push(l.into_iter().next().unwrap());
    }

    // the same, chunked: the rider re-admitted fresh, the prompt queued
    let lr = m.prefill_slot(1, &r).expect("rider prefill again");
    assert_eq!(argmax(&lr) as u32, rider_ref[0]);
    m.prefill_begin(0, a.clone()).expect("prefill_begin");
    let (got, (rider, rider_lg), ticks) = chunk_with_rider(&mut m, 0, 37, Some((1, rider_ref[0])));
    let rr = rel(&got, &reference);
    eprintln!(
        "CHUNKED: {} rows in {ticks} ticks of 37 with a rider; argmax {} vs {}; rel {rr:.2e}",
        a.len(),
        argmax(&got),
        argmax(&reference)
    );
    assert_eq!(
        argmax(&got),
        argmax(&reference),
        "chunked prefill moved the argmax"
    );
    assert!(rr < 3e-1, "chunked prefill diverged: rel {rr}");
    let inv = std::env::var_os("PADDOCK_Q4X_NO_INV").is_none();
    if inv {
        assert_eq!(
            bits_off(&got, &reference),
            0,
            "the chunked prompt parted from its single-slot walk (rel {rr:.2e})"
        );
    }
    // the control: the same 37-row spans with no rider - single-slot walks
    // continuing the slot, the geometry a checkpoint-cut prefill already
    // has. The rider's rows run as a decode tick of their own, so its
    // presence leaves the prompt's walks exactly these.
    m.prefill_begin(2, a.clone())
        .expect("prefill_begin control");
    let (ctrl, _, cticks) = chunk_with_rider(&mut m, 2, 37, None);
    let rc = rel(&ctrl, &reference);
    let rx = rel(&got, &ctrl);
    eprintln!(
        "CONTROL: {cticks} riderless ticks of 37; rel vs single-slot {rc:.2e}, \
         rider run vs control {rx:.2e}"
    );
    assert_eq!(argmax(&ctrl), argmax(&reference));
    assert!(
        rr < 1.5 * rc + 5e-2,
        "the rider run ({rr}) sits outside the span geometry's own distance ({rc})"
    );
    assert!(
        got.iter()
            .zip(&ctrl)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "a rider moved the prompt's logits (rel {rx:.2e} vs the riderless walks)"
    );
    // the carried state: greedy steps off the chunked slot
    let mut chain = vec![argmax(&got) as u32];
    for _ in 1..K {
        let l = m
            .decode_step_batch(&[(0, *chain.last().unwrap())])
            .expect("decode");
        chain.push(argmax(&l[0]) as u32);
    }
    let same = chain
        .iter()
        .zip(&chain_ref)
        .take_while(|(x, y)| x == y)
        .count();
    eprintln!("CHUNKED chain {chain:?} vs single-slot {chain_ref:?} ({same}/{K} agree)");
    assert_eq!(chain[0], chain_ref[0]);
    // the rider's rows ran as a decode tick: every step's logits are its
    // solo decode's, bit for bit (a near-tie parts a greedy stream at the
    // first ulp, so nothing looser holds a stream to its own)
    let n = rider.len();
    let same = rider_lg
        .iter()
        .zip(&rider_ref_lg)
        .take_while(|(x, y)| {
            x.iter()
                .zip(y.iter())
                .all(|(p, q)| p.to_bits() == q.to_bits())
        })
        .count();
    eprintln!("RIDER {same}/{n} steps bit-identical to its solo decode");
    assert_eq!(
        same, n,
        "the rider's logits parted from its solo decode at step {same}"
    );
    assert_eq!(rider[..], rider_ref[1..=n], "the rider's tokens");
}

/// The cache paths the mixed tick owns (cache ON):
/// - an idle lone prompt walks alone and takes its cuts IN the walk - the
///   same walk `prefill_slot` runs. An exact re-send of such a prompt walks
///   cold by the cache's own rule (prefix.rs `resume`), so it must come back
///   BIT-IDENTICAL; a turn extending it resumes at its deepest cut;
/// - a prompt chunked beside a rider stops its spans at the cuts and files
///   a checkpoint at each, so a later prefill of it resumes at the deepest.
#[test]
fn gguf_chunked_prefill_files_its_checkpoints() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("QWEN38FN_GGUF", &[]) else {
        common::missing("QWEN38FN_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    moe_lane();
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    let a = prompt(
        &tok,
        "The reference manual describes a distributed consensus protocol in which \
         every participant maintains a monotonically increasing term counter and \
         exchanges signed heartbeat messages over authenticated channels. ",
        203,
    );
    let b = prompt(
        &tok,
        "Tidal energy converters extract kinetic power from moving water; the \
         survey compares barrage, stream and lagoon designs across twelve sites. ",
        187,
    );
    let mut m = load(&exec, &path);

    // idle, lone, whole budget: one tick, the in-walk cuts
    m.prefill_begin(0, a.clone()).expect("prefill_begin a");
    let (la, _, ticks) = chunk_with_rider(&mut m, 0, 4096, None);
    assert_eq!(ticks, 1, "an idle lone prompt that fits is one walk");
    let warm = m.prefill_slot(1, &a).expect("re-send a");
    assert_eq!(m.take_prefill_reused(1), 0, "an exact re-send walks cold");
    let n_diff = warm.iter().zip(&la).filter(|(x, y)| x != y).count();
    eprintln!("IDLE: the re-send of the lone chunked prompt differs in {n_diff} logits");
    assert_eq!(n_diff, 0, "the idle mixed tick must be prefill_slot's walk");
    // a turn that extends it resumes at the in-walk checkpoint it filed
    let mut a2 = a.clone();
    a2.extend(
        tok.encode(" The committee then turned to quorum.")
            .expect("enc"),
    );
    let _ = m.prefill_slot(2, &a2).expect("extended turn");
    let b1 = (a.len() - 1) / 16 * 16;
    assert_eq!(
        m.take_prefill_reused(2),
        b1,
        "the extended turn must resume at the chunked prompt's deepest cut"
    );

    // beside a rider (slot 1 decoding a's continuation): spans stop at the
    // cuts until the prompt's rest fits the tick, and then it finishes alone,
    // the cuts inside its walk - so an exact re-send repeats that last walk
    // from its origin (bit for bit) and an extended turn resumes at the
    // deepest cut
    m.prefill_begin(2, b.clone()).expect("prefill_begin b");
    let (lb, _, ticks) = chunk_with_rider(&mut m, 2, 41, Some((1, argmax(&warm) as u32)));
    let warm_b = m.prefill_slot(0, &b).expect("resume b");
    let b1 = (b.len() - 1) / 16 * 16;
    let reused = m.take_prefill_reused(0);
    let n_diff = warm_b.iter().zip(&lb).filter(|(x, y)| x != y).count();
    eprintln!(
        "RIDER: b in {ticks} ticks; the re-send reused {reused} (deepest cut {b1}) and \
         differs in {n_diff} logits"
    );
    assert!(
        reused > 0 && reused <= b1,
        "the re-send must resume inside the chunked prompt, at its last walk's origin"
    );
    assert_eq!(
        n_diff, 0,
        "the re-send must repeat the chunked prompt's last walk bit for bit"
    );
    let mut b2 = b.clone();
    b2.extend(tok.encode(" Sites then varied by tide.").expect("enc"));
    let _ = m.prefill_slot(1, &b2).expect("extended b");
    assert_eq!(
        m.take_prefill_reused(1),
        b1,
        "the chunked prompt's deepest cut was not filed"
    );
    const K: usize = 8;
    let greedy = |m: &mut Qwen4ExpGpu, slot: usize, first: u32| -> Vec<u32> {
        let mut ch = vec![first];
        for _ in 1..K {
            let l = m
                .decode_step_batch(&[(slot, *ch.last().unwrap())])
                .expect("decode");
            ch.push(argmax(&l[0]) as u32);
        }
        ch
    };
    let from_chunked = greedy(&mut m, 2, argmax(&lb) as u32);
    let from_resume = greedy(&mut m, 0, argmax(&warm_b) as u32);
    let same = from_chunked
        .iter()
        .zip(&from_resume)
        .take_while(|(x, y)| x == y)
        .count();
    eprintln!("RESUME chain {from_resume:?} vs chunked {from_chunked:?} ({same}/{K} agree)");
    assert!(
        same >= 4,
        "the resumed slot's continuation parted from the chunked slot's after {same} tokens"
    );
}

/// A burst of short prompts on an idle server finishes together in ONE
/// walk, each prompt a run of it taking its cuts inside (cache ON). Prompt
/// walks are batch-invariant (`DenseStage::inv`): each prompt lands on its
/// own cold walk's bits, its cuts are filed from inside the packed walk, an
/// extended turn resumes at its deepest cut on the bits of its own cold walk,
/// and an exact re-send resumes there on the cold walk's bits too. Under
/// `PADDOCK_Q4X_NO_INV` the walk's dense and MoE planes see the walk's rows,
/// another arithmetic class, and the gate falls back to that class's bar:
/// its own argmax (where it is not a near-tie), nearer its own cold walk than
/// any other prompt's.
#[test]
fn gguf_burst_finishes_in_one_walk_with_its_cuts() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("QWEN38FN_GGUF", &[]) else {
        common::missing("QWEN38FN_GGUF");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    moe_lane();
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    drop(map);
    let ps = [
        prompt(
            &tok,
            "The reference manual describes a distributed consensus protocol in which \
             every participant maintains a monotonically increasing term counter. ",
            300,
        ),
        prompt(
            &tok,
            "Tidal energy converters extract kinetic power from moving water; the \
             survey compares barrage, stream and lagoon designs across twelve sites. ",
            277,
        ),
        prompt(
            &tok,
            "A field guide to alpine lichens lists the substrate, colour and growth \
             form of each species found above the tree line. ",
            333,
        ),
        // short ones: a burst of eight brings ~20 cuts into the walk, past
        // what staging whole records used to hold (12, four prompts' cuts)
        prompt(
            &tok,
            "A maintenance log for a fleet of regional turboprops records each \
             inspection, the part replaced and the hours since overhaul. ",
            160,
        ),
        prompt(
            &tok,
            "The cookbook's chapter on fermentation explains brine strength, \
             temperature and timing for cabbage, cucumbers and peppers. ",
            175,
        ),
        prompt(
            &tok,
            "An introductory course on graph algorithms covers breadth-first \
             search, shortest paths and spanning trees with worked examples. ",
            150,
        ),
        prompt(
            &tok,
            "The museum's catalogue of bronze-age tools describes each axe head, \
             its alloy and the site where it was excavated. ",
            190,
        ),
        prompt(
            &tok,
            "Municipal water reports summarise turbidity, chlorine residual and \
             lead sampling results for every district each quarter. ",
            168,
        ),
    ];
    let tail = tok
        .encode(" The next section turns to the exceptions.")
        .expect("enc");
    let ext = |p: &[u32]| -> Vec<u32> { p.iter().chain(&tail).copied().collect() };
    // nearest-other: the leak check (a cut filed under the wrong prompt, or
    // a run reading another's rows, lands nearer that prompt's walk)
    let nearest = |l: &[f32], refs: &[Vec<f32>], own: usize| -> (f32, f32) {
        let other = (0..refs.len())
            .filter(|&j| j != own)
            .map(|j| rel(l, &refs[j]))
            .fold(f32::INFINITY, f32::min);
        (rel(l, &refs[own]), other)
    };
    // top-1 over top-2: an argmax under this margin is a near-tie
    let margin = |v: &[f32]| -> f32 {
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &x in v {
            if x > a {
                (a, b) = (x, a);
            } else if x > b {
                b = x;
            }
        }
        a - b
    };

    // the references, cold: each prompt and its extended turn alone
    unsafe { std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1") };
    let mut r = load(&exec, &path);
    unsafe { std::env::remove_var("PADDOCK_NO_PREFIX_CACHE") };
    let refs: Vec<Vec<f32>> = ps
        .iter()
        .map(|p| r.prefill_slot(0, p).expect("reference"))
        .collect();
    let ext_refs: Vec<Vec<f32>> = ps
        .iter()
        .map(|p| r.prefill_slot(0, &ext(p)).expect("extended reference"))
        .collect();
    drop(r);

    let mut m = load_seats(&exec, &path, ps.len());
    for (i, p) in ps.iter().enumerate() {
        m.prefill_begin(i, p.clone()).expect("prefill_begin");
    }
    let (_, finished) = m.forward_mixed(&[], 4096).expect("mixed tick");
    assert_eq!(
        finished.len(),
        ps.len(),
        "the burst finishes in one walk ({} of {})",
        finished.len(),
        ps.len()
    );
    let mut burst = vec![Vec::new(); ps.len()];
    for (slot, l, _) in finished {
        burst[slot] = l;
    }
    let inv = std::env::var_os("PADDOCK_Q4X_NO_INV").is_none();
    for (i, l) in burst.iter().enumerate() {
        let (own, other) = nearest(l, &refs, i);
        let off = bits_off(l, &refs[i]);
        eprintln!(
            "BURST: prompt {i} ({} rows) argmax {} vs {}; rel {own:.2e} (nearest other {other:.2e}), {off} logits off",
            ps[i].len(),
            argmax(l),
            argmax(&refs[i])
        );
        if inv {
            assert_eq!(off, 0, "prompt {i} parted from its own walk");
        }
        assert_eq!(argmax(l), argmax(&refs[i]), "prompt {i} moved its argmax");
        assert!(own < other, "prompt {i} is nearer another prompt's walk");
    }
    for (i, p) in ps.iter().enumerate() {
        let b1 = (p.len() - 1) / 16 * 16;
        let l = m.prefill_slot(i, &ext(p)).expect("extended turn");
        let reused = m.take_prefill_reused(i);
        let (own, other) = nearest(&l, &ext_refs, i);
        let mg = margin(&ext_refs[i]);
        let off = bits_off(&l, &ext_refs[i]);
        eprintln!(
            "PACKED CUTS: prompt {i}: the extended turn reused {reused} (deepest cut {b1}); \
             argmax {} vs {} (margin {mg:.2}); rel {own:.2e} (nearest other {other:.2e}), \
             {off} logits off",
            argmax(&l),
            argmax(&ext_refs[i])
        );
        assert_eq!(
            reused, b1,
            "prompt {i}'s deepest cut was not filed from the packed walk"
        );
        if inv {
            assert_eq!(
                off, 0,
                "prompt {i}'s resumed turn parted from its cold walk"
            );
        }
        assert!(
            own < other,
            "prompt {i}'s resumed turn is nearer another prompt's walk"
        );
        if mg > 1.0 {
            assert_eq!(
                argmax(&l),
                argmax(&ext_refs[i]),
                "prompt {i}: the resumed turn moved its argmax"
            );
        }
    }
    let b1 = (ps[0].len() - 1) / 16 * 16;
    let l = m.prefill_slot(0, &ps[0]).expect("re-send");
    let reused = m.take_prefill_reused(0);
    let (own, other) = nearest(&l, &refs, 0);
    let off = bits_off(&l, &refs[0]);
    eprintln!(
        "RE-SEND: prompt 0 reused {reused} (deepest cut {b1}); rel {own:.2e} (nearest other {other:.2e}), {off} logits off"
    );
    assert_eq!(
        reused, b1,
        "a packed prompt's exact re-send resumes at its deepest cut"
    );
    if inv {
        assert_eq!(off, 0, "the re-send parted from the prompt's cold walk");
    }
    assert_eq!(argmax(&l), argmax(&refs[0]));
    assert!(own < other, "the re-send is nearer another prompt's walk");
}
