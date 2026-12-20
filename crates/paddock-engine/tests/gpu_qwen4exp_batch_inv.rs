//! Batch invariance of qwen4exp prompt walks: a prompt's logits are the same
//! bits whether it walks alone or packed beside other prompts, at every walk
//! width a route election crosses (16 / 33 / 256 / 384 rows, the MoE group
//! and sorted crossovers, 1024+, and 6000 and 8192 where a load walks 8192
//! rows). Each probe's reference is its own cold single-slot walk; every
//! packed walk must reproduce it bit for bit.
//!
//! Heavy: `QWEN4EXP_INV_MODEL=<GGUF first shard | safetensors dir>`; on a
//! unified-memory box also `QWEN38FN_MOE_DEVICE=1`. The prefix cache is off:
//! this gate is about the rows beside a prompt, not about where it resumes.
//!
//! The pools: the class `PADDOCK_KV_CACHE_DTYPE` names (`fp8`, `nvfp4`) -
//! each has its own attention kernels past the QSA line, so each is its own
//! run. Without it: on GB10 the FP8 class a server keeps, the one a prompt
//! walk's attention by groups (`attn_walk.rs`) reads there; elsewhere the
//! exact f16 pools. `INV_KV8=1` or `INV_KV8=0` picks either anywhere. A
//! process reads the class once, so a run covers one; on GB10 run the gate
//! both ways.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_models::mapped::MappedGguf;
use paddock_tokenizer::GgufTokenizer;

fn rel(x: &[f32], y: &[f32]) -> f64 {
    let num: f64 = x.iter().zip(y).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = y.iter().map(|p| (*p as f64).powi(2)).sum();
    num.sqrt() / den.sqrt().max(1e-30)
}

fn prompt(tok: &GgufTokenizer, text: &str, n: usize) -> Vec<u32> {
    let base = tok.encode(text).expect("enc");
    base.iter().copied().cycle().take(n).collect()
}

const PROBES: [(&str, usize); 4] = [
    (
        "Municipal water reports summarise turbidity, chlorine residual and lead \
      sampling results for every district each quarter. ",
        168,
    ),
    (
        "A field guide to alpine lichens lists the substrate, colour and growth form \
      of each species found above the tree line. ",
        40,
    ),
    (
        "The cookbook's chapter on fermentation explains brine strength. ",
        7,
    ),
    (
        "Tidal energy converters extract kinetic power from moving water. ",
        1,
    ),
];

const FILLERS: [&str; 2] = [
    "The reference manual describes a distributed consensus protocol in which every \
     participant maintains a monotonically increasing term counter. ",
    "A maintenance log for a fleet of regional turboprops records each inspection, \
     the part replaced and the hours since overhaul. ",
];

/// Walk widths the packed walks land on (probe + fillers).
const WIDTHS: [usize; 10] = [12, 20, 40, 120, 300, 420, 700, 1100, 2100, 3500];
/// And past 4096 rows, where a load walks 8192 (`walk_rows`: Qwen4 over
/// NVFP4 experts on GB10), whose elections up there are served too.
const WIDE: [usize; 2] = [6000, 8192];

/// The context a gate of the wide walks loads: 8192 tokens on GB10, where
/// a load can walk that wide, and the 4096 the lane walks everywhere else.
fn wide_ctx(exec: &paddock_engine::gpu::GpuExecutor) -> usize {
    if exec.compute_capability() == (12, 1) {
        8192
    } else {
        4096
    }
}

fn load(
    exec: &std::sync::Arc<paddock_engine::gpu::GpuExecutor>,
    path: &std::path::Path,
    seats: usize,
    ctx: usize,
) -> (GgufTokenizer, Qwen4ExpGpu) {
    let (tok, mut m) = if path.is_dir() {
        let tok = GgufTokenizer::from_hf_dir(path).expect("tokenizer");
        let m = Qwen4ExpGpu::load_with_slots(exec, path, ctx, seats).expect("load");
        (tok, m)
    } else {
        let map = MappedGguf::open(path).expect("open gguf");
        let tok = GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
        drop(map);
        let m = Qwen4ExpGpu::load_gguf_with_slots(exec, path, ctx, seats).expect("load");
        (tok, m)
    };
    let headroom = exec.vram_headroom().unwrap_or(0);
    m.enable_moe_cache(headroom.saturating_sub(512 << 20))
        .expect("cache");
    (tok, m)
}

/// The pools the gate walks over (the module note): the class
/// `PADDOCK_KV_CACHE_DTYPE` names, else the class the engine serves at on
/// GB10, where a prompt's attention by groups (`attn_walk.rs`) reads those
/// alone, else the exact f16 pools; `INV_KV8` picks.
fn pools(exec: &paddock_engine::gpu::GpuExecutor) {
    if std::env::var_os("PADDOCK_KV_CACHE_DTYPE").is_some() {
        return;
    }
    let served = match std::env::var("INV_KV8").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => exec.compute_capability() == (12, 1),
    };
    if !served {
        common::qwen4exp_exact_kv();
    }
}

fn same_bits(what: &str, got: &[f32], want: &[f32]) -> bool {
    let off = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!("INV {what}: rel {:.2e}, {off} logits off", rel(got, want));
    off == 0
}

#[test]
fn packed_prompts_walk_as_they_walk_alone() {
    if !common::heavy() {
        return;
    }
    let Some(path) = std::env::var_os("QWEN4EXP_INV_MODEL").map(std::path::PathBuf::from) else {
        common::missing("QWEN4EXP_INV_MODEL");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if std::env::var_os("QWEN38FN_MOE_DEVICE").is_none() {
        unsafe { std::env::set_var("PADDOCK_MOE_HOST", "1") };
    }
    pools(&exec);
    unsafe { std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1") };
    // every finishing prompt that fits walks in one walk (no first-token
    // scheduling), so the widths below are the walks' own
    unsafe { std::env::set_var("PADDOCK_Q4X_WALK_PACK", "all") };
    let (tok, mut m) = load(&exec, &path, 3, wide_ctx(&exec));
    unsafe { std::env::remove_var("PADDOCK_NO_PREFIX_CACHE") };
    // the wide walks where the load takes them; elsewhere a walk holds 4096
    // rows at most
    let wide = m.walk_rows() == 8192;
    let budget = if wide { 8192 } else { 4096 };
    if !wide {
        let what = format!("widths {WIDE:?} (walks of 8192 rows)");
        if m.config().qwen4 && m.nvf4_experts() {
            // GB10 elects the wide walk for this load: there its widths
            // must run
            common::gb10_only(&exec, &what);
        } else {
            // only Qwen4 over NVFP4 experts was measured wide; over a GGUF's
            // k-quant experts the wide walk is the slower one
            common::not_for_this_load(&what);
        }
    }

    // `INV_PROBE=<i,..>` / `INV_WIDTHS=<w,..>` narrow a run to the walks a
    // dump-diff triage needs
    let pick = |var: &str| -> Option<Vec<usize>> {
        std::env::var(var)
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
    };
    let (probes, widths) = (pick("INV_PROBE"), pick("INV_WIDTHS"));
    let mut worst = 0.0f64;
    let mut parted = Vec::new();
    for (pi, &(text, len)) in PROBES.iter().enumerate() {
        if probes.as_ref().is_some_and(|p| !p.contains(&pi)) {
            continue;
        }
        let probe = prompt(&tok, text, len);
        let reference = m.prefill_slot(0, &probe).expect("reference");
        let mine = widths.clone().unwrap_or_else(|| {
            let past = WIDE.iter().filter(|_| wide);
            WIDTHS.iter().chain(past).copied().collect()
        });
        for &width in mine.iter().filter(|&&w| w > len) {
            // one filler up to 2100 rows, two past it (three runs a walk)
            let rest = width - len;
            let fills: Vec<Vec<u32>> = if rest > 2100 {
                vec![
                    prompt(&tok, FILLERS[0], rest / 2),
                    prompt(&tok, FILLERS[1], rest - rest / 2),
                ]
            } else {
                vec![prompt(&tok, FILLERS[0], rest)]
            };
            // past two runs the probe walks first: a walk without the
            // prefix cache stops packing when its room left falls under the
            // runs walk's floor, which a probe behind two fillers would hit
            let orders: &[bool] = if fills.len() > 1 {
                &[true]
            } else {
                &[true, false]
            };
            for &probe_first in orders {
                let mut order: Vec<Vec<u32>> = fills.clone();
                let at = if probe_first { 0 } else { order.len() };
                order.insert(at, probe.clone());
                for (slot, p) in order.iter().enumerate() {
                    m.prefill_begin(slot, p.clone()).expect("prefill_begin");
                }
                let (_, finished) = m.forward_mixed(&[], budget).expect("mixed tick");
                assert_eq!(
                    finished.len(),
                    order.len(),
                    "probe {pi} at width {width}: the walk must finish every prompt"
                );
                let got = &finished
                    .iter()
                    .find(|(s, _, _)| *s == at)
                    .expect("probe finished")
                    .1;
                let r = rel(got, &reference);
                let bits = got
                    .iter()
                    .zip(&reference)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                eprintln!(
                    "INV probe {pi} ({len} rows) width {width:>4} {}: rel {r:.2e}, {bits} logits off",
                    if probe_first { "first" } else { "last " }
                );
                worst = worst.max(r);
                if bits > 0 {
                    parted.push(format!("probe {pi} width {width} first {probe_first}"));
                }
            }
        }
    }
    eprintln!("INV worst rel {worst:.2e}; {} walks parted", parted.len());
    assert!(
        parted.is_empty(),
        "packed walks parted from their prompts' own walks: {parted:?}"
    );
}

/// A prompt walked in budget-limited spans beside a decoding rider (a busy
/// server), one that resumes on a cached prefix, and an exact re-send all
/// land on the bits of the prompt's own cold walk - the prefix cache on, so
/// spans end and resume on page boundaries, where a narrow GDN state class
/// settles in every walk. (A resume inside a DECODED reply is another class
/// by design: decode ticks are not prompt walks.) Where a load walks 8192
/// rows its span beside riders is still 4096 (`chunk_rows`), so a prompt
/// between the two is one walk on an idle server and two spans on a busy
/// one: that pair is held to the same bits too.
#[test]
fn split_and_resumed_prompts_walk_as_one() {
    if !common::heavy() {
        return;
    }
    let Some(path) = std::env::var_os("QWEN4EXP_INV_MODEL").map(std::path::PathBuf::from) else {
        common::missing("QWEN4EXP_INV_MODEL");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    if std::env::var_os("QWEN38FN_MOE_DEVICE").is_none() {
        unsafe { std::env::set_var("PADDOCK_MOE_HOST", "1") };
    }
    pools(&exec);
    unsafe { std::env::remove_var("PADDOCK_Q4X_WALK_PACK") };
    // the cold references, cache off: each prompt in one walk
    unsafe { std::env::set_var("PADDOCK_NO_PREFIX_CACHE", "1") };
    let (tok, mut m) = load(&exec, &path, 3, wide_ctx(&exec));
    unsafe { std::env::remove_var("PADDOCK_NO_PREFIX_CACHE") };
    // past the QSA line (2051 visible tokens): its spans there and its
    // re-send are small walks at depth, which QSA serves
    let whole = prompt(&tok, PROBES[0].0, 3000);
    let head = prompt(&tok, FILLERS[0], 611);
    let mut longer = head.clone();
    longer.extend(prompt(&tok, FILLERS[1], 433));
    let rider = prompt(&tok, PROBES[1].0, 64);
    let ref_whole = m.prefill_slot(0, &whole).expect("whole");
    let ref_longer = m.prefill_slot(0, &longer).expect("longer");
    // where the load walks 8192 rows: a prompt of one such walk, longer
    // than the span it gets beside a rider (a text of its own, so that the
    // cache-on instance reads it cold)
    let wide = m.walk_rows() == 8192;
    let long = prompt(&tok, PROBES[2].0, 6000);
    let ref_long = wide.then(|| m.prefill_slot(0, &long).expect("long"));
    drop(m);

    // the same prompts on a cache-on instance
    let (_, mut m) = load(&exec, &path, 3, wide_ctx(&exec));
    let mut ok = true;
    // a busy server: the rider decodes every tick, the prompt walks in
    // spans of at most 200 rows
    let first = m.prefill_slot(1, &rider).expect("rider");
    m.prefill_begin(0, whole.clone()).expect("prefill_begin");
    let mut cur = first
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut ticks = 0;
    let chunked = loop {
        let decodes = vec![(1usize, cur, m.slot_position(1) as u32)];
        let (logits, finished) = m.forward_mixed(&decodes, 200).expect("mixed tick");
        ticks += 1;
        cur = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        if let Some((_, l, _)) = finished.into_iter().find(|f| f.0 == 0) {
            break l;
        }
        assert!(ticks < 1000, "the prompt never finished");
    };
    ok &= same_bits(
        &format!("{} rows in {ticks} spans beside a rider", whole.len()),
        &chunked,
        &ref_whole,
    );
    // an exact re-send resumes at its deepest cut
    let again = m.prefill_slot(2, &whole).expect("re-send");
    let reused = m.take_prefill_reused(2);
    ok &= same_bits(&format!("re-send resumed at {reused}"), &again, &ref_whole);
    // a longer prompt over a cached head resumes at the head's deepest cut
    let _ = m.prefill_slot(2, &head).expect("head");
    let resumed = m.prefill_slot(0, &longer).expect("longer");
    let reused = m.take_prefill_reused(0);
    assert!(
        reused > 0,
        "the longer prompt did not resume on the cached head"
    );
    ok &= same_bits(
        &format!("{} rows resumed at {reused}", longer.len()),
        &resumed,
        &ref_longer,
    );
    if let Some(ref_long) = ref_long {
        // the rider still decodes; the prompt takes the lane's own span
        let span = m.prefill_tick_cap(1);
        assert!(span < long.len(), "a span of {span} rows holds the prompt");
        m.prefill_begin(0, long.clone()).expect("prefill_begin");
        let mut ticks = 0;
        let chunked = loop {
            let decodes = vec![(1usize, cur, m.slot_position(1) as u32)];
            let (logits, finished) = m.forward_mixed(&decodes, span).expect("mixed tick");
            ticks += 1;
            cur = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            if let Some((_, l, _)) = finished.into_iter().find(|f| f.0 == 0) {
                break l;
            }
            assert!(ticks < 1000, "the long prompt never finished");
        };
        ok &= same_bits(
            &format!("{} rows in {ticks} spans beside a rider", long.len()),
            &chunked,
            &ref_long,
        );
    }
    assert!(ok, "a split or resumed prompt parted from its cold walk");
}
