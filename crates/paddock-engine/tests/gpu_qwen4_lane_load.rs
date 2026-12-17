//! Qwen4's decode lane (gpu_model/qwen4exp/forward/lane.rs) at the model's
//! load and drop. The lane only adds speed: a load that cannot build it serves
//! without it - here because the pack's table of
//! streams with a bf16 K-split plane of their own is full. And a load dropped
//! while a prompt span walks on the span's stream waits for the walk before
//! its planes go back to the device's pool: the pool hands them back to the
//! system at the next synchronize, and the walk would then read and write
//! unmapped memory - an illegal address, which every later call on the
//! context reports too.
//!
//! Heavy: `QWEN4_FP8_DIR=<the NVFP4 checkpoint's dir>`. GB10 only, the one
//! board that builds the lane: elsewhere the gate says so and skips, as it
//! does over a load the lane is not built for (`lane_load`).

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use paddock_engine::generator::Generator;
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu;
use paddock_tokenizer::GgufTokenizer;

const TEXT: &str = "The Roman Empire was the post-Republican state of ancient Rome. It is \
    generally understood to mean the period and territory ruled by the Romans following \
    Octavian's assumption of sole rule under the Principate in 27 BC. Explain, step by step, \
    how its provinces were governed and taxed.";

/// Prompt rows a span takes beside a lane: a walk of them runs for a good part
/// of a second.
const SPAN: usize = 8192;
/// A context that holds more.
const CTX: usize = 16384;

/// One load at a time: each plans its KV pool against what the device has
/// left, and the pack's tables of streams are the process's.
static ONE: Mutex<()> = Mutex::new(());

/// The checkpoint and the device, where the gates can run.
fn setup() -> Option<(PathBuf, Arc<GpuExecutor>)> {
    if !common::heavy() {
        return None;
    }
    let Some(dir) = std::env::var_os("QWEN4_FP8_DIR").map(PathBuf::from) else {
        common::missing("QWEN4_FP8_DIR");
        return None;
    };
    let exec = common::gpu_arc()?;
    if exec.compute_capability() != (12, 1) {
        common::not_on_this_device("the decode lane (built on GB10 alone, lane_on)");
        return None;
    }
    Some((dir, exec))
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

/// `m` still reads a prompt: 256 tokens of `toks`, to finite logits.
fn reads(m: &mut Qwen4ExpGpu, toks: impl Iterator<Item = u32>) {
    m.prefill_begin(0, toks.take(256).collect())
        .expect("admit slot 0");
    for _ in 0..8 {
        let (_, fin) = m.forward_mixed(&[], 4096).expect("mixed tick");
        if let Some((_, last, _)) = fin.into_iter().find(|f| f.0 == 0) {
            assert!(
                last.iter().all(|x| x.is_finite()),
                "the prompt's last logits are not all finite"
            );
            return;
        }
    }
    panic!("the prompt never finished")
}

#[test]
fn a_lane_that_cannot_be_built_leaves_the_load_without_one() {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((dir, exec)) = setup() else {
        return;
    };
    // the pack keeps a K-split plane of their own for eight streams: four
    // forks take them all, a compute and a side stream each
    let forks: Vec<GpuExecutor> = (0..4)
        .map(|_| {
            let f = exec.fork_stream().expect("fork");
            assert!(
                f.bf16ks_own_planes(true).expect("a plane of its own"),
                "the pack has no slot 1178"
            );
            f
        })
        .collect();
    let m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2);
    for f in &forks {
        f.bf16ks_own_planes(false).expect("let the plane go");
    }
    let mut m = m.expect("a load whose lane cannot be built");
    if !lane_load(&m) {
        return;
    }
    assert!(
        !m.supports_span_lane(),
        "the load has a lane, though the table had no room for its streams"
    );
    reads(&mut m, 1000..);
    drop(m);
    exec.trim_mem_pool();
    // with room in the table again, a load has its lane
    let m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2).expect("load checkpoint");
    assert!(
        m.supports_span_lane(),
        "the load built no decode lane, though it is one the lane is built for"
    );
}

/// The planes of a walk of 8192 rows only save time as well, and less than the
/// lane: a KV pool that needs their memory gets it, and the load walks 4096 rows
/// beside its lane. The budget goes down from what a load held, a GiB at a time:
/// those planes are three over the narrower walk's.
#[test]
fn a_pool_that_needs_the_wide_walks_memory_gets_it() {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((dir, exec)) = setup() else {
        return;
    };
    let m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2).expect("load checkpoint");
    if !lane_load(&m) {
        return;
    }
    assert_eq!(m.walk_rows(), 8192, "a load with memory to spare");
    let held = exec.process_mem_used().expect("the driver's reading");
    drop(m);
    for less in 0..5 {
        exec.trim_mem_pool();
        exec.set_vram_budget(held - (less << 30));
        let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2)
            .unwrap_or_else(|e| panic!("{less} GiB less than a load held: {e}"));
        assert!(m.supports_span_lane(), "the lane went before the wide walk");
        if m.walk_rows() == 4096 {
            reads(&mut m, 1000..);
            return;
        }
    }
    panic!("no budget took the wide walk's planes");
}

#[test]
fn a_load_dropped_mid_span_waits_for_its_walk() {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let Some((dir, exec)) = setup() else {
        return;
    };
    let tok = GgufTokenizer::from_hf_dir(&dir).expect("tokenizer");
    let prompt = tok.encode(&TEXT.repeat(180)).expect("encode");
    assert!(prompt.len() > SPAN, "a prompt of {} tokens", prompt.len());
    for round in 0..2 {
        let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, CTX, 2).expect("load checkpoint");
        if !lane_load(&m) {
            return;
        }
        assert!(
            m.supports_span_lane(),
            "the load built no decode lane, though it is one the lane is built for"
        );
        m.prefill_begin(0, prompt.clone()).expect("admit slot 0");
        assert!(
            m.unified_span_launch(SPAN, &[]).expect("launch"),
            "nothing to launch"
        );
        assert!(
            !m.unified_span_done(),
            "round {round}: the span's walk was done before the drop - nothing to gate"
        );
        drop(m);
        // what the load held goes back to the system, then every stream drains
        exec.trim_mem_pool();
        if let Err(e) = exec.device_sync() {
            panic!("round {round}: the device after a drop mid-span: {e}");
        }
    }
    // and the context still walks a prompt
    let mut m = Qwen4ExpGpu::load_with_slots(&exec, &dir, 8192, 2).expect("load checkpoint");
    reads(&mut m, prompt.into_iter());
}
