use super::*;
use std::collections::VecDeque;

/// Pipe-capable stub: scripted tick ids, strict depth accounting. Any
/// `forward` call while the pipe works is a bug (the branch must never
/// mix paths), so it panics.
struct PipeStub {
    script: Vec<u32>,
    enqueued: usize,
    inflight: VecDeque<u32>,
    begin_positions: Vec<u32>,
    next_calls: usize,
    drain_calls: usize,
    fail_begin: bool,
    forward_calls: usize,
}

impl PipeStub {
    fn new(script: Vec<u32>, fail_begin: bool) -> Self {
        Self {
            script,
            enqueued: 0,
            inflight: VecDeque::new(),
            begin_positions: Vec::new(),
            next_calls: 0,
            drain_calls: 0,
            fail_begin,
            forward_calls: 0,
        }
    }
}

impl Generator for PipeStub {
    fn reset(&mut self) {}
    fn forward(&mut self, token: u32) -> Result<Vec<f32>, GenError> {
        if !self.fail_begin {
            panic!("host forward during an available pipe");
        }
        self.forward_calls += 1;
        // argmax follows the fed token so the fallback loop is observable:
        // token 1 -> [1, 0] -> argmax 0; token 0 -> [0, 1] -> argmax 1
        Ok(if token == 1 {
            vec![1.0, 0.0]
        } else {
            vec![0.0, 1.0]
        })
    }
    fn vocab(&self) -> usize {
        2
    }
    fn forward_prefill_stream(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, GenError> {
        Ok(vec![0.0, 1.0]) // token 0 = argmax = 1
    }
    fn supports_decode_pipe(&self) -> bool {
        true
    }
    fn decode_pipe_begin(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> Result<(), GenError> {
        if self.fail_begin {
            return Err(GenError::Backend("no batch state".into()));
        }
        assert_eq!((tokens.len(), positions.len(), plans.len()), (1, 1, 1));
        assert!(matches!(plans[0], RowSample::Device(_)));
        self.begin_positions.push(positions[0]);
        self.inflight.push_back(self.script[self.enqueued]);
        self.enqueued += 1;
        Ok(())
    }
    fn decode_pipe_next(&mut self, plans: &[RowSample]) -> Result<Vec<u32>, GenError> {
        assert_eq!(plans.len(), 1);
        assert!(matches!(plans[0], RowSample::Device(_)));
        self.next_calls += 1;
        self.inflight.push_back(self.script[self.enqueued]);
        self.enqueued += 1;
        Ok(vec![self.inflight.pop_front().expect("in-flight tick")])
    }
    fn decode_pipe_drain(&mut self) -> Result<Vec<u32>, GenError> {
        self.drain_calls += 1;
        assert_eq!(
            self.inflight.len(),
            1,
            "drain expects exactly one in-flight tick"
        );
        Ok(vec![self.inflight.pop_front().expect("in-flight tick")])
    }
}

fn run(g: &mut PipeStub, max_tokens: usize, stop: Vec<u32>) -> (Vec<u32>, Option<FinishReason>) {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let metrics = EngineMetrics::default();
    run_request(
        g,
        GenRequest {
            prompt: vec![7, 8, 9],
            max_tokens,
            sampler: SamplingParams::default(), // greedy => device-plannable
            stop_tokens: stop,
            events: tx,
            mm_chunks: None,
            constraint: None,
            logprobs: None,
            submitted: None,
            canvas_read: None,
            user_turn: false,
            background: false,
        },
        &metrics,
    );
    let mut toks = Vec::new();
    let mut fin = None;
    let mut terminal_tokens = 0;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            TokenEvent::Token { id, .. } => toks.push(id),
            TokenEvent::Done(r, stats) => {
                fin = Some(r);
                terminal_tokens = stats.terminal_tokens();
            }
            TokenEvent::Error(e) => panic!("engine error: {e:?}"),
            _ => {}
        }
    }
    assert_eq!(
        metrics.tokens_generated.load(Relaxed) as usize,
        toks.len() + terminal_tokens
    );
    assert_eq!(
        terminal_tokens,
        usize::from(fin == Some(FinishReason::Stop))
    );
    (toks, fin)
}

/// Length finish: token 0 off the prefill logits, then exactly `want`
/// ticks - the last collected by drain, none wasted past it.
#[test]
fn pipe_runs_exactly_want_ticks_and_finishes_length() {
    let mut g = PipeStub::new(vec![10, 11, 12, 13, 99], false);
    let (toks, fin) = run(&mut g, 5, vec![]);
    assert_eq!(toks, vec![1, 10, 11, 12, 13]);
    assert_eq!(fin, Some(FinishReason::Length));
    assert_eq!(g.begin_positions, vec![3]); // = prompt rows
    assert_eq!(g.enqueued, 4); // want = max_tokens - 1
    assert_eq!((g.next_calls, g.drain_calls), (3, 1));
    assert!(g.inflight.is_empty(), "nothing left in flight");
}

/// A stop id lands one tick late by construction - the already-enqueued
/// overshoot tick must be drained and discarded, not emitted.
#[test]
fn pipe_stop_drains_the_overshoot_tick() {
    let mut g = PipeStub::new(vec![10, 11, 12, 13, 99], false);
    let (toks, fin) = run(&mut g, 5, vec![11]);
    assert_eq!(toks, vec![1, 10]); // 11 is the stop, never emitted
    assert_eq!(fin, Some(FinishReason::Stop));
    assert_eq!(g.enqueued, 3); // begin + 2 nexts when the stop surfaced
    assert_eq!(g.drain_calls, 1); // the discarded overshoot tick
    assert!(g.inflight.is_empty());
}

/// A backend that reports the capability but can't begin (serial VRAM
/// fallback without its batched state) must finish on the host loop.
#[test]
fn pipe_begin_failure_falls_back_to_the_host_loop() {
    let mut g = PipeStub::new(vec![], true);
    let (toks, fin) = run(&mut g, 3, vec![]);
    // token 0 = 1 (prefill logits), then forward(1) -> 0, forward(0) -> 1
    assert_eq!(toks, vec![1, 0, 1]);
    assert_eq!(fin, Some(FinishReason::Length));
    assert_eq!(g.forward_calls, 2); // no trailing wasted forward
}

#[test]
fn immediate_and_fallback_stops_are_counted_without_lookahead() {
    let mut g = PipeStub::new(vec![10], false);
    assert_eq!(run(&mut g, 5, vec![1]), (vec![], Some(FinishReason::Stop)));
    assert_eq!(g.enqueued, 0);
    let mut g = PipeStub::new(vec![], true);
    assert_eq!(run(&mut g, 5, vec![0]), (vec![1], Some(FinishReason::Stop)));
    assert_eq!(g.forward_calls, 1);
}
