use super::*;

#[test]
fn sampled_stop_is_counted_but_never_emitted_or_added_to_history() {
    for immediate in [false, true] {
        let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let metrics = Arc::new(EngineMetrics::default());
        let mut slot = Slot::new(
            GenRequest {
                prompt: vec![7, 8],
                max_tokens: 8,
                sampler: SamplingParams::default(),
                stop_tokens: vec![42],
                events,
                mm_chunks: None,
                constraint: None,
                logprobs: None,
                submitted: None,
                canvas_read: None,
                user_turn: false,
                background: false,
            },
            metrics.clone(),
        );
        if !immediate {
            assert!(slot.accept(10, None));
            assert!(matches!(
                rx.try_recv(),
                Ok(TokenEvent::Token { id: 10, .. })
            ));
        }
        assert!(!slot.accept(42, None));
        let TokenEvent::Done(FinishReason::Stop, stats) = rx.try_recv().unwrap() else {
            panic!("missing stop")
        };
        assert_eq!(stats.terminal_tokens(), 1);
        assert_eq!(
            metrics.tokens_generated.load(Relaxed),
            if immediate { 1 } else { 2 }
        );
        assert!(!slot.history.contains(&42));
        assert!(rx.try_recv().is_err());
    }
}

#[test]
fn length_finish_does_not_invent_a_terminal_token() {
    let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let metrics = Arc::new(EngineMetrics::default());
    let mut slot = Slot::new(
        GenRequest {
            prompt: vec![7],
            max_tokens: 1,
            sampler: SamplingParams::default(),
            stop_tokens: vec![42],
            events,
            mm_chunks: None,
            constraint: None,
            logprobs: None,
            submitted: None,
            canvas_read: None,
            user_turn: false,
            background: false,
        },
        metrics.clone(),
    );
    assert!(!slot.accept(10, None));
    assert!(matches!(
        rx.try_recv(),
        Ok(TokenEvent::Token { id: 10, .. })
    ));
    let TokenEvent::Done(FinishReason::Length, stats) = rx.try_recv().unwrap() else {
        panic!("missing length finish")
    };
    assert_eq!(stats.terminal_tokens(), 0);
    assert_eq!(metrics.tokens_generated.load(Relaxed), 1);
}

struct DeferringSpec {
    deferred: bool,
    cap: Option<usize>,
}
impl Generator for DeferringSpec {
    fn reset(&mut self) {}
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        panic!("policy test performs no inference")
    }
    fn vocab(&self) -> usize {
        2
    }
    fn spec_live_cap(&self) -> usize {
        4
    }
    fn spec_fixed_draft_depth(&self) -> Option<usize> {
        Some(15)
    }
    fn spec_deferred(&self) -> bool {
        self.deferred
    }
    fn spec_batch_draft_budget(&self, live: usize) -> Option<usize> {
        (live == 4).then_some(self.cap).flatten()
    }
}

#[test]
fn backend_spec_budget_defers_and_resumes_without_changing_capacity() {
    let mut g = DeferringSpec {
        deferred: false,
        cap: None,
    };
    assert_eq!(backend_spec_k_budget(&g, 0), 0);
    for live in 1..=4 {
        assert_eq!(backend_spec_k_budget(&g, live), 15);
    }
    assert_eq!(backend_spec_k_budget(&g, 5), 0);
    g.deferred = true;
    for live in 0..=5 {
        assert_eq!(backend_spec_k_budget(&g, live), 0);
    }
    assert_eq!(g.spec_live_cap(), 4);
    g.deferred = false;
    assert_eq!(backend_spec_k_budget(&g, 3), 15);
    g.cap = Some(7);
    assert_eq!(backend_spec_k_budget(&g, 4), 7);
    assert_eq!(backend_spec_k_budget(&g, 3), 15);
    g.cap = Some(31);
    assert_eq!(backend_spec_k_budget(&g, 4), 15);
    g.cap = Some(0);
    assert_eq!(backend_spec_k_budget(&g, 4), 0);
    g.cap = Some(7);
    g.deferred = true;
    assert_eq!(backend_spec_k_budget(&g, 4), 0);
}

#[test]
fn speculation_waits_for_encoder_and_prefill_publication() {
    let make = || {
        let (events, _rx) = tokio::sync::mpsc::unbounded_channel();
        Slot::new(
            GenRequest {
                prompt: vec![1, 2],
                max_tokens: 8,
                sampler: SamplingParams::default(),
                stop_tokens: Vec::new(),
                events,
                mm_chunks: None,
                constraint: None,
                logprobs: None,
                submitted: None,
                canvas_read: None,
                user_turn: false,
                background: false,
            },
            Arc::new(EngineMetrics::default()),
        )
    };
    let mut slots = vec![Some(make()), Some(make()), None, Some(make())];
    let mut chunking = std::collections::HashSet::new();
    // Encoder has taken mm, but is not yet a chunked prompt. This exact
    // state incorrectly entered target verification at KV position zero.
    assert!(spec_live_slots(&slots, &chunking).is_empty());
    slots[1].as_mut().unwrap().prefilled = true;
    assert_eq!(spec_live_slots(&slots, &chunking), [1]);
    chunking.insert(0);
    assert_eq!(spec_live_slots(&slots, &chunking), [1]);
    // Publish an image prompt: real KV cursor can exceed token history.
    let s = slots[0].as_mut().unwrap();
    s.prefilled = true;
    s.pos = 576;
    assert_eq!(spec_live_slots(&slots, &chunking), [1]);
    chunking.remove(&0);
    assert_eq!(spec_live_slots(&slots, &chunking), [0, 1]);
}

/// A generator whose multimodal prefill runs a row count deliberately
/// unrelated to the prompt's token count - which is what a picture does:
/// one `<image>` chunk becomes hundreds or thousands of rows.
struct Stub {
    mm_rows: usize,
}

impl Generator for Stub {
    fn reset(&mut self) {}
    fn forward(&mut self, _token: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0.0, 1.0])
    }
    fn vocab(&self) -> usize {
        2
    }
    fn forward_prefill_stream(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, GenError> {
        Ok(vec![0.0, 1.0])
    }
    fn forward_multimodal(
        &mut self,
        _chunks: &[MmChunk],
    ) -> Result<Option<(Vec<f32>, usize)>, GenError> {
        Ok(Some((vec![0.0, 1.0], self.mm_rows)))
    }
}

/// Run one request through the serial loop and return the `rows` its
/// `Prefilled` event carried (None = it never sent one).
fn serial_prefilled_rows(mm_rows: usize, prompt: Vec<u32>, mm: bool) -> Option<u32> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let metrics = EngineMetrics::default();
    let mut g = Stub { mm_rows };
    run_request(
        &mut g,
        GenRequest {
            prompt,
            max_tokens: 1,
            sampler: SamplingParams::default(),
            stop_tokens: Vec::new(),
            events: tx,
            mm_chunks: mm.then(|| {
                vec![MmChunk::Image {
                    rgb: Vec::new(),
                    w: 0,
                    h: 0,
                }]
            }),
            constraint: None,
            logprobs: None,
            submitted: None,
            canvas_read: None,
            user_turn: false,
            background: false,
        },
        &metrics,
    );
    while let Ok(ev) = rx.try_recv() {
        if let TokenEvent::Prefilled { rows, .. } = ev {
            return Some(rows);
        }
    }
    None
}

/// A serial-engine image request must bill the rows the engine
/// prefilled, not the text it was tokenized from. The relationship - not a
/// magic number - is what this pins: whatever `forward_multimodal` reports
/// having run is what reaches the client.
#[test]
fn a_serial_image_request_bills_the_rows_the_engine_prefilled() {
    // 3 text tokens around a picture that expands to 1471 rows (the
    // qwen35 measurement from the task); the client must see 1471.
    assert_eq!(serial_prefilled_rows(1471, vec![7, 8, 9], true), Some(1471));
    // and it tracks the engine, so a different picture reports differently
    assert_eq!(serial_prefilled_rows(283, vec![7, 8, 9], true), Some(283));
}

/// The text lane keeps reporting its token count - the same number the
/// caller already tokenized, so adding the event changed nothing there.
#[test]
fn a_serial_text_request_bills_its_prompt_tokens() {
    assert_eq!(
        serial_prefilled_rows(0, vec![1, 2, 3, 4, 5], false),
        Some(5)
    );
}
