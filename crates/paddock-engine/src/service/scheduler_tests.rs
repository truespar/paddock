//! Scheduler tests through `run_batched` and its failure paths: admission
//! against cache-only pool pages, and what a failed tick leaves of the
//! prompts beside it.

use super::*;

struct CachedPool {
    waves: Vec<usize>,
    reclaimable: usize,
}
impl Generator for CachedPool {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        2
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0., 1.])
    }
    fn pool_free_blocks(&self) -> Option<usize> {
        Some(0)
    }
    fn pool_admission_blocks(&self) -> Option<usize> {
        Some(self.reclaimable)
    }
    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GenError> {
        self.waves.push(items.len());
        Ok(items.iter().map(|_| vec![0., 1.]).collect())
    }
}

#[test]
fn cache_only_pages_allow_concurrent_admission_but_active_pages_do_not() {
    for (reclaimable, expected) in [(128, vec![2]), (0, vec![1, 1])] {
        let (send, requests) = std::sync::mpsc::channel();
        let mut receivers = Vec::new();
        for _ in 0..2 {
            let (events, receiver) = tokio::sync::mpsc::unbounded_channel();
            receivers.push(receiver);
            send.send(GenRequest {
                prompt: vec![0; 16],
                max_tokens: 1,
                sampler: SamplingParams::default(),
                stop_tokens: vec![],
                events,
                mm_chunks: None,
                constraint: None,
                logprobs: None,
                submitted: None,
                canvas_read: None,
                user_turn: false,
                background: false,
            })
            .unwrap();
        }
        drop(send);
        let mut generator = CachedPool {
            waves: Vec::new(),
            reclaimable,
        };
        run_batched(
            &mut generator,
            &requests,
            2,
            2,
            &Arc::new(EngineMetrics::default()),
            &ShutdownCtl::new(),
            None,
        );
        assert_eq!(generator.waves, expected);
        assert_eq!(
            generator.pool_free_blocks(),
            Some(0),
            "do not falsify occupancy"
        );
        for mut receiver in receivers {
            let mut completed = false;
            while let Ok(event) = receiver.try_recv() {
                assert!(!matches!(event, TokenEvent::Error(_)));
                completed |= matches!(event, TokenEvent::Done(..));
            }
            assert!(completed);
        }
    }
}

/// Records the slots whose chunked prefill the scheduler dropped.
struct Aborts(Vec<usize>);
impl Generator for Aborts {
    fn reset(&mut self) {}
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        panic!("no inference")
    }
    fn vocab(&self) -> usize {
        2
    }
    fn prefill_abort(&mut self, slot: usize) -> bool {
        self.0.push(slot);
        true
    }
}

#[test]
fn failing_stuck_chunks_drops_them_in_the_backend_too() {
    let mut receivers = Vec::new();
    let mut slots: Vec<Option<Slot>> = (0..3)
        .map(|_| {
            let (events, rx) = tokio::sync::mpsc::unbounded_channel();
            receivers.push(rx);
            Some(Slot::new(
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
            ))
        })
        .collect();
    slots[2] = None;
    // every live slot is chunking, so there is no decode row to preempt
    let mut chunking: std::collections::HashSet<usize> = [0, 1].into();
    let mut preempted = Vec::new();
    let mut g = Aborts(Vec::new());
    preempt_or_fail(
        &mut g,
        &mut slots,
        &mut preempted,
        &mut chunking,
        &mut Vec::new(),
        false,
        &EngineMetrics::default(),
    );
    g.0.sort_unstable();
    // the backend's queue must lose them too: left there, the next prompt
    // on either slot is refused as "already has a chunked prefill"
    assert_eq!(g.0, [0, 1]);
    assert!(chunking.is_empty());
    assert!(preempted.is_empty());
    assert!(slots.iter().all(Option::is_none));
    for rx in &mut receivers[..2] {
        assert!(matches!(rx.try_recv(), Ok(TokenEvent::Error(_))));
    }
}

/// A failed round had landed a span and launched the next, which holds the
/// slots it walks.
struct Turned {
    spans: Vec<Vec<usize>>,
    dropped: Vec<usize>,
}
impl Generator for Turned {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        2
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        panic!("nothing decodes")
    }
    fn prefill_abort(&mut self, slot: usize) -> bool {
        self.dropped.push(slot);
        !self.unified_span_live()
    }
    fn supports_span_lane(&self) -> bool {
        true
    }
    fn unified_span_live(&self) -> bool {
        !self.spans.is_empty()
    }
    fn unified_span_finish(&mut self) -> Result<Vec<(usize, FinishSample, usize)>, GenError> {
        let fins = self.spans.remove(0).into_iter();
        Ok(fins
            .map(|k| (k, FinishSample::Logits(vec![0., 1.]), 2))
            .collect())
    }
}

#[test]
fn a_failed_tick_ends_the_span_it_launched_too() {
    let mut g = Turned {
        spans: vec![vec![0], vec![2]],
        dropped: Vec::new(),
    };
    let mut chunking: std::collections::HashSet<usize> = [0, 1, 2].into();
    let mut mm_encoding = std::collections::HashSet::new();
    let mut mix_deferred: Vec<DeferredFinish> = Vec::new();
    let e = GenError::Backend("the round".into());
    fail_all(
        &mut g,
        &mut [],
        &mut chunking,
        &mut mm_encoding,
        &mut mix_deferred,
        &e,
    );
    // no span holds the prompt that neither finished
    assert!(g.spans.is_empty() && chunking.is_empty());
    assert_eq!(g.dropped, [1]);
}

/// Reads a row of every queued prompt in a mixed tick, or with `lane` in a
/// span that is over after one tick beside it, and answers each decode row
/// with its own token; a picture prompt goes to an encoder that holds it for
/// four steps. Its first plain tick fails, and the held request comes in
/// then.
#[derive(Default)]
struct Failing {
    /// slot, prompt, rows read
    queue: Vec<(usize, Vec<u32>, usize)>,
    /// every prompt it was asked to read, in order
    begun: Vec<Vec<u32>>,
    /// the slot whose picture the encoder holds, the steps it still takes, and
    /// the rows it makes
    encoder: Option<(usize, usize, usize)>,
    /// the encoder drops nothing it holds: `prefill_abort`'s "not now"
    encoder_keeps: bool,
    /// it is through with a picture in one step
    encoder_quick: bool,
    /// the tick fails for want of pool pages, not for good
    pool_short: bool,
    held: Option<(std::sync::mpsc::Sender<GenRequest>, GenRequest)>,
    lane: bool,
    /// the client that hangs up during the first tick beside a span, which goes
    /// on for one more
    hangs_up: Option<tokio::sync::mpsc::UnboundedReceiver<TokenEvent>>,
    /// the first span finds no pool pages
    span_short: bool,
    /// the spans launched
    spans: usize,
    /// a span in flight, and whether it is over
    span: Option<bool>,
    /// the rows stand aside for a span (`Generator::span_stands_aside`)
    aside: bool,
    /// when the span in flight was launched, and how long after their
    /// launches the spans had a tick beside them
    launched: Option<std::time::Instant>,
    beside: Vec<std::time::Duration>,
}

/// Logits with `t` alone in them.
fn only(t: u32) -> Vec<f32> {
    let mut l = vec![0.; 4];
    l[t as usize] = 1.;
    l
}

impl Failing {
    /// A row of every prompt; those then read, as (slot, prompt, rows).
    fn read(&mut self) -> Vec<(usize, Vec<u32>, usize)> {
        self.queue.iter_mut().for_each(|q| q.2 += 1);
        let (done, left) = std::mem::take(&mut self.queue)
            .into_iter()
            .partition(|q| q.2 == q.1.len());
        self.queue = left;
        done
    }
}

impl Generator for Failing {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        4
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        panic!("one stream at a time")
    }
    fn forward_batch(&mut self, tokens: &[u32], _: &[u32]) -> Result<Vec<f32>, GenError> {
        if self.span == Some(false)
            && let Some(t) = self.launched.take()
        {
            self.beside.push(t.elapsed());
        }
        self.span = self.span.map(|_| self.hangs_up.take().is_none());
        if let Some((tx, req)) = self.held.take() {
            tx.send(req).unwrap();
            return Err(if self.pool_short {
                GenError::PoolExhausted
            } else {
                GenError::Backend("the tick that fails".into())
            });
        }
        Ok(tokens.iter().flat_map(|&t| only(t)).collect())
    }
    fn supports_chunked_prefill(&self) -> bool {
        true
    }
    fn supports_chunked_multimodal(&self) -> bool {
        true
    }
    fn supports_mm_slots(&self) -> bool {
        true
    }
    fn prefill_begin(&mut self, slot: usize, tokens: Vec<u32>) -> Result<(), GenError> {
        self.begun.push(tokens.clone());
        self.queue.push((slot, tokens, 0));
        Ok(())
    }
    fn prefill_begin_multimodal(
        &mut self,
        items: Vec<(usize, Vec<MmChunk>)>,
    ) -> Vec<(usize, crate::generator::MmAdmit)> {
        let admit = |(k, chunks): (usize, Vec<MmChunk>)| {
            let rows = match &chunks[..] {
                [MmChunk::Text(rows)] => rows.len(),
                _ => panic!("a picture is a run of rows here"),
            };
            self.encoder = Some((k, if self.encoder_quick { 1 } else { 4 }, rows));
            (k, crate::generator::MmAdmit::Encoding)
        };
        items.into_iter().map(admit).collect()
    }
    fn encoding_pending(&self) -> bool {
        self.encoder.is_some()
    }
    fn encode_step(&mut self) -> Vec<(usize, crate::generator::MmAdmit)> {
        let Some((k, left, rows)) = self.encoder else {
            return Vec::new();
        };
        self.encoder = (left > 1).then_some((k, left - 1, rows));
        if left > 1 {
            return Vec::new();
        }
        // a picture is answered with token 1
        let logits = only(1);
        vec![(k, crate::generator::MmAdmit::Prefilled { logits, rows })]
    }
    fn prefill_abort(&mut self, slot: usize) -> bool {
        let n = self.queue.len();
        // (a span in flight holds its slots)
        if self.span.is_none() {
            self.queue.retain(|q| q.0 != slot);
        }
        let encoding = self.encoder.is_some_and(|e| e.0 == slot) && !self.encoder_keeps;
        if encoding {
            self.encoder = None;
        }
        self.queue.len() < n || encoding
    }
    fn forward_mixed(
        &mut self,
        decodes: &[(usize, u32, u32)],
        _: usize,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>, usize)>), GenError> {
        let fins = self.read().into_iter().map(|(k, p, n)| (k, only(p[0]), n));
        Ok((
            decodes.iter().flat_map(|d| only(d.1)).collect(),
            fins.collect(),
        ))
    }
    fn supports_span_lane(&self) -> bool {
        self.lane
    }
    fn span_stands_aside(&self) -> bool {
        self.aside
    }
    fn unified_span_launch(
        &mut self,
        _: usize,
        _: &[(usize, RowSample)],
    ) -> Result<bool, GenError> {
        if std::mem::take(&mut self.span_short) {
            return Err(GenError::PoolExhausted);
        }
        self.span = (!self.queue.is_empty()).then_some(false);
        self.spans += usize::from(self.span.is_some());
        self.launched = self.span.map(|_| std::time::Instant::now());
        Ok(self.span.is_some())
    }
    fn unified_span_done(&self) -> bool {
        self.span != Some(false)
    }
    fn unified_span_live(&self) -> bool {
        self.span.is_some()
    }
    fn unified_span_finish(&mut self) -> Result<Vec<(usize, FinishSample, usize)>, GenError> {
        if self.span.take().is_none() {
            return Ok(Vec::new());
        }
        let fins = self.read().into_iter();
        Ok(fins
            .map(|(k, p, n)| (k, FinishSample::Logits(only(p[0])), n))
            .collect())
    }
}

/// The tokens a request was sent, and whether it heard of an error.
pub(super) fn heard(rx: &mut tokio::sync::mpsc::UnboundedReceiver<TokenEvent>) -> (Vec<u32>, bool) {
    let mut said = Vec::new();
    let mut failed = false;
    while let Ok(event) = rx.try_recv() {
        match event {
            TokenEvent::Token { id, .. } => said.push(id),
            TokenEvent::Error(_) => failed = true,
            _ => {}
        }
    }
    (said, failed)
}

/// `g`'s first plain tick fails while the first slot's prompt is still being
/// read - by the queue, or as a `picture` by the encoder: it is four rows long
/// and the second slot's one. Both requests hear of it. The request that
/// comes in as the tick fails is answered with its own prompt, whatever slot
/// it gets, and the first one hears nothing after the error.
fn fail_a_tick(mut g: Failing, picture: bool) {
    let (send, requests) = std::sync::mpsc::channel();
    let (mut beside, mut rx_beside) = request(vec![1; 4], 2, false);
    if picture {
        beside.mm_chunks = Some(vec![MmChunk::Text(vec![1; 4])]);
    }
    let (decoding, mut rx_decoding) = request(vec![2], 8, false);
    let (next, mut rx_next) = request(vec![3; 2], 2, false);
    send.send(beside).unwrap();
    send.send(decoding).unwrap();
    g.held = Some((send.clone(), next));
    drop(send);
    run_batched(
        &mut g,
        &requests,
        2,
        4,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    let (said, failed) = heard(&mut rx_beside);
    assert!(failed, "the request beside the failed tick went on");
    assert!(said.is_empty(), "it was answered after the error: {said:?}");
    assert!(
        heard(&mut rx_decoding).1,
        "the failed tick's request went on"
    );
    assert_eq!(
        heard(&mut rx_next),
        (vec![3, 3], false),
        "an answer to another prompt"
    );
    assert!(g.queue.is_empty());
    assert_eq!(g.encoder, None);
}

#[test]
fn a_failed_tick_takes_the_prompts_beside_it_along() {
    fail_a_tick(Failing::default(), false);
}

#[test]
fn a_failed_tick_takes_the_encoders_picture_along() {
    fail_a_tick(Failing::default(), true);
}

/// An encoder that will not drop its picture keeps the slot: the next request
/// sits in the other one, and the picture's answer goes nowhere.
#[test]
fn a_failed_tick_leaves_a_slot_to_the_encoder_that_keeps_its_picture() {
    let keeps = Failing {
        encoder_keeps: true,
        ..Failing::default()
    };
    fail_a_tick(keeps, true);
}

/// `g`'s first plain tick is short of pool pages. It gives up the slot that
/// decodes text, and never the newer one beside it, which could not start over:
/// a prompt with the queue, or a `picture` of so many rows, one of them text,
/// with the encoder or being answered.
fn run_short_of_pages(mut g: Failing, picture: Option<usize>) {
    g.pool_short = true;
    let (send, requests) = std::sync::mpsc::channel();
    let (decoding, mut rx_decoding) = request(vec![2], 4, false);
    let (mut beside, mut rx_beside) = request(vec![1; 4], 2, false);
    if let Some(rows) = picture {
        // the prompt knows a picture's text alone, not its rows
        beside.prompt.truncate(1);
        beside.mm_chunks = Some(vec![MmChunk::Text(vec![1; rows])]);
    }
    let (next, mut rx_next) = request(vec![3; 2], 2, false);
    send.send(decoding).unwrap();
    send.send(beside).unwrap();
    g.held = Some((send.clone(), next));
    drop(send);
    run_batched(
        &mut g,
        &requests,
        2,
        4,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    assert_eq!(heard(&mut rx_beside), (vec![1, 1], false));
    assert_eq!(heard(&mut rx_decoding), (vec![2; 4], false));
    assert_eq!(heard(&mut rx_next), (vec![3, 3], false));
    // the slot given up is read again
    let again = g.begun.iter().filter(|p| p[..] == [2]).count();
    assert_eq!(again, 2, "{:?}", g.begun);
}

#[test]
fn a_tick_short_of_pool_pages_spares_the_prompt_beside_it() {
    run_short_of_pages(Failing::default(), None);
}

#[test]
fn a_tick_short_of_pool_pages_spares_the_encoders_picture() {
    run_short_of_pages(Failing::default(), Some(4));
}

/// However small it is: with one row, the picture's KV is as long as its history.
#[test]
fn a_tick_short_of_pool_pages_spares_the_picture_it_answers() {
    for rows in [4, 2] {
        let quick = Failing {
            encoder_quick: true,
            ..Failing::default()
        };
        run_short_of_pages(quick, Some(rows));
    }
}

/// `n` requests of four tokens, each in its slot, and their streams.
#[allow(clippy::type_complexity)]
fn seated(
    n: usize,
) -> (
    Vec<Option<Slot>>,
    Vec<tokio::sync::mpsc::UnboundedReceiver<TokenEvent>>,
) {
    let seat = |_| {
        let (req, rx) = request(vec![1; 4], 2, false);
        let slot = Slot::new(req, Arc::new(EngineMetrics::default()));
        (Some(slot), rx)
    };
    (0..n).map(seat).unzip()
}

/// The finish of slot `k`'s four rows, put off to the next round: token 1.
fn put_off(k: usize) -> Vec<DeferredFinish> {
    vec![(k, crate::generator::FinishSample::Logits(only(1)), 4, None)]
}

/// Two pictures being answered and a prompt being read: none can start over, so
/// the newer picture is failed for its pages and the other two go on.
#[test]
fn pool_pressure_fails_a_picture_when_no_slot_can_start_over() {
    let (mut slots, mut receivers) = seated(3);
    for s in slots[..2].iter_mut().flatten() {
        // being answered, over more rows than their history knows
        (s.prefilled, s.pos) = (true, 9);
    }
    let mut chunking: std::collections::HashSet<usize> = [2].into();
    let mut preempted = Vec::new();
    let mut g = Aborts(Vec::new());
    preempt_or_fail(
        &mut g,
        &mut slots,
        &mut preempted,
        &mut chunking,
        &mut Vec::new(),
        false,
        &EngineMetrics::default(),
    );
    let left: Vec<bool> = slots.iter().map(Option::is_some).collect();
    assert_eq!(left, [true, false, true]);
    assert!(heard(&mut receivers[1]).1);
    assert!(preempted.is_empty() && g.0.is_empty() && chunking.contains(&2));
}

/// A picture being answered alone in a full pool has nobody to make room for:
/// it ends as a text reply alone there does, when a second tick is dry at the
/// same row, and is not failed for its pages.
#[test]
fn pool_pressure_ends_a_picture_alone_in_the_pool() {
    let (mut slots, mut receivers) = seated(1);
    let s = slots[0].as_mut().expect("seated");
    (s.prefilled, s.pos) = (true, 9);
    let mut chunking = std::collections::HashSet::new();
    let mut preempted = Vec::new();
    let mut g = Aborts(Vec::new());
    for _ in 0..2 {
        assert!(slots[0].is_some(), "the first dry tick leaves it seated");
        preempt_or_fail(
            &mut g,
            &mut slots,
            &mut preempted,
            &mut chunking,
            &mut Vec::new(),
            false,
            &EngineMetrics::default(),
        );
    }
    assert!(slots[0].is_none() && preempted.is_empty() && g.0.is_empty());
    let mut ended = None;
    while let Ok(event) = receivers[0].try_recv() {
        match event {
            TokenEvent::Done(r, _) => ended = Some(r),
            TokenEvent::Error(e) => panic!("failed: {}", e.message),
            _ => {}
        }
    }
    assert!(matches!(ended, Some(FinishReason::Length)), "{ended:?}");
}

/// A finish that was put off is no stuck prompt: its slot gets the token it
/// waits for and decodes from there, so it can be given up for the prompt that
/// is short of pages, and neither request fails.
#[test]
fn pool_pressure_hands_over_a_put_off_finish_first() {
    let (mut slots, mut receivers) = seated(2);
    let mut chunking: std::collections::HashSet<usize> = [0, 1].into();
    let mut mix_deferred = put_off(0);
    let mut preempted = Vec::new();
    let mut g = Aborts(Vec::new());
    preempt_or_fail(
        &mut g,
        &mut slots,
        &mut preempted,
        &mut chunking,
        &mut mix_deferred,
        false,
        &EngineMetrics::default(),
    );
    assert_eq!(heard(&mut receivers[0]), (vec![1], false));
    assert_eq!(heard(&mut receivers[1]), (vec![], false));
    assert!(slots[0].is_none() && slots[1].is_some());
    assert_eq!(preempted.len(), 1);
    assert!(mix_deferred.is_empty() && g.0.is_empty());
    assert_eq!(chunking, [1].into());
}

/// What a failed tick must leave behind: no request, no prompt in the
/// backend's queue, and no finish put off for a slot that is gone.
#[test]
fn a_failed_tick_leaves_no_holder_of_a_prompt() {
    let (mut slots, mut receivers) = seated(2);
    let mut chunking: std::collections::HashSet<usize> = [0, 1].into();
    let mut mm_encoding = std::collections::HashSet::new();
    let mut mix_deferred = put_off(1);
    let mut g = Aborts(Vec::new());
    fail_all(
        &mut g,
        &mut slots,
        &mut chunking,
        &mut mm_encoding,
        &mut mix_deferred,
        &GenError::Backend("the tick that fails".into()),
    );
    // the prompt of the put-off finish has left the queue already
    assert_eq!(g.0, [0]);
    assert!(slots.iter().all(Option::is_none));
    assert!(chunking.is_empty() && mix_deferred.is_empty());
    assert!(receivers.iter_mut().all(|rx| heard(rx) == (vec![], true)));
}

#[test]
fn a_failed_tick_takes_the_span_beside_it_along() {
    let lane = Failing {
        lane: true,
        ..Failing::default()
    };
    fail_a_tick(lane, false);
}

/// A reply of eight tokens beside a prompt of four rows, of which the mixed
/// tick that reads the reply's own prompt reads the first: the others are for
/// spans beside the reply's ticks. The reply hears all its tokens. What the
/// prompt's client heard; none where it is `gone`, hung up beside the first span.
fn read_in_spans(g: &mut Failing, gone: bool) -> Option<(Vec<u32>, bool)> {
    g.lane = true;
    let (send, requests) = std::sync::mpsc::channel();
    let (decoding, mut rx_decoding) = request(vec![2], 8, false);
    let (reading, rx_reading) = request(vec![1; 4], 2, false);
    send.send(decoding).unwrap();
    send.send(reading).unwrap();
    drop(send);
    let mut stays = Some(rx_reading);
    if gone {
        g.hangs_up = stays.take();
    }
    run_batched(
        g,
        &requests,
        2,
        4,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    assert_eq!(heard(&mut rx_decoding), (vec![2; 8], false));
    assert!(g.queue.is_empty());
    stays.as_mut().map(heard)
}

#[test]
fn spans_read_a_prompt_beside_the_ticks() {
    let mut g = Failing::default();
    assert_eq!(read_in_spans(&mut g, false), Some((vec![1; 2], false)));
    assert_eq!(g.spans, 3, "a row each");
}

/// A span in flight holds its slots, so the prompt is dropped when it is over.
#[test]
fn a_prompt_whose_client_hangs_up_gets_no_other_span() {
    let mut g = Failing::default();
    assert_eq!(read_in_spans(&mut g, true), None);
    assert_eq!(g.spans, 1);
}

/// A span that finds no pool pages takes them from the reply, which is read
/// again and goes on; the prompt loses nothing.
#[test]
fn a_span_short_of_pool_pages_takes_the_replys() {
    let mut g = Failing {
        span_short: true,
        ..Failing::default()
    };
    assert_eq!(read_in_spans(&mut g, false), Some((vec![1; 2], false)));
    let again = g.begun.iter().filter(|p| p[0] == 2).count();
    assert_eq!(again, 2, "{:?}", g.begun);
}

/// The rows stand aside for a span until the time is up, then one round runs
/// beside it, and the time begins anew.
#[test]
fn the_rows_stand_aside_for_a_while_at_a_time() {
    let span = Failing {
        span: Some(false),
        ..Failing::default()
    };
    let alone = std::time::Duration::from_millis(20);
    let mut aside = span_lane::Aside::new(alone);
    for _ in 0..2 {
        let t = std::time::Instant::now();
        while aside.stands(&span) {}
        assert!(t.elapsed() >= alone, "a round after {:?}", t.elapsed());
    }
    assert!(!span_lane::Aside::new(std::time::Duration::ZERO).stands(&span));
    // a backend that does not say its lanes stand aside keeps a round beside
    // every span
    if paddock_models::dev_var_os!("PADDOCK_SPAN_ALONE_MS").is_none() {
        assert!(!span_lane::Aside::elect(&span).stands(&span));
    }
}

/// While a span walks a live prompt the decoding rows stand aside until the
/// time is up, then go on: the reply beside it and the prompt both finish.
#[test]
fn rows_that_stood_aside_go_on() {
    if paddock_models::dev_var_os!("PADDOCK_SPAN_ALONE_MS").is_some() {
        eprintln!("skip: PADDOCK_SPAN_ALONE_MS is set");
        return;
    }
    let (send, requests) = std::sync::mpsc::channel();
    let (decoding, mut rx_decoding) = request(vec![2], 6, false);
    let (reading, mut rx_reading) = request(vec![1; 4], 2, false);
    send.send(decoding).unwrap();
    send.send(reading).unwrap();
    drop(send);
    let mut g = Failing {
        lane: true,
        aside: true,
        ..Failing::default()
    };
    run_batched(
        &mut g,
        &requests,
        2,
        4,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    assert_eq!(
        outcome(&mut rx_decoding),
        (6, true),
        "the reply beside the spans"
    );
    assert_eq!(
        outcome(&mut rx_reading),
        (2, true),
        "the prompt the spans read"
    );
    assert!(!g.beside.is_empty(), "no tick ran beside a span");
    for t in &g.beside {
        assert!(
            *t >= std::time::Duration::from_millis(100),
            "a tick beside a span after {t:?}"
        );
    }
}

/// A span that walks only background prompts does not hold a live reply; a
/// live prompt's span, or a background one beside background replies, does.
#[test]
fn a_background_span_does_not_hold_a_live_reply() {
    let slot = |background: bool, prefilled: bool| {
        let (req, _rx) = request(vec![1; 4], 2, background);
        let mut s = Slot::new(req, Arc::new(EngineMetrics::default()));
        s.prefilled = prefilled;
        Some(s)
    };
    let chunking = |ks: &[usize]| ks.iter().copied().collect::<std::collections::HashSet<_>>();
    // a live reply decodes beside a background prompt
    let slots = [slot(false, true), slot(true, false)];
    assert!(!span_lane::aside_for(&slots, &chunking(&[1])));
    // and beside a live one
    let slots = [slot(false, true), slot(false, false)];
    assert!(span_lane::aside_for(&slots, &chunking(&[1])));
    // beside both
    let slots = [slot(false, true), slot(true, false), slot(false, false)];
    assert!(span_lane::aside_for(&slots, &chunking(&[1, 2])));
    // background replies beside a background prompt
    let slots = [slot(true, true), slot(true, false)];
    assert!(span_lane::aside_for(&slots, &chunking(&[1])));
}

/// Decodes token 1 forever and logs what the scheduler asked of it; on the
/// `inject_at`-th decode step it sends the held request into the engine
/// queue - a live request arriving while background work fills every slot.
struct Recorder {
    log: Vec<(&'static str, Vec<u32>)>,
    decodes: usize,
    inject_at: usize,
    inject: Option<(std::sync::mpsc::Sender<GenRequest>, GenRequest)>,
    max_ctx: usize,
}
impl Generator for Recorder {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        2
    }
    fn max_context(&self) -> usize {
        self.max_ctx
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0., 1.])
    }
    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GenError> {
        for (_, p) in items {
            self.log.push(("prefill", p.clone()));
        }
        Ok(items.iter().map(|_| vec![0., 1.]).collect())
    }
    fn forward_batch(&mut self, tokens: &[u32], _: &[u32]) -> Result<Vec<f32>, GenError> {
        self.decodes += 1;
        self.log.push(("decode", tokens.to_vec()));
        if self.decodes == self.inject_at
            && let Some((tx, req)) = self.inject.take()
        {
            tx.send(req).unwrap();
        }
        Ok(tokens.iter().flat_map(|_| [0., 1.]).collect())
    }
}

pub(super) fn request(
    prompt: Vec<u32>,
    max_tokens: usize,
    background: bool,
) -> (GenRequest, tokio::sync::mpsc::UnboundedReceiver<TokenEvent>) {
    let (events, rx) = tokio::sync::mpsc::unbounded_channel();
    let req = GenRequest {
        prompt,
        max_tokens,
        sampler: SamplingParams::default(),
        stop_tokens: vec![],
        events,
        mm_chunks: None,
        constraint: None,
        logprobs: None,
        submitted: None,
        canvas_read: None,
        user_turn: false,
        background,
    };
    (req, rx)
}

/// Tokens and the finish of one request's event stream (panics on an error).
fn outcome(rx: &mut tokio::sync::mpsc::UnboundedReceiver<TokenEvent>) -> (usize, bool) {
    let (mut tokens, mut done) = (0, false);
    while let Ok(ev) = rx.try_recv() {
        match ev {
            TokenEvent::Token { .. } => tokens += 1,
            TokenEvent::Done(..) => done = true,
            TokenEvent::Error(e) => panic!("request failed: {e:?}"),
            _ => {}
        }
    }
    (tokens, done)
}

#[test]
fn a_live_request_takes_a_background_slot_and_the_batch_still_finishes() {
    let (send, requests) = std::sync::mpsc::channel();
    let (bg_a, mut rx_a) = request(vec![3; 8], 40, true);
    let (bg_b, mut rx_b) = request(vec![4; 6], 40, true);
    let (live, mut rx_live) = request(vec![7; 5], 3, false);
    send.send(bg_a).unwrap();
    send.send(bg_b).unwrap();
    let mut g = Recorder {
        log: Vec::new(),
        decodes: 0,
        inject_at: 5,
        inject: Some((send.clone(), live)),
        max_ctx: usize::MAX,
    };
    drop(send);
    run_batched(
        &mut g,
        &requests,
        2,
        2,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    // the live prompt is prefilled within a step of arriving, not after a
    // background request's remaining ~35 tokens
    let injected = g
        .log
        .iter()
        .enumerate()
        .filter(|(_, (what, _))| *what == "decode")
        .nth(4)
        .map(|(i, _)| i)
        .unwrap();
    let live_prefill = g
        .log
        .iter()
        .position(|(what, p)| *what == "prefill" && p[0] == 7)
        .unwrap();
    let steps_waited = g.log[injected..live_prefill]
        .iter()
        .filter(|(w, _)| *w == "decode")
        .count();
    assert!(
        steps_waited <= 1,
        "live request waited {steps_waited} decode steps"
    );
    // the slot it took belonged to the background request with the shorter
    // KV (b: 6 prompt rows), which is recomputed from its own history later
    let recompute = g
        .log
        .iter()
        .skip(live_prefill)
        .find(|(what, p)| *what == "prefill" && p[0] == 4)
        .expect("the yielded background request is recomputed");
    assert!(recompute.1.len() > 6 && recompute.1[6..].iter().all(|&t| t == 1));
    for (rx, want) in [(&mut rx_a, 40), (&mut rx_b, 40), (&mut rx_live, 3)] {
        assert_eq!(outcome(rx), (want, true));
    }
}

/// Reads a row of every queued prompt in a mixed tick, and keeps a slot's pages
/// mapped until the scheduler releases it. Counts the hole rows of plain ticks
/// that land in mapped pages, and the speculative rounds beside a prompt that
/// is still being read.
#[derive(Default)]
struct HalfRead {
    steps_holes: bool,
    drafts: bool,
    /// a client that hangs up when its prompt has four rows left
    hangs_up: Option<tokio::sync::mpsc::UnboundedReceiver<TokenEvent>>,
    /// slot, rows still to read, rows in all
    queue: Vec<(usize, usize, usize)>,
    mapped: Vec<usize>,
    releases: usize,
    holes: usize,
    rounds: usize,
}
impl Generator for HalfRead {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        2
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0., 1.])
    }
    fn supports_chunked_prefill(&self) -> bool {
        true
    }
    fn steps_hole_rows(&self) -> bool {
        self.steps_holes
    }
    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        self.mapped.retain(|&k| occupied[k]);
        self.releases += 1;
        assert!(self.releases < 100, "the loop spins");
    }
    fn prefill_begin(&mut self, slot: usize, tokens: Vec<u32>) -> Result<(), GenError> {
        self.queue.push((slot, tokens.len(), tokens.len()));
        self.mapped.push(slot);
        Ok(())
    }
    fn prefill_abort(&mut self, slot: usize) -> bool {
        self.queue.retain(|q| q.0 != slot);
        true
    }
    fn forward_mixed(
        &mut self,
        decodes: &[(usize, u32, u32)],
        _: usize,
    ) -> Result<(Vec<f32>, Vec<(usize, Vec<f32>, usize)>), GenError> {
        self.queue.iter_mut().for_each(|q| q.1 -= 1);
        if self.queue.iter().any(|q| q.1 == 4) {
            self.hangs_up = None;
        }
        let read = self.queue.extract_if(.., |q| q.1 == 0);
        let fins = read.map(|(k, _, n)| (k, vec![0., 1.], n)).collect();
        Ok((decodes.iter().flat_map(|_| [0., 1.]).collect(), fins))
    }
    fn forward_batch(&mut self, tokens: &[u32], pos: &[u32]) -> Result<Vec<f32>, GenError> {
        let mapped = self.mapped.iter();
        self.holes += mapped.filter(|&&k| pos.get(k) == Some(&0)).count();
        Ok(tokens.iter().flat_map(|_| [0., 1.]).collect())
    }
    fn spec_capable(&self) -> bool {
        self.drafts
    }
    fn forward_spec_batch(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Option<Vec<u32>>, GenError> {
        self.rounds += usize::from(!self.queue.is_empty());
        let rows = reqs.iter().map(|r| r.2.len()).sum();
        Ok(self.drafts.then(|| vec![1; rows]))
    }
}

/// Two requests of six tokens each, their prompts `rows` long, in two slots.
fn read_side_by_side(g: &mut HalfRead, rows: [usize; 2], first_hangs_up: bool) {
    let (send, requests) = std::sync::mpsc::channel();
    let (a, rx_a) = request(vec![1; rows[0]], 6, false);
    let (b, rx_b) = request(vec![1; rows[1]], 6, false);
    send.send(a).unwrap();
    send.send(b).unwrap();
    drop(send);
    let mut stay = vec![rx_b];
    if first_hangs_up {
        g.hangs_up = Some(rx_a);
    } else {
        stay.push(rx_a);
    }
    let metrics = Arc::new(EngineMetrics::default());
    run_batched(g, &requests, 2, 2, &metrics, &ShutdownCtl::new(), None);
    for rx in &mut stay {
        assert_eq!(outcome(rx), (6, true));
    }
}

/// A short prompt's first token comes while a long one is still being read, in
/// the slot after it and in the slot before it. The tick that follows runs as a
/// speculative round, or as a plain one on a backend that leaves hole rows out.
#[test]
fn no_plain_tick_steps_the_slot_of_a_half_read_prompt() {
    for (steps_holes, drafts, rows, holes, rounds) in [
        (true, false, [2, 9], 0, 0),
        (true, false, [9, 2], 0, 0),
        (true, true, [2, 9], 0, 1),
        (false, false, [2, 9], 1, 0),
    ] {
        let mut g = HalfRead {
            steps_holes,
            drafts,
            ..Default::default()
        };
        read_side_by_side(&mut g, rows, false);
        assert_eq!((g.holes, g.rounds), (holes, rounds));
    }
}

/// The client of a half-read prompt hangs up. The pass that empties its slot
/// goes on to a plain tick, and the slot lets its pages go before that.
#[test]
fn an_emptied_slot_lets_its_pages_go_before_the_plain_tick() {
    let mut g = HalfRead {
        steps_holes: true,
        ..Default::default()
    };
    read_side_by_side(&mut g, [9, 2], true);
    assert_eq!(g.holes, 0);
}

/// A slot can be emptied and taken again in one pass, as when a pipelined run
/// of ticks ends on an arrival. The new request may wait there before its first
/// row, so it is not seated on the pages of the last one.
#[test]
fn a_slot_taken_again_lets_its_pages_go_first() {
    let mut g = HalfRead {
        steps_holes: true,
        mapped: vec![0, 1],
        ..Default::default()
    };
    let metrics = Arc::new(EngineMetrics::default());
    let (live, _rx_live) = request(vec![1; 2], 6, false);
    let (next, _rx_next) = request(vec![1; 2], 6, false);
    let mut slots = vec![None, Some(Slot::new(live, metrics.clone()))];
    assert!(admit(&mut slots, next, &mut g, &metrics));
    assert!(slots[0].is_some());
    assert_eq!(g.mapped, [1]);
}

#[test]
fn the_inbox_hands_out_live_requests_first() {
    let (send, requests) = std::sync::mpsc::channel();
    for (i, bg) in [(1, true), (2, false), (3, true), (4, false)] {
        send.send(request(vec![i], 1, bg).0).unwrap();
    }
    let mut inbox = admission::Inbox::new(&requests);
    assert_eq!(inbox.live_waiting(), 2);
    let order: Vec<u32> = std::iter::from_fn(|| inbox.try_recv().ok())
        .map(|r| r.prompt[0])
        .collect();
    assert_eq!(order, vec![2, 4, 1, 3]);
    assert!(matches!(inbox.try_recv(), Err(TryRecvError::Empty)));
    drop(send);
    assert!(matches!(inbox.try_recv(), Err(TryRecvError::Disconnected)));
}

#[test]
fn a_never_started_slot_yields_as_a_fresh_admission() {
    let (req, _rx) = request(vec![5; 40], 8, true);
    let mut slot = Slot::new(req, Arc::new(EngineMetrics::default()));
    slot.preempt_for_recompute();
    assert_eq!(slot.prompt, vec![5; 40], "the prompt is untouched");
    assert!(!slot.recompute, "its first token is still to be sampled");
    // a sequence with committed tokens is a real recompute
    slot.pos = 41;
    slot.history = [vec![5; 40], vec![1]].concat();
    slot.preempt_for_recompute();
    assert!(slot.recompute);
    assert_eq!(slot.prompt.len(), 41);
}

/// `batch` background requests of forty tokens over a context of 64, and a live
/// one of three that comes in at the thirtieth decode step and takes a slot
/// from one of them: what each was sent, the live one last.
fn yield_to_a_live_request(slots: usize, batch: usize) -> Vec<(usize, bool)> {
    let (send, requests) = std::sync::mpsc::channel();
    let mut streams = Vec::new();
    for _ in 0..batch {
        let (req, rx) = request(vec![3; 8], 40, true);
        send.send(req).unwrap();
        streams.push(rx);
    }
    let (live, rx) = request(vec![7; 5], 3, false);
    streams.push(rx);
    let mut g = Recorder {
        log: Vec::new(),
        decodes: 0,
        inject_at: 30,
        inject: Some((send.clone(), live)),
        max_ctx: 64,
    };
    drop(send);
    run_batched(
        &mut g,
        &requests,
        slots,
        2,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    streams.iter_mut().map(outcome).collect()
}

/// The live request ends with nothing else in a slot: the one that yielded goes
/// on by itself.
#[test]
fn a_request_that_yielded_goes_on_without_a_new_arrival() {
    assert_eq!(yield_to_a_live_request(1, 1), [(40, true), (3, true)]);
}

/// The same with the next batch line waiting: it is not dropped for want of a
/// slot, but served when the first is through.
#[test]
fn a_request_that_yielded_does_not_cost_the_next_one() {
    let all = [(40, true), (40, true), (3, true)];
    assert_eq!(yield_to_a_live_request(1, 2), all);
}

/// The context holds the prompt and forty tokens: the recompute's longer prefill
/// does not take the ones already sent off the limit again.
#[test]
fn a_request_that_yielded_gets_all_its_tokens() {
    let all = [(40, true), (40, true), (3, true)];
    assert_eq!(yield_to_a_live_request(2, 2), all);
}

/// Decodes token 1 forever through the pipe, on up to two slots; the held
/// request comes in at its third tick.
struct Piped {
    ticks: usize,
    held: Option<(std::sync::mpsc::Sender<GenRequest>, GenRequest)>,
    /// the pipe's ticks when the last prompt was read
    last_prefill: usize,
}
impl Generator for Piped {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        2
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0., 1.])
    }
    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GenError> {
        self.last_prefill = self.ticks;
        Ok(items.iter().map(|_| vec![0., 1.]).collect())
    }
    fn supports_device_sampling(&self) -> bool {
        true
    }
    fn forward_batch_sampled(
        &mut self,
        tokens: &[u32],
        _: &[u32],
        _: &[RowSample],
    ) -> Result<crate::generator::SampledStep, GenError> {
        Ok(crate::generator::SampledStep {
            ids: vec![1; tokens.len()],
            host_rows: vec![],
        })
    }
    fn supports_decode_pipe(&self) -> bool {
        true
    }
    fn decode_pipe_begin(&mut self, _: &[u32], _: &[u32], _: &[RowSample]) -> Result<(), GenError> {
        Ok(())
    }
    fn decode_pipe_next(&mut self, plans: &[RowSample]) -> Result<Vec<u32>, GenError> {
        self.ticks += 1;
        if self.ticks == 3 {
            let (tx, req) = self.held.take().expect("sent once");
            tx.send(req).unwrap();
        }
        Ok(vec![1; plans.len()])
    }
    fn decode_pipe_drain(&mut self) -> Result<Vec<u32>, GenError> {
        Ok(vec![1; 2])
    }
}

/// One slot, and a reply running in the pipe: a request that comes in waits for
/// the slot.
#[test]
fn the_pipe_takes_no_request_without_a_free_slot() {
    let (send, requests) = std::sync::mpsc::channel();
    let (first, mut rx_first) = request(vec![1; 4], 40, false);
    let (next, mut rx_next) = request(vec![1; 4], 3, false);
    send.send(first).unwrap();
    let mut g = Piped {
        ticks: 0,
        held: Some((send.clone(), next)),
        last_prefill: 0,
    };
    drop(send);
    run_batched(
        &mut g,
        &requests,
        1,
        2,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    assert!(g.held.is_none(), "the pipe never ran");
    assert_eq!(outcome(&mut rx_first), (40, true));
    assert_eq!(outcome(&mut rx_next), (3, true));
}

/// Two batch lines, and a live request that takes a slot from one of them and
/// ends in the pipe: that line goes on there and then, not when the other one is
/// through.
#[test]
fn the_pipe_gives_a_slot_that_frees_to_the_request_that_waits() {
    let (send, requests) = std::sync::mpsc::channel();
    let (one, mut rx_one) = request(vec![1; 4], 400, true);
    let (two, mut rx_two) = request(vec![1; 4], 400, true);
    let (live, mut rx_live) = request(vec![1; 4], 30, false);
    send.send(one).unwrap();
    send.send(two).unwrap();
    let mut g = Piped {
        ticks: 0,
        held: Some((send.clone(), live)),
        last_prefill: 0,
    };
    drop(send);
    run_batched(
        &mut g,
        &requests,
        2,
        2,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    assert_eq!(outcome(&mut rx_live), (30, true));
    assert_eq!(outcome(&mut rx_one), (400, true));
    assert_eq!(outcome(&mut rx_two), (400, true));
    assert!(g.last_prefill < 100, "it waited {} ticks", g.last_prefill);
}

/// Decodes token 1 forever over a pool of forty pages, and is dry when the
/// slots' rows need more.
struct SmallPool {
    rows: Vec<usize>,
    dry: usize,
}
impl SmallPool {
    const PAGES: usize = 40;
    fn pages(rows: &[usize]) -> usize {
        rows.iter()
            .map(|n| n.div_ceil(crate::kv_pool::BLOCK_TOKENS))
            .sum()
    }
}
impl Generator for SmallPool {
    fn reset(&mut self) {}
    fn vocab(&self) -> usize {
        2
    }
    fn forward(&mut self, _: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0., 1.])
    }
    fn forward_prefill_batch(
        &mut self,
        items: &[(usize, Vec<u32>)],
    ) -> Result<Vec<Vec<f32>>, GenError> {
        for (k, prompt) in items {
            self.rows[*k] = prompt.len();
        }
        assert!(Self::pages(&self.rows) <= Self::PAGES);
        Ok(items.iter().map(|_| vec![0., 1.]).collect())
    }
    fn forward_batch(&mut self, tokens: &[u32], positions: &[u32]) -> Result<Vec<f32>, GenError> {
        let mut rows = self.rows.clone();
        for (n, &pos) in rows.iter_mut().zip(positions).filter(|(n, _)| **n > 0) {
            *n = pos as usize + 1;
        }
        if Self::pages(&rows) > Self::PAGES {
            self.dry += 1;
            assert!(self.dry < 100, "it asks the full pool again and again");
            return Err(GenError::PoolExhausted);
        }
        self.rows = rows;
        Ok(tokens.iter().flat_map(|_| [0., 1.]).collect())
    }
    fn pool_free_blocks(&self) -> Option<usize> {
        Some(Self::PAGES - Self::pages(&self.rows))
    }
    fn release_inactive_slots(&mut self, occupied: &[bool]) {
        for (n, _) in self.rows.iter_mut().zip(occupied).filter(|(_, o)| !**o) {
            *n = 0;
        }
    }
}

/// Requests of so many prompt rows for so many tokens, on two slots over the
/// small pool: what each was sent, and whether it ended.
fn over_a_small_pool(asked: &[(usize, usize)]) -> Vec<(usize, bool)> {
    let (send, requests) = std::sync::mpsc::channel();
    let mut streams = Vec::new();
    for &(rows, tokens) in asked {
        let (req, rx) = request(vec![1; rows], tokens, false);
        send.send(req).unwrap();
        streams.push(rx);
    }
    drop(send);
    run_batched(
        &mut SmallPool {
            rows: vec![0; 2],
            dry: 0,
        },
        &requests,
        2,
        2,
        &Arc::new(EngineMetrics::default()),
        &ShutdownCtl::new(),
        None,
    );
    streams.iter_mut().map(outcome).collect()
}

/// The long one gives way in the ninth step. Its 38 pages and the headroom are
/// more than the pool has: it goes back in once the slots are empty.
#[test]
fn a_request_that_nearly_fills_the_pool_goes_back_in() {
    let both = over_a_small_pool(&[(16, 40), (600, 40)]);
    assert_eq!(both, [(40, true), (40, true)]);
}

/// Alone, and the pool is full of it: the reply ends there.
#[test]
fn a_request_that_fills_the_pool_ends_there() {
    assert_eq!(over_a_small_pool(&[(620, 40)]), [(21, true)]);
}

/// The first one's next row needs a page in the very turn in which its neighbour
/// is through with one token, and in the next turn again. Both times it is the
/// only one left, over a pool that the neighbour's 33 pages have yet to return to.
#[test]
fn a_neighbour_that_ends_beside_a_dry_tick_does_not_end_the_reply() {
    let all = over_a_small_pool(&[(112, 40), (528, 1), (528, 1)]);
    assert_eq!(all, [(40, true), (1, true), (1, true)]);
}
