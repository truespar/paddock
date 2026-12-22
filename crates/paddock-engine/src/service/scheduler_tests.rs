//! Scheduler tests through `run_batched` and its failure paths: admission
//! against cache-only pool pages, and a failed tick's chunked prefills.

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
    preempt_or_fail_mixed(&mut g, &mut slots, &mut preempted, &mut chunking, false);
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

fn request(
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
