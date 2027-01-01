use super::*;

/// Free until token 100 opens a call, constrained until 101 closes it -
/// the shape of a tool-choice gate / dispatcher.
struct Calls {
    in_call: bool,
}

impl TokenConstraint for Calls {
    fn allows(&self, _id: u32) -> bool {
        true
    }
    fn accept(&mut self, id: u32) {
        match id {
            100 => self.in_call = true,
            101 => self.in_call = false,
            _ => {}
        }
    }
    fn may_stop(&self) -> bool {
        !self.in_call
    }
    fn free_now(&self) -> bool {
        !self.in_call
    }
}

struct Pins(Vec<usize>);

impl Generator for Pins {
    fn reset(&mut self) {}
    fn forward(&mut self, _token: u32) -> Result<Vec<f32>, GenError> {
        Ok(vec![0.0])
    }
    fn vocab(&self) -> usize {
        1
    }
    fn reply_pin(&mut self, slot: usize) {
        self.0.push(slot);
    }
}

fn slot(constraint: Option<Box<dyn TokenConstraint>>) -> Slot {
    let (events, rx) = tokio::sync::mpsc::unbounded_channel();
    std::mem::forget(rx); // keep the channel open: accept() sends on it
    Slot::new(
        GenRequest {
            prompt: vec![1],
            max_tokens: 64,
            sampler: SamplingParams::default(),
            stop_tokens: vec![2],
            events,
            mm_chunks: None,
            constraint,
            logprobs: None,
            submitted: None,
            canvas_read: None,
            user_turn: false,
            background: false,
        },
        Arc::new(EngineMetrics::default()),
    )
}

/// What pick_next does, then what the tick does with the token.
fn commit(s: &mut Slot, t: u32) {
    if let Some(c) = s.constraint.as_mut() {
        c.accept(t);
    }
    assert!(s.accept(t, None));
}

/// The token that opens the reply's first call makes the pin due; the
/// drain hands it to the backend once, for that slot; a second call in
/// the same reply does not move it.
#[test]
fn the_first_call_pins_the_reply_once() {
    let mut slots = vec![None, Some(slot(Some(Box::new(Calls { in_call: false }))))];
    let mut g = Pins(Vec::new());
    let s = slots[1].as_mut().unwrap();
    for t in [5, 6, 7] {
        commit(s, t);
    }
    assert!(!s.reply_pin_due, "free-phase tokens pin nothing");
    commit(s, 100);
    assert!(s.reply_pin_due);
    drain_reply_pins(&mut g, &mut slots);
    assert_eq!(g.0, [1]);
    let s = slots[1].as_mut().unwrap();
    for t in [8, 101, 9, 100, 10] {
        commit(s, t);
    }
    drain_reply_pins(&mut g, &mut slots);
    assert_eq!(g.0, [1], "one pin per reply");
}

/// A call opened and closed inside one sampled round is still seen: the
/// round's walk notes the machine after every pick, not once at the end.
#[test]
fn a_call_inside_one_round_still_pins() {
    let mut s = slot(Some(Box::new(Calls { in_call: false })));
    for t in [100, 3, 101] {
        s.constraint.as_mut().unwrap().accept(t);
        s.note_constraint();
    }
    assert!(s.reply_pin_due);
}

#[test]
fn an_unconstrained_reply_never_pins() {
    let mut slots = vec![Some(slot(None))];
    for t in [100, 3, 101] {
        commit(slots[0].as_mut().unwrap(), t);
    }
    let mut g = Pins(Vec::new());
    drain_reply_pins(&mut g, &mut slots);
    assert!(g.0.is_empty());
}
