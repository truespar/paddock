//! A clip's frame pairs handed from a decode thread to the engine, in order,
//! a pair at a time - so a video's towers start on its first pairs while the
//! rest still decode, and only a window of decoded frames is ever held.
//!
//! The engine asks for the pairs it lacks in ascending order, every unit
//! sweeping its pass from the start: a pair the prefix cache or the picture
//! store covers is never asked for, an asked pair not yet decoded is
//! remembered, and a decoded pair is taken exactly once. The decoder side
//! follows from that order:
//!
//! - a pair decoded below the lowest pair still asked for is one the engine
//!   swept past (cached, or in a finished pass): dropped on arrival;
//! - taking pair k drops every held pair below k, for the same reason;
//! - the decoder waits once it holds `window` pairs and is past everything
//!   asked for - never while the engine waits on a pair it has not reached,
//!   so the engine cannot stall on a full window.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Condvar, Mutex};

/// Two frames, interleaved RGB8.
pub(crate) type Frames = [Vec<u8>; 2];

pub(crate) struct PairQueue {
    window: usize,
    st: Mutex<State>,
    cv: Condvar,
}

#[derive(Default)]
struct State {
    /// decoded and not yet taken
    ready: BTreeMap<usize, Frames>,
    /// asked for, not yet decoded
    asked: BTreeSet<usize>,
    /// pairs the decoder has made so far
    made: usize,
    /// the decoder stopped: Ok at the clip's end, Err on a failure
    end: Option<Result<(), String>>,
    /// no one will ask again: the decoder stops at its next pair
    cancel: bool,
}

/// What [`PairQueue::take`] found.
#[derive(Debug, PartialEq)]
pub(crate) enum Take {
    Pair(Frames),
    /// not decoded yet (now remembered as asked for)
    Waiting,
    Failed(String),
}

impl PairQueue {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            window: window.max(1),
            st: Mutex::new(State::default()),
            cv: Condvar::new(),
        }
    }

    /// The engine's side: pair `k`, taken - or why not.
    pub(crate) fn take(&self, k: usize) -> Take {
        let mut st = self.st.lock().expect("pair queue");
        if let Some(f) = st.ready.remove(&k) {
            st.asked.remove(&k);
            st.ready = st.ready.split_off(&k);
            self.cv.notify_all();
            return Take::Pair(f);
        }
        if k < st.made {
            // decoded and dropped: the engine asked against its own order
            return Take::Failed(format!(
                "video pair {k} was asked for after the pairs past it"
            ));
        }
        match &st.end {
            Some(Err(e)) => return Take::Failed(e.clone()),
            Some(Ok(())) => return Take::Failed(format!("the video has no frame pair {k}")),
            None => {}
        }
        st.asked.insert(k);
        self.cv.notify_all();
        Take::Waiting
    }

    /// The decoder's side: pair `p` is made (pairs come in order). Blocks
    /// while the window is full and nothing asked for lies ahead; Err once
    /// the queue is cancelled - the decoder should stop.
    pub(crate) fn put(&self, p: usize, f: Frames) -> Result<(), String> {
        let mut st = self.st.lock().expect("pair queue");
        if st.cancel {
            return Err("cancelled".into());
        }
        if st.asked.first().is_none_or(|&m| p >= m) {
            st.ready.insert(p, f);
        }
        st.made = p + 1;
        self.cv.notify_all();
        while !st.cancel
            && st.ready.len() >= self.window
            && st.asked.last().is_none_or(|&last| p >= last)
        {
            st = self.cv.wait(st).expect("pair queue");
        }
        if st.cancel {
            Err("cancelled".into())
        } else {
            Ok(())
        }
    }

    /// Will pair `p` be kept if made now? False once the engine asked past
    /// it - the decoder can skip stretching its frames.
    pub(crate) fn wanted(&self, p: usize) -> bool {
        let st = self.st.lock().expect("pair queue");
        !st.cancel && st.asked.first().is_none_or(|&m| p >= m)
    }

    /// The decoder passed pair `p` without making it (swept past).
    pub(crate) fn skip(&self, p: usize) -> Result<(), String> {
        let mut st = self.st.lock().expect("pair queue");
        if st.cancel {
            return Err("cancelled".into());
        }
        st.made = p + 1;
        Ok(())
    }

    /// The decoder stopped.
    pub(crate) fn finish(&self, r: Result<(), String>) {
        let mut st = self.st.lock().expect("pair queue");
        st.end = Some(r);
        self.cv.notify_all();
    }

    /// The prompt is gone: release the held frames and the decoder.
    pub(crate) fn cancel(&self) {
        let mut st = self.st.lock().expect("pair queue");
        st.cancel = true;
        st.ready.clear();
        self.cv.notify_all();
    }

    /// Pairs held now (tests).
    #[cfg(test)]
    fn held(&self) -> usize {
        self.st.lock().expect("pair queue").ready.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    fn frames(p: usize) -> Frames {
        [vec![p as u8; 3], vec![p as u8 + 1; 3]]
    }

    /// A decoder thread making `n` pairs into `q`.
    fn decoder(q: &Arc<PairQueue>, n: usize) -> std::thread::JoinHandle<()> {
        let q = q.clone();
        std::thread::spawn(move || {
            let mut r = Ok(());
            for p in 0..n {
                if let Err(e) = q.put(p, frames(p)) {
                    r = Err(e);
                    break;
                }
            }
            q.finish(r);
        })
    }

    /// The engine's side: poll pair `k` until it is taken or failed.
    fn wait_take(q: &PairQueue, k: usize) -> Take {
        for _ in 0..5000 {
            match q.take(k) {
                Take::Waiting => std::thread::sleep(Duration::from_millis(1)),
                t => return t,
            }
        }
        panic!("pair {k} never came");
    }

    /// Every pair in order, never more than the window held.
    #[test]
    fn pairs_come_in_order_within_the_window() {
        let q = Arc::new(PairQueue::new(4));
        let d = decoder(&q, 40);
        for k in 0..40 {
            assert!(q.held() <= 4 + 1, "held {} past the window", q.held());
            assert_eq!(wait_take(&q, k), Take::Pair(frames(k)));
        }
        d.join().unwrap();
        assert_eq!(
            q.take(40),
            Take::Failed("the video has no frame pair 40".into())
        );
    }

    /// A late miss (pairs 0..30 cached): the decoder must run past a full
    /// window of pairs nobody asks for, and drop them.
    #[test]
    fn a_late_pair_never_stalls_on_the_window() {
        let q = Arc::new(PairQueue::new(4));
        assert_eq!(q.take(30), Take::Waiting);
        let d = decoder(&q, 40);
        assert_eq!(wait_take(&q, 30), Take::Pair(frames(30)));
        assert!(q.held() <= 4 + 1);
        for k in [33, 39] {
            assert_eq!(wait_take(&q, k), Take::Pair(frames(k)));
        }
        d.join().unwrap();
        // 31 was swept past when 33 was taken
        assert!(matches!(q.take(31), Take::Failed(_)));
    }

    /// The sweep shape: a unit asks for a whole pass before any is decoded,
    /// then takes them in order across units.
    #[test]
    fn a_whole_pass_asked_up_front_drains() {
        let q = Arc::new(PairQueue::new(2));
        for k in 0..8 {
            assert_eq!(q.take(k), Take::Waiting);
        }
        let d = decoder(&q, 8);
        for k in 0..8 {
            assert_eq!(wait_take(&q, k), Take::Pair(frames(k)));
        }
        d.join().unwrap();
    }

    /// A cancelled queue stops its decoder (even one waiting on the window)
    /// and holds nothing.
    #[test]
    fn cancel_stops_the_decoder() {
        let q = Arc::new(PairQueue::new(2));
        let d = decoder(&q, 1000);
        std::thread::sleep(Duration::from_millis(20));
        q.cancel();
        d.join().unwrap();
        assert_eq!(q.held(), 0);
        assert!(matches!(q.take(500), Take::Failed(_) | Take::Waiting));
    }
}
