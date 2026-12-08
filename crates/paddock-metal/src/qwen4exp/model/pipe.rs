//! Pipelined pure-decode ticks (`Generator::decode_pipe_*`). Tick k+1 is
//! encoded and committed before tick k's picks reach the host: its input
//! tokens are tick k's on-device picks (q4x_sample_rows -> slot carry ->
//! q4x_pipe_ids), and everything the host writes for it lives in the control
//! set tick k is not using (Scratch::swap_control). At most two ticks are in
//! flight, so the scheduler's commit/SSE work and the next tick's encode
//! overlap the GPU instead of gapping it. One queue, tracked shared buffers:
//! the GPU runs ticks in commit order, and every activation/cache buffer is
//! only touched by the GPU while a pipe runs.
use super::serving::plan_words;
use super::*;
use crate::device::Completion;
use paddock_engine::generator::{GenError, RowSample};

pub(super) struct Pipe {
    /// Length of every ids vector the scheduler exchanges (its high water).
    width: usize,
    /// Slots still ticking: begin's live rows, less any the scheduler has
    /// since planned as a hole (finished rows drop out instead of ticking
    /// on as dummies - the carry is slot-indexed, so the row set may shrink).
    rows: Vec<usize>,
    /// The oldest committed tick, whose picks the next call returns.
    inflight: Option<Tick>,
}

struct Tick {
    done: Completion,
    slots: Vec<usize>,
    /// Control-set parity it ran with: where its picks are read back.
    parity: bool,
}
// The model (a Generator) moves between threads whole, never shared. A
// tick's command buffer is already committed: the only calls left on it are
// waitUntilCompleted/status/error, which Metal permits from any thread.
unsafe impl Send for Tick {}

impl FlashNext {
    /// The paged (file-backed) PLE table stages host rows from token ids;
    /// a carried tick has no host token ids to stage from.
    pub(super) fn pipe_supported(&self) -> bool {
        matches!(self.ple_table, ple::Table::Resident(_))
    }
    pub(super) fn pipe_active(&self) -> bool {
        self.pipe.is_some()
    }

    /// Device plan words carrying each row's slot as the carry index.
    fn pipe_words(
        slots: &[usize],
        plans: &[RowSample],
    ) -> std::result::Result<Vec<[u32; 4]>, GenError> {
        slots
            .iter()
            .map(|&k| {
                let mut w = plan_words(&plans[k])?;
                if !matches!(w[0], 1 | 2) {
                    return Err(GenError::Backend(
                        "Flash Next decode pipe takes device plans only".into(),
                    ));
                }
                w[3] = k as u32;
                Ok(w)
            })
            .collect()
    }

    pub(super) fn pipe_begin(
        &mut self,
        tokens: &[u32],
        positions: &[u32],
        plans: &[RowSample],
    ) -> std::result::Result<(), GenError> {
        self.healthy()?;
        if !self.pipe_supported() {
            return Err(GenError::Backend(
                "Flash Next decode pipe needs the resident PLE table".into(),
            ));
        }
        if tokens.len() != positions.len()
            || tokens.len() != plans.len()
            || tokens.len() > self.slots.len()
        {
            return Err(GenError::Backend("Flash Next pipe shape mismatch".into()));
        }
        let mut rows = Vec::new();
        for (k, plan) in plans.iter().enumerate() {
            match plan {
                RowSample::Hole => {}
                RowSample::Device(_)
                    if positions[k] != 0
                        && positions[k] as usize == self.slots[k].length
                        && !self.pending.iter().any(|p| p.slot == k) =>
                {
                    rows.push(k)
                }
                _ => {
                    return Err(GenError::Backend(
                        "Flash Next pipe row is not a live device-planned decoder".into(),
                    ));
                }
            }
        }
        if rows.is_empty() {
            return Err(GenError::Backend("Flash Next pipe has no rows".into()));
        }
        let words = Self::pipe_words(&rows, plans)?;
        let exec = rows
            .iter()
            .map(|&k| (k, tokens[k], positions[k]))
            .collect::<Vec<_>>();
        let done = self.execute_pipe(&exec, &words, false)?;
        self.pipe = Some(Pipe {
            width: plans.len(),
            inflight: Some(Tick {
                done,
                slots: rows.clone(),
                parity: self.scratch.parity,
            }),
            rows,
        });
        Ok(())
    }

    pub(super) fn pipe_next(
        &mut self,
        plans: &[RowSample],
    ) -> std::result::Result<Vec<u32>, GenError> {
        let Some(pipe) = &self.pipe else {
            return Err(GenError::Backend("Flash Next decode pipe not begun".into()));
        };
        let mut rows = Vec::new();
        let mut valid = plans.len() == pipe.width;
        for (k, plan) in plans.iter().enumerate() {
            match plan {
                RowSample::Hole => {}
                RowSample::Device(_) if pipe.rows.contains(&k) => rows.push(k),
                _ => valid = false,
            }
        }
        if !valid {
            // A scheduler contract slip, not a GPU fault: settle what is in
            // flight (still verified) and refuse.
            self.pipe_drain()?;
            return Err(GenError::Backend(
                "Flash Next pipe plans must keep the begun rows and device plans".into(),
            ));
        }
        let tick = if rows.is_empty() {
            None
        } else {
            let words = Self::pipe_words(&rows, plans)?;
            // The spare set was last used by the tick before the in-flight
            // one, which the previous call already waited out.
            self.scratch.swap_control();
            // Token words are placeholders: q4x_pipe_ids feeds the carry.
            let exec = rows
                .iter()
                .map(|&k| (k, 0, self.slots[k].length as u32))
                .collect::<Vec<_>>();
            match self.execute_pipe(&exec, &words, true) {
                Ok(done) => Some(Tick {
                    done,
                    slots: rows.clone(),
                    parity: self.scratch.parity,
                }),
                Err(e) => return self.pipe_fail(e),
            }
        };
        let pipe = self.pipe.as_mut().expect("checked above");
        pipe.rows = rows;
        let oldest = std::mem::replace(&mut pipe.inflight, tick);
        self.pipe_collect(oldest)
    }

    pub(super) fn pipe_drain(&mut self) -> std::result::Result<Vec<u32>, GenError> {
        let Some(pipe) = &mut self.pipe else {
            return Err(GenError::Backend("Flash Next decode pipe not begun".into()));
        };
        let oldest = pipe.inflight.take();
        let ids = self.pipe_collect(oldest)?;
        // Every committed tick completed and its status was verified.
        self.pipe = None;
        self.poisoned = false;
        Ok(ids)
    }

    /// Wait out one tick, verify the accumulated status and scatter its
    /// picks to the scheduler's row order.
    fn pipe_collect(&mut self, tick: Option<Tick>) -> std::result::Result<Vec<u32>, GenError> {
        let mut ids = vec![0; self.pipe.as_ref().map_or(0, |p| p.width)];
        let Some(tick) = tick else {
            return Ok(ids);
        };
        if let Err(e) = tick.done.wait() {
            return self.pipe_fail(e);
        }
        let status = unsafe { self.scratch.bad.read_u32(1)[0] };
        if status != 0 {
            return self.pipe_fail(format!(
                "invalid GPU walk (status {status}); state poisoned, reload required"
            ));
        }
        let picks = unsafe {
            self.scratch
                .sampled_of(tick.parity)
                .read_u32(tick.slots.len())
        };
        for (j, &k) in tick.slots.iter().enumerate() {
            ids[k] = picks[j];
        }
        Ok(ids)
    }

    /// A failed tick leaves the GPU walk unverified: poison (reload
    /// required, like any failed walk) and wait out whatever is in flight.
    fn pipe_fail<T>(&mut self, e: impl std::fmt::Display) -> std::result::Result<T, GenError> {
        if let Some(mut pipe) = self.pipe.take() {
            drop(pipe.inflight.take());
        }
        self.poisoned = true;
        Err(GenError::Backend(format!("Flash Next decode pipe: {e}")))
    }
}
