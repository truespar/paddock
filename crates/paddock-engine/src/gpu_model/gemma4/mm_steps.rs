//! Picture prompts in STEPS - the stall-free picture lane.
//!
//! A picture prompt used to prefill in one blocking call: its tower passes and
//! every planned prefill pass ran back to back inside one scheduler tick, and
//! every other live stream waited it out - on Muse Glimmer a 4096-token
//! picture is a 50-layer tower plus a 4.1K-row prefill.
//!
//! Picture rows cannot join the chunked text queue: a picture's rows attend to
//! its own last row, so a picture crosses every layer together. So the backend
//! runs the prefill itself, one UNIT per `Generator::encode_step` (the next
//! pass's pictures - one tower call each - or the pass itself, at most
//! [`STEP_ROWS`] and never inside a picture), and the scheduler's ticks run
//! between the units; `MmAdmit::Prefilled` then finishes the slot exactly as
//! the blocking prefill does. The blocking entry runs the same units back to
//! back (`multimodal_prefill_slot`), so the two cannot drift.
//!
//! A job PLANS when it reaches the front of the queue, not at admission: its
//! prefix resume then sees whatever the jobs ahead of it published - the same
//! page asked about twice resumes past the whole picture the second time.

use std::collections::VecDeque;

use super::GpuGemma4;
use super::multimodal::MmJob;
use crate::generator::{GenError, MmAdmit};
use crate::service::MmChunk;

/// Rows a stepped pass may prefill. A unit's floor is one whole picture
/// (Muse: 4098 rows with its markers), and that, not this budget, bounds the
/// stall for a large picture. PADDOCK_G4_MM_STEP_ROWS overrides it
/// (development).
pub(super) const STEP_ROWS: usize = 2048;

/// A picture prompt the stepped lane holds.
pub(crate) enum MmStepJob {
    /// admitted, not planned yet (it plans at the front of the queue)
    Waiting {
        slot: usize,
        chunks: Vec<MmChunk>,
    },
    Running(Box<MmJob>),
}

impl MmStepJob {
    fn slot(&self) -> usize {
        match self {
            MmStepJob::Waiting { slot, .. } => *slot,
            MmStepJob::Running(job) => job.slot,
        }
    }
}

impl GpuGemma4 {
    /// The stepped lane is on: a tower, the batched engine, and the chunked
    /// queue the scheduler drives it from. PADDOCK_G4_NO_MM_STEPS pins the
    /// blocking prefill (A/B).
    pub(crate) fn mm_steps_supported(&self) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off =
            *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_G4_NO_MM_STEPS").is_some());
        !off && self.vision.is_some() && self.d_tokens.is_some()
    }

    /// Rows a planned pass may prefill, stepped or not ([`STEP_ROWS`]).
    pub(super) fn mm_step_rows(&self) -> usize {
        static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let rows = *ROWS.get_or_init(|| {
            paddock_models::dev_var!("PADDOCK_G4_MM_STEP_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n: &usize| n >= 64)
                .unwrap_or(STEP_ROWS)
        });
        rows.min(self.pf_rows)
    }

    /// Take the prompts: each one waits its turn and reports `Encoding`.
    pub(crate) fn mm_steps_begin(
        &mut self,
        items: Vec<(usize, Vec<MmChunk>)>,
    ) -> Vec<(usize, MmAdmit)> {
        items
            .into_iter()
            .map(|(slot, chunks)| {
                self.mm_steps.push_back(MmStepJob::Waiting { slot, chunks });
                (slot, MmAdmit::Encoding)
            })
            .collect()
    }

    /// Units of the front jobs, up to one step's rows ([`STEP_ROWS`]): a
    /// job's plan comes with its first unit, then tower calls and passes. A
    /// tower call (a picture-store miss) ends the step - it is the expensive
    /// unit. A job that ran a unit and is not done queues again at the back:
    /// prompts take turns a unit at a time, so a picture asked behind a
    /// five-minute video (300 frame pairs, ~2.5 minutes of units) is not
    /// served after all of it. A side-stream tower's unit returns as soon as
    /// it is queued; the job's pass waits - its turn passing to the others -
    /// until the unit's event has fired, so the tower encodes beside the
    /// decode ticks rather than in them. Jobs whose next pass needs no tower GROUP: their passes run as
    /// one multi-slot prefill pass (`mm_jobs_pass`), so four cached pictures
    /// asked about at once - four short tails - answer in one walk of the
    /// weights rather than one pass per scheduler tick. A finished or failed
    /// prompt leaves the queue.
    pub(crate) fn mm_steps_run(&mut self) -> Vec<(usize, MmAdmit)> {
        let budget = self.mm_step_rows();
        let cap = self.pf_rows;
        let mut spent = 0usize;
        let mut out = Vec::new();
        let mut moved = false;
        'step: while spent < budget {
            // gather a group: ready jobs, front first, while their rows fit;
            // each queued job is looked at once a round
            let mut group: Vec<Box<MmJob>> = Vec::new();
            let mut rows = 0usize;
            let mut towered = false;
            let mut left = self.mm_steps.len();
            while left > 0 {
                let Some(front) = self.mm_steps.pop_front() else {
                    break;
                };
                left -= 1;
                let mut job = match front {
                    MmStepJob::Running(job) => job,
                    MmStepJob::Waiting { slot, chunks } => {
                        let step = self.mm_step_rows();
                        match self.mm_job_begin(slot, chunks, step) {
                            Ok(job) => Box::new(job),
                            Err(e) => {
                                out.push((slot, MmAdmit::Failed(GenError::Backend(e.to_string()))));
                                continue;
                            }
                        }
                    }
                };
                let next = GpuGemma4::mm_job_next_rows(&job);
                if !group.is_empty() && (rows + next > cap || spent + rows + next > budget) {
                    self.mm_steps.push_front(MmStepJob::Running(job));
                    break;
                }
                if !job.towered() {
                    match self.mm_job_tower(&mut job) {
                        Ok(true) => {
                            // the tower ran (or is queued on its stream): its
                            // pass waits for the next step, behind every
                            // prompt already waiting
                            self.mm_steps.push_back(MmStepJob::Running(job));
                            towered = true;
                            moved = true;
                            break;
                        }
                        Ok(false) => {}
                        Err(e) => {
                            out.push((job.slot, MmAdmit::Failed(GenError::Backend(e.to_string()))));
                            continue;
                        }
                    }
                }
                // its pictures still encoding on the tower's stream: the
                // others go first
                if !self.mm_job_ready(&job) {
                    self.mm_steps.push_back(MmStepJob::Running(job));
                    continue;
                }
                rows += next;
                group.push(job);
            }
            let group_was_empty = group.is_empty();
            if !group.is_empty() {
                let slots: Vec<usize> = group.iter().map(|j| j.slot).collect();
                let mut refs: Vec<&mut MmJob> = group.iter_mut().map(|b| b.as_mut()).collect();
                match self.mm_jobs_pass(&mut refs) {
                    Ok(done) => {
                        // unfinished jobs queue again behind the ones that
                        // waited, in order: round robin, a unit a turn
                        for ((job, slot), d) in group.into_iter().zip(slots).zip(done) {
                            match d {
                                Some((logits, n)) => {
                                    out.push((slot, MmAdmit::Prefilled { logits, rows: n }))
                                }
                                None => self.mm_steps.push_back(MmStepJob::Running(job)),
                            }
                        }
                    }
                    Err(e) => {
                        for slot in slots {
                            out.push((slot, MmAdmit::Failed(GenError::Backend(e.to_string()))));
                        }
                    }
                }
                spent += rows;
            }
            if !group_was_empty {
                moved = true;
            }
            if towered || rows == 0 {
                break 'step;
            }
        }
        // every job waiting on a side-stream tower: the scheduler asks again
        // next tick - without a pause it would spin a core on the event
        if !moved && out.is_empty() && !self.mm_steps.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        out
    }

    pub(crate) fn mm_steps_pending(&self) -> bool {
        !self.mm_steps.is_empty()
    }

    /// Drop `slot`'s prompt. Its partly written pages are the slot's own and
    /// the next admission clears them.
    pub(crate) fn mm_steps_abort(&mut self, slot: usize) -> bool {
        let before = self.mm_steps.len();
        self.mm_steps.retain(|j| j.slot() != slot);
        self.mm_steps.len() != before
    }
}

/// The queue type, for the model struct.
pub(crate) type MmSteps = VecDeque<MmStepJob>;
