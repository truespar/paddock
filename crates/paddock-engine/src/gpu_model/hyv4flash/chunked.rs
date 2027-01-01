//! Prompts read a piece a tick, beside the streams that decode. They queue in
//! the order they came; a tick runs up to a walk of their rows, oldest prompt
//! first, and in the same pass the decode rows: with many streams either would
//! read nearly all of the experts by itself. Neither's bits know of the other.
//! The tick may be a round that verifies drafts. A prompt answers when its own
//! last row is through.

use super::HyV4FlashGpu;
use super::forward::{Beside, Kind, Out, Run, Want};
use super::pictures::Pictures;
use crate::gpu_model::gpt_oss::GpuModelError;

/// A prompt on its way in.
pub(crate) struct Queued {
    pub(super) slot: usize,
    toks: Vec<u32>,
    /// tokens its slot holds
    done: usize,
    /// a row of it has run
    begun: bool,
}

impl Queued {
    /// Its next `n` rows.
    fn next(&self, n: usize) -> Run<'_> {
        let end = self.done + n;
        Run {
            slot: self.slot,
            ids: &self.toks[self.done..end],
            want: if end == self.toks.len() {
                Want::Last
            } else {
                Want::None
            },
        }
    }
}

impl HyV4FlashGpu {
    pub(super) fn check_prompt(&self, slot: usize, toks: &[u32]) -> Result<(), GpuModelError> {
        if slot >= self.kv.slots || toks.is_empty() {
            return Err(GpuModelError::Config(format!(
                "hy_v4_flash: a prompt of {} on slot {slot} of {}",
                toks.len(),
                self.kv.slots
            )));
        }
        if toks.len() > self.max_ctx {
            return Err(GpuModelError::ContextExceeded {
                got: toks.len(),
                max: self.max_ctx,
            });
        }
        Ok(())
    }

    /// Queue a prompt, `pics` among its rows, as `slot`'s whole sequence; the
    /// tokens it resumes over.
    pub(super) fn queue_prompt(
        &mut self,
        slot: usize,
        toks: Vec<u32>,
        pics: Pictures,
    ) -> Result<usize, GpuModelError> {
        self.check_prompt(slot, &toks)?;
        // one still here for the slot is of a request that died
        self.queue.retain(|q| q.slot != slot);
        let done = self.resume(slot, &toks, pics)?;
        // the ones ahead are filed where this one parts from them
        for i in 0..self.queue.len() {
            let q = &self.queue[i];
            let same = q.toks.iter().zip(&toks).take_while(|(a, b)| a == b);
            let (ahead, at) = (q.slot, same.count());
            if at > q.done {
                self.parts_at(ahead, at);
            }
        }
        self.queue.push(Queued {
            slot,
            toks,
            done,
            begun: false,
        });
        Ok(done)
    }

    pub(super) fn drop_prompt(&mut self, slot: usize) -> bool {
        let n = self.queue.len();
        self.queue.retain(|q| q.slot != slot);
        let was = self.queue.len() < n;
        if was {
            self.kv.reset(slot);
        }
        was
    }

    /// `(slot, tokens held, tokens to go)` by prompt.
    pub(super) fn queued(&self) -> Vec<(usize, usize, usize)> {
        let each = self.queue.iter();
        each.map(|q| (q.slot, q.done, q.toks.len() - q.done))
            .collect()
    }

    /// Which prompts the next `budget` rows are of: `(place, rows)`.
    fn share(&self, budget: usize) -> Vec<(usize, usize)> {
        let mut left = budget.min(self.scratch.rows);
        let mut out = Vec::new();
        for (i, q) in self.queue.iter().enumerate() {
            let n = (q.toks.len() - q.done).min(left);
            if n == 0 {
                break;
            }
            out.push((i, n));
            left -= n;
        }
        out
    }

    /// A prompt about to run its first row resumes over what the ones ahead of
    /// it have filed since it came.
    pub(super) fn rematch(&mut self, budget: usize) -> Result<(), GpuModelError> {
        let mut i = 0;
        while let Some(&(at, _)) = self.share(budget).get(i) {
            i += 1;
            if self.queue[at].begun {
                continue;
            }
            let (slot, toks) = (
                self.queue[at].slot,
                std::mem::take(&mut self.queue[at].toks),
            );
            let pics = std::mem::take(&mut self.kv.pictures[slot]);
            let cuts = self.cuts_of(slot);
            let done = self.resume(slot, &toks, pics);
            cuts.into_iter().for_each(|at| self.parts_at(slot, at));
            self.queue[at].toks = toks;
            self.queue[at].done = done?;
        }
        Ok(())
    }

    /// Up to `budget` prompt rows and `tick` over `decodes` (slot, rows), or
    /// neither where the pool cannot seat both. `tick` takes the prompts' rows
    /// into its pass if it is handed them. What it gives, and each finished
    /// prompt's slot, last logits and length.
    #[allow(clippy::type_complexity)]
    pub(super) fn mixed<R>(
        &mut self,
        decodes: impl Iterator<Item = (usize, usize)>,
        budget: usize,
        tick: impl FnOnce(&mut Self, Option<Beside<'_>>) -> Result<R, GpuModelError>,
    ) -> Result<(R, Vec<(usize, Vec<f32>, usize)>), GpuModelError> {
        let mut adds: Vec<(usize, usize)> = decodes.collect();
        let ticks: usize = adds.iter().map(|a| a.1).sum();
        let picks = self.share(budget.min(self.scratch.rows.saturating_sub(ticks)));
        adds.extend(picks.iter().map(|&(i, n)| (self.queue[i].slot, n)));
        self.make_room(&adds)?;
        if picks.is_empty() {
            return Ok((tick(self, None)?, Vec::new()));
        }

        let mut ends = vec![Vec::new(); picks.len()];
        let mut land = |ri: usize, _: usize, l: &[f32]| ends[ri] = l.to_vec();
        let queue = std::mem::take(&mut self.queue);
        let runs: Vec<Run<'_>> = picks.iter().map(|&(i, n)| queue[i].next(n)).collect();
        let ticked = if ticks > 0 {
            let beside = Beside {
                runs: &runs,
                land: &mut land,
            };
            tick(self, Some(beside))
        } else {
            self.pass(&runs, Kind::Prompt, &mut Out::Logits(&mut land))
                .and_then(|()| tick(self, None))
        };
        self.queue = queue;
        let ticked = ticked?;
        Ok((ticked, self.read(&picks, ends)))
    }

    /// The queue once `picks` have run, and the prompts that ends: slot, last
    /// logits, length.
    fn read(
        &mut self,
        picks: &[(usize, usize)],
        ends: Vec<Vec<f32>>,
    ) -> Vec<(usize, Vec<f32>, usize)> {
        let mut finished = Vec::new();
        for (l, &(i, n)) in ends.into_iter().zip(picks) {
            let q = &mut self.queue[i];
            q.done += n;
            q.begun = true;
            if q.done == q.toks.len() {
                finished.push((q.slot, l, q.toks.len()));
            }
        }
        self.queue.retain(|q| q.done < q.toks.len());
        for (slot, _, n) in &finished {
            self.file(*slot, n - 1);
        }
        finished
    }
}
