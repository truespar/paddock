//! The decode band's linear attention: a GDN layer of a decode tick or a
//! verify walk in one launch from its projections on (pack slot 1222,
//! gpu/gdn_band.rs), over a state in f16 that is written once in sixteen
//! tokens.
//!
//! A slot comes into the band with its first decode walk (`Stand`): its state
//! is taken off its own planes (`recur`, `gdn_win`), which then stay as they
//! are. From there on the band has the state as of a position `base`, a
//! multiple of sixteen tokens further, and the rows since in a ring by
//! position. So a round that takes rows back has nothing to restore: the next
//! walk begins where they began and writes over them, and nothing of these
//! layers is copied, before a verify walk or after it.
//!
//! The chunks count from where the sequence came in, so a stream's bits depend
//! on that: a reply read on from a checkpoint is rounded at other tokens than
//! one that went on. They depend on nothing else. A mixed tick walks its decode
//! rows as a decode tick of their own, on the band, ahead of the prompts' walk
//! (chunked.rs), and a checkpoint takes the state at its position straight
//! into its record (`leave_into`) while the slot stays.
//!
//! Any other walk that moves a slot's state needs it in those planes again and
//! takes the slot out of the band first (`gdn_settle_for`), as the A/B arm does
//! that puts the decode rows into the prompts' walk
//! (`PADDOCK_Q4X_BAND_FUSED=1` in a development build). A prompt's slot has
//! nothing to leave with: what it held was dropped at its admission.
//!
//! The band holds the state in f16 whatever the class of the planes, so it
//! serves the f16 class alone (Qwen4's election, gdn_state.rs): under another
//! a tick would round the state where no prompt walk does.
//!
//! `PADDOCK_Q4X_GDN_BAND=0` in a development build keeps the slots' planes and
//! the verify rounds' saves and replays (spec.rs); so do another state class,
//! and a pack or a layer shape without the launch.

use super::super::gdn_shape;
use super::*;
use crate::gpu::{GDN_BAND_RUN, GdnBandRun, GdnWeights};

/// The tokens the state moves on by (deltanet/band.cuh).
const CHUNK: usize = 16;
// a verify round's widest chunk is a run of the launch
const _: () = assert!(spec::VERIFY_MAX_CHUNK <= GDN_BAND_RUN);
/// Where a slot's sequence stands in the band.
#[derive(Clone, Copy)]
struct Stand {
    /// the position it came in at
    since: usize,
    /// the position its state is of
    base: usize,
    /// no walk has taken the state off its own plane yet
    fresh: bool,
}

pub(crate) struct GdnBand {
    /// a GDN layer's: every slot's state and rows
    planes: Vec<Option<CudaSlice<u8>>>,
    stand: Vec<Option<Stand>>,
    /// the walk's runs (`GdnBandRun`), where its launches - a captured tick's
    /// among them - read them
    runs: CudaSlice<u32>,
    /// those of the last leaves, a table a lane (lane.rs): one's may still be
    /// read as the other writes its next
    left: CudaSlice<u32>,
}

/// A layer of a walk on the band.
pub(super) struct Walk<'a> {
    pub(super) band: &'a mut GdnBand,
    pub(super) li: usize,
    pub(super) n_runs: usize,
}

impl GdnBand {
    /// The band of a `slots`-wide instance; `None` where it is declined.
    pub(super) fn new(
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        layers: &[super::super::Qwen4ExpLayer],
        slots: usize,
    ) -> Result<Option<Self>, GpuModelError> {
        // (the A/B arm of verify rows off the tick's class keeps its own path)
        if paddock_models::dev_var!("PADDOCK_Q4X_GDN_BAND").is_ok_and(|v| v == "0")
            || !spec::verify_exact_on()
            || c.gdn_v_dim != c.gdn_k_dim
        {
            return Ok(None);
        }
        // (another board, or Flash-Next's f32 state, is an election, not a loss)
        let expected = c.qwen4 && e.compute_capability() == (12, 1);
        // two bytes are f16 here: the pack declines bf16's slot itself
        if GpuExecutor::dn_state_esz() != 2 {
            if expected {
                tracing::info!(
                    "qwen4exp: GDN state not in f16: decode walks keep it in its planes, not the \
                     band"
                );
            }
            return Ok(None);
        }
        let mut planes = Vec::with_capacity(layers.len());
        for l in layers {
            planes.push(match &l.mixer {
                MixerW::Gdn(w) => {
                    let Some(bytes) = e.gdn_band_slot(gdn_shape(c, w.tiled_heads)) else {
                        if expected {
                            tracing::warn!(
                                "qwen4exp: no launch for this linear attention's decode walks \
                                 (pack slot 1221): they keep the state in the slots' planes"
                            );
                        }
                        return Ok(None);
                    };
                    Some(e.alloc_u8(slots * bytes)?)
                }
                MixerW::Attn(_) => None,
            });
        }
        Ok(Some(Self {
            planes,
            stand: vec![None; slots],
            runs: e.alloc_u32(slots * GdnBandRun::WORDS)?,
            left: e.alloc_u32(2 * slots * GdnBandRun::WORDS)?,
        }))
    }

    /// The table of the walk about to run: its runs `(slot, first row, rows,
    /// position)`. The record moves on here, before the walk, so this comes
    /// behind `back_rows`: a tick that finds no page there is run again. A walk
    /// that fails leaves these slots' band in no known state, and their
    /// sequences end with it (the service fails the tick's every slot). Nothing
    /// reads the record of such a slot again before `forget`, which every way
    /// back into a slot passes (`release_inactive_slots`, `reset_slot`,
    /// `prefix_resume`).
    pub(super) fn stage(
        &mut self,
        e: &GpuExecutor,
        walk: impl Iterator<Item = (usize, usize, usize, usize)>,
    ) -> Result<(), GpuModelError> {
        let mut runs = Vec::new();
        for (slot, off, len, pos) in walk {
            let at = self.stand[slot].get_or_insert(Stand {
                since: pos,
                base: pos,
                fresh: true,
            });
            let behind = pos.wrapping_sub(at.base);
            if behind >= 2 * CHUNK || len > GDN_BAND_RUN {
                return Err(GpuModelError::Unsupported(format!(
                    "gdn band: slot {slot} walks {len} rows from {pos}, its state is of {}",
                    at.base
                )));
            }
            runs.push((
                // a state that moves on costs its way back to memory as well,
                // a run past its chunk a pass over it: those blocks first
                (behind < CHUNK, behind + len <= CHUNK),
                GdnBandRun {
                    slot: slot as u32,
                    off: off as u32,
                    len: len as u32,
                    pos: pos as u32,
                    base: at.base as u32,
                    since: at.since as u32,
                    fresh: u32::from(at.fresh),
                    to: slot as u32,
                },
            ));
            at.fresh = false;
            if behind >= CHUNK {
                at.base += CHUNK;
            }
        }
        runs.sort_by_key(|r| r.0);
        let words: Vec<u32> = runs.into_iter().flat_map(|r| r.1.words()).collect();
        e.upload_u32(&words, &mut self.runs)?;
        Ok(())
    }

    /// Whether the slot's state is here, not in its own planes.
    pub(super) fn holds(&self, slot: usize) -> bool {
        self.stand[slot].is_some()
    }

    /// The slot's sequence is gone.
    pub(super) fn forget(&mut self, slot: usize) {
        self.stand[slot] = None;
    }

    /// The slots of `pick` that stand in the band leave it: their state at
    /// `pos` back into their own planes.
    #[allow(clippy::too_many_arguments)]
    fn settle(
        &mut self,
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        layers: &[super::super::Qwen4ExpLayer],
        recur: &mut [Option<CudaSlice<f32>>],
        win: &mut [Option<CudaSlice<f32>>],
        (lane, pos): (usize, &[usize]),
        pick: impl Fn(usize) -> bool,
    ) -> Result<(), GpuModelError> {
        let due: Vec<(usize, usize, u32)> = (0..self.stand.len())
            .filter(|&s| pick(s) && self.stand[s].is_some())
            .map(|s| (s, pos[s], s as u32))
            .collect();
        if due.is_empty() {
            return Ok(());
        }
        let first = self.leaves(e, lane, &due)?;
        for (li, l) in layers.iter().enumerate() {
            if let (MixerW::Gdn(w), Some(band), Some(r), Some(wi)) = (
                &l.mixer,
                self.planes[li].as_ref(),
                recur[li].as_mut(),
                win[li].as_mut(),
            ) {
                let runs = (&self.left, first, due.len());
                e.gdn_band_leave(gdn_shape(c, w.tiled_heads), band, runs, (r, wi), None)?;
            }
        }
        for (s, ..) in due {
            self.stand[s] = None;
        }
        Ok(())
    }

    /// `slot`'s state at `pos`, up to which the last walk's rows hold, into
    /// the record of a checkpoint. The slot stays where it stands. How many
    /// layers there were.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn leave_into(
        &mut self,
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        layers: &[super::super::Qwen4ExpLayer],
        recur: &mut [Option<CudaSlice<f32>>],
        win: &mut [Option<CudaSlice<f32>>],
        (lane, slot, pos): (usize, usize, usize),
        sink: &mut super::super::prefix::CkptSink<'_>,
    ) -> Result<usize, GpuModelError> {
        let first = self.leaves(e, lane, &[(slot, pos, 0)])?;
        let mut ord = 0;
        for (li, l) in layers.iter().enumerate() {
            if let (MixerW::Gdn(w), Some(band), Some(r), Some(wi)) = (
                &l.mixer,
                self.planes[li].as_ref(),
                recur[li].as_mut(),
                win[li].as_mut(),
            ) {
                let (so, wo) = (sink.state_off(0, ord), sink.win_off(0, ord));
                let to = Some((&mut *sink.pool, so, wo));
                e.gdn_band_leave(
                    gdn_shape(c, w.tiled_heads),
                    band,
                    (&self.left, first, 1),
                    (r, wi),
                    to,
                )?;
                ord += 1;
            }
        }
        Ok(ord)
    }

    /// Stage the runs of a leave, `(slot, position, slot of the target)`: the
    /// first of them in `left`.
    fn leaves(
        &mut self,
        e: &GpuExecutor,
        lane: usize,
        due: &[(usize, usize, u32)],
    ) -> Result<usize, GpuModelError> {
        let mut words = Vec::with_capacity(due.len() * GdnBandRun::WORDS);
        for &(slot, pos, to) in due {
            let at = self.stand[slot].ok_or_else(|| {
                GpuModelError::Unsupported(format!("gdn band: slot {slot} is not in it"))
            })?;
            if at.fresh || pos.wrapping_sub(at.base) >= 2 * CHUNK {
                return Err(GpuModelError::Unsupported(format!(
                    "gdn band: slot {slot} leaves at {pos}, its state is of {}",
                    at.base
                )));
            }
            words.extend(
                GdnBandRun {
                    slot: slot as u32,
                    pos: pos as u32,
                    base: at.base as u32,
                    since: at.since as u32,
                    to,
                    ..Default::default()
                }
                .words(),
            );
        }
        let first = lane * self.stand.len();
        e.upload_u32_at(&words, &mut self.left, first * GdnBandRun::WORDS)?;
        Ok(first)
    }
}

impl Walk<'_> {
    /// The layer from its projections (`d_qkv`, `d_zg`, off the block input
    /// `d_bi`) to the out projection's rows in `d_core`.
    pub(super) fn run(
        self,
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        w: &super::super::GdnW,
        sc: &mut Scratch,
        (state, win): (&CudaSlice<f32>, &CudaSlice<f32>),
        n: usize,
    ) -> Result<(), GpuModelError> {
        let weights = GdnWeights {
            ab: &w.ab.buf,
            ssm_a: &w.ssm_a.buf,
            dt: &w.dt_bias.buf,
            conv: &w.conv.buf,
            norm: &w.norm.buf,
            eps: c.eps,
        };
        let band = self.band.planes[self.li]
            .as_mut()
            .expect("a GDN layer's band");
        e.gdn_band(
            gdn_shape(c, w.tiled_heads),
            &weights,
            (&sc.d_bi, &sc.d_qkv, &sc.d_zg),
            (state, win),
            band,
            (&self.band.runs, self.n_runs, n),
            &mut sc.d_core,
        )?;
        Ok(())
    }
}

impl Qwen4ExpGpu {
    /// The slots of `pick` back in their own planes: the band's leave it. True
    /// where there is a band - then no slot has a pending commit either.
    pub(super) fn band_settle(
        &mut self,
        pick: impl Fn(usize) -> bool,
    ) -> Result<bool, GpuModelError> {
        let Self {
            exec: e,
            cfg: c,
            layers,
            recur,
            gdn_win,
            pos,
            band,
            lane_swapped,
            ..
        } = self;
        let Some(b) = band.as_mut() else {
            return Ok(false);
        };
        let at = (usize::from(*lane_swapped), &pos[..]);
        b.settle(e, c, layers, recur, gdn_win, at, pick)?;
        Ok(true)
    }

    /// A walk that moves the state planes of `slots` is about to run: they leave
    /// the band, and no other does. Without one every pending commit lands
    /// (`gdn_settle`).
    pub(super) fn gdn_settle_for(&mut self, slots: &[usize]) -> Result<(), GpuModelError> {
        if self.band_settle(|s| slots.contains(&s))? {
            return Ok(());
        }
        self.gdn_settle()
    }

    /// A decode tick over `rows` is about to run, their inputs staged and their
    /// positions not yet moved: the band's table, or without one every pending
    /// commit.
    pub(super) fn gdn_tick(&mut self, rows: &[(usize, u32)]) -> Result<(), GpuModelError> {
        let Some(b) = self.band.as_mut() else {
            return self.gdn_settle();
        };
        let pos = &self.pos;
        b.stage(
            &self.exec,
            rows.iter()
                .enumerate()
                .map(|(i, &(s, _))| (s, i, 1, pos[s])),
        )
    }
}
