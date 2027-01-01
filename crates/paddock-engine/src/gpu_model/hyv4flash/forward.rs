//! One pass: per-slot row runs through the layers.
//!
//! Between two sublayers the residual state turns once: it takes the last
//! one's normed output and gives the next one its gated, normed read. Ahead of
//! an Engram layer the turn comes in two halves, the Engram's update between
//! them.
//!
//! Every projection takes the tiles that sum in one order at every width, and
//! nothing is elected by how many rows or streams there are. So a prompt's rows
//! are the same bits whatever shares their walk, and a tick's the same alone,
//! beside other streams, and in the round that verifies it. One row alone pays
//! 5 % for that against GEMVs of its own (9.6 ms a tick for 9.15); their
//! several-row twins took 16.3 ms over the 8 rows of a round, the tiles 14.3.
//!
//! On a pair of cards every sublayer's output is a sum over the ranks. A
//! prompt walk's crosses in f16, and so does its next input. Those from
//! [`DEAL_ROWS`] rows are dealt: a rank sums, folds and reads the state of its
//! own run of the rows alone, and the copy engines carry the rest while it
//! does (gpu/tp/lanes.rs). The rows' bits do not depend on it.

use cudarc::driver::CudaSlice;
use half::bf16;
use paddock_models::hyv4flash::{HyV4Attn, HyV4Block};

use super::load::{bad, blocks};
use super::pictures::Shown;
use super::{Attn, Engram, Ffn, HyV4FlashGpu, Moe, Scratch, kv, pictures};
use crate::gpu::{
    Cols, GpuExecutor, HY4_WIDTH, Hy4Into, Hy4Land, Hy4Read, IndexPool, Land, MlaRows, MlaSees,
    TpDeal, TpWire, tp_rows,
};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::mistral5::pack_plans;
use crate::gpu_model::qwen4exp::DensePlane;

/// Rows of logits a head launch lands.
pub(super) const HEAD_ROWS: usize = 64;
/// Most rows whose attention is dealt over [`SPLITS`] blocks a row.
pub(super) const SPLIT_ROWS: usize = 256;
/// Blocks such a row's keys go to, and what each kind of layer gives one.
pub(super) const SPLITS: usize = 8;
const SPAN_SPARSE: usize = 256;
const SPAN_WINDOW: usize = 64;

/// Rows from which a prompt walk's are dealt to the ranks, and from which they
/// cross in two groups: the first one's work covers the second's crossing.
const DEAL_ROWS: usize = 256;
const TWO_GROUPS: usize = 1024;

/// Picks an expert has on average from which its rows go 64 to a block.
const WIDE_BLOCKS: usize = 4;

/// The Engram's norms take torch's own epsilon, not the config's.
const ENGRAM_EPS: f32 = f32::EPSILON;

/// Score bytes a launch of the index may take.
const SCORE_BUDGET: usize = 256 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Want {
    None,
    Last,
    All,
}

/// A slot's next rows, continuing where it stands.
#[derive(Clone, Copy)]
pub struct Run<'a> {
    pub slot: usize,
    pub ids: &'a [u32],
    pub want: Want,
}

/// Whose rows they are. It elects how the state turns and how a row's keys are
/// dealt, hence a row's bits; the two share a pass, and neither's bits know of
/// the other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// chunks of prompts
    Prompt,
    /// a row, or a few to verify, a slot
    Tick,
}

/// Where the wanted rows go.
pub(crate) enum Out<'o> {
    /// logits to `(run, row, logits)`
    Logits(&'o mut dyn FnMut(usize, usize, &[f32])),
    /// sampled by plan, in wanted order, each under the stop mask of the row
    /// of the service's call it is; a `Host` plan's row comes back whole
    Sampled(
        &'o [(usize, crate::generator::RowSample)],
        &'o mut crate::generator::SampledStep,
    ),
    /// no row is wanted
    Nowhere,
}

/// Prompts' rows that go in the pass of a tick's.
pub(crate) struct Beside<'a> {
    pub runs: &'a [Run<'a>],
    /// logits to `(run, row, logits)`
    pub land: &'a mut dyn FnMut(usize, usize, &[f32]),
}

/// The pass's host-side tables.
struct Pass {
    n: usize,
    /// rows of prompts, which come first. The others are a tick's: attention
    /// dealt over [`SPLITS`] blocks a row, the state's turn over its own
    lead: usize,
    /// on a pair a prompt's rows read their state through f16, as if it had
    /// crossed
    pair: bool,
    /// how the prompts' rows cross where they are dealt, and the ones whose
    /// state is here (at its front)
    deal: Option<TpDeal>,
    mine: std::ops::Range<usize>,
    near: usize,
    /// prompts' among them
    near_lead: usize,
    /// complete groups the furthest row sees
    groups: usize,
    far_rows: Vec<u32>,
    /// rows the Engram updates
    engram: usize,
    /// rows that are of pictures
    shown: Vec<Shown>,
    /// (pass row, run, row in it)
    wanted: Vec<(usize, usize, usize)>,
}

/// Of `n` rows, the first `lead` a prompt's: the launches, `(from, rows, a
/// tick's)`.
fn sides(lead: usize, n: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let prompts = (lead > 0).then_some((0, lead, false));
    let ticks = (lead..n).step_by(SPLIT_ROWS);
    prompts
        .into_iter()
        .chain(ticks.map(move |at| (at, SPLIT_ROWS.min(n - at), true)))
}

/// What the state has yet to take.
#[derive(Clone, Copy)]
enum Owed<'a> {
    Nothing,
    Embedding,
    Output(&'a CudaSlice<bf16>),
}

impl<'a> Owed<'a> {
    fn is_nothing(self) -> bool {
        matches!(self, Owed::Nothing)
    }

    /// ... from `y`.
    fn of(self, y: &'a CudaSlice<f32>) -> Hy4Land<'a> {
        match self {
            Owed::Nothing => Hy4Land::Not,
            Owed::Embedding => Hy4Land::Init(y),
            Owed::Output(norm) => Hy4Land::Write { y, norm },
        }
    }
}

/// `y = W x`.
pub(super) fn project(
    e: &GpuExecutor,
    w: &DensePlane,
    x: &CudaSlice<bf16>,
    y: &mut CudaSlice<f32>,
    n: usize,
) -> Result<(), GpuModelError> {
    let DensePlane::Bf16(t) = w else {
        return Err(bad("a dense plane that is not bf16"));
    };
    if !e.bf16_gemm_inv16(t, (t.dims[1], 0), x, 0, y, None, n)? {
        return Err(bad(format!("the bf16 tiles declined {:?}", t.dims)));
    }
    Ok(())
}

/// A projection's input.
pub(super) fn land(x: &mut CudaSlice<bf16>) -> Land<'_> {
    Land {
        f: None,
        b: Some(x),
    }
}

fn width(w: &DensePlane) -> usize {
    w.in_out().1
}

impl HyV4FlashGpu {
    /// Seat `runs`, the first `prompts` of them prompts', behind what their
    /// slots hold and lay the pass out.
    fn plan(&mut self, runs: &[Run<'_>], prompts: usize) -> Result<Pass, GpuModelError> {
        let n: usize = runs.iter().map(|r| r.ids.len()).sum();
        let lead: usize = runs[..prompts].iter().map(|r| r.ids.len()).sum();
        if n == 0 || n > self.scratch.rows || runs.len() > 0xffff {
            return Err(GpuModelError::Config(format!(
                "hy_v4_flash: a pass of {n} rows, {} runs (max {} rows)",
                runs.len(),
                self.scratch.rows
            )));
        }
        let (mut row_sp, mut run_of) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut ids, mut pos3) = (Vec::with_capacity(n), Vec::with_capacity(3 * n));
        let mut far_sp = Vec::with_capacity(n);
        let (mut near, mut far_rows, mut wanted) = (Vec::new(), Vec::new(), Vec::new());
        let mut run_len = Vec::with_capacity(runs.len());
        let mut firsts = Vec::with_capacity(runs.len());
        let mut shown = Vec::new();
        let ratio = self.cfg.index.ratio;
        let mut groups = 0;
        for (ri, r) in runs.iter().enumerate() {
            let twice = runs[..ri].iter().any(|q| q.slot == r.slot);
            if r.slot >= self.kv.slots || twice || r.ids.is_empty() {
                return Err(GpuModelError::Config(format!(
                    "hy_v4_flash: slot {} of {}: empty, twice or not seated",
                    r.slot, self.kv.slots
                )));
            }
            let at = self.kv.len(r.slot);
            if at + r.ids.len() > self.max_ctx {
                return Err(GpuModelError::ContextExceeded {
                    got: at + r.ids.len(),
                    max: self.max_ctx,
                });
            }
            self.seat(r.slot, r.ids)?;
            let first = ids.len();
            firsts.push((r.slot, at, r.ids.len()));
            self.kv.pictures[r.slot].shown((at, at + r.ids.len()), first, &mut shown)?;
            run_len.push(r.ids.len() as u32);
            for (i, &id) in r.ids.iter().enumerate() {
                let (row, pos) = ((first + i) as u32, at + i);
                let slot = (r.slot as u32) << 24;
                ids.push(if id & pictures::ROW == 0 {
                    id
                } else {
                    self.cfg.image_token
                });
                row_sp.push(slot | pos as u32);
                pos3.extend(self.kv.pictures[r.slot].turn(pos));
                run_of.push((i as u32) << 16 | ri as u32);
                let closed = pos / ratio;
                far_sp.push(slot | closed.saturating_sub(1) as u32);
                if closed < self.cfg.index.groups {
                    near.push(row);
                } else {
                    far_rows.push(row);
                    groups = groups.max(closed);
                }
            }
            match r.want {
                Want::None => {}
                Want::Last => {
                    let i = r.ids.len() - 1;
                    wanted.push((first + i, ri, i));
                }
                Want::All => wanted.extend((0..r.ids.len()).map(|i| (first + i, ri, i))),
            }
        }
        let toks: Vec<(&[u32], usize, usize)> = firsts
            .iter()
            .map(|&(slot, at, n)| (self.kv.toks[slot].as_slice(), at, n))
            .collect();
        let pair = self.exec.tp().is_some();
        let at = self.exec.tp().map_or(0, |l| l.at.rank);
        let ranks = self.exec.tp().map_or(1, |l| l.at.ranks);
        let deal = if pair && lead >= DEAL_ROWS {
            let groups = if lead < TWO_GROUPS { 1 } else { 2 };
            self.exec
                .tp_deal(&tp_rows(lead, ranks), self.cfg.hidden, groups)
        } else {
            None
        };
        let mine = deal.as_ref().map_or(0..lead, |d| d.run(at));
        let engram = self.tables.stage(&toks, mine.clone(), lead)?;
        let (e, s) = (&self.exec, &mut self.scratch);
        e.m5_htod_at(&ids, &mut s.ids, 0)?;
        e.m5_htod_at(&row_sp, &mut s.row_sp, 0)?;
        e.m5_htod_at(&pos3, &mut s.pos3, 0)?;
        e.m5_htod_at(&run_of, &mut s.run_of, 0)?;
        e.m5_htod_at(&run_len, &mut s.run_len, 0)?;
        if !near.is_empty() {
            e.m5_htod_at(&near, &mut s.near, 0)?;
        }
        if !far_rows.is_empty() {
            e.m5_htod_at(&far_sp, &mut s.far_sp, 0)?;
        }
        if !engram.is_empty() {
            e.m5_htod_at(&engram, &mut s.eg_at, 0)?;
        }
        Ok(Pass {
            n,
            lead,
            pair,
            deal,
            mine,
            near: near.len(),
            near_lead: near.partition_point(|&r| (r as usize) < lead),
            groups,
            far_rows,
            engram: engram.len(),
            shown,
            wanted,
        })
    }

    /// Run `runs`; the wanted rows go to `out`.
    pub(crate) fn pass(
        &mut self,
        runs: &[Run<'_>],
        kind: Kind,
        out: &mut Out<'_>,
    ) -> Result<(), GpuModelError> {
        match kind {
            Kind::Prompt => self.walk(runs, runs.len(), (out, &mut Out::Nowhere)),
            Kind::Tick => self.walk(runs, 0, (&mut Out::Nowhere, out)),
        }
    }

    /// A tick's `runs`, and the prompts' rows `beside` them: one pass reads the
    /// experts once for both, and with many streams it reads nearly all of them
    /// anyway.
    pub(crate) fn pass_beside(
        &mut self,
        runs: &[Run<'_>],
        beside: Option<Beside<'_>>,
        out: &mut Out<'_>,
    ) -> Result<(), GpuModelError> {
        let Some(Beside { runs: lead, land }) = beside else {
            return self.pass(runs, Kind::Tick, out);
        };
        let all = [lead, runs].concat();
        self.walk(&all, lead.len(), (&mut Out::Logits(land), out))
    }

    /// The first `prompts` of `runs` are prompts'; each side has its `out`.
    fn walk(
        &mut self,
        runs: &[Run<'_>],
        prompts: usize,
        (lead_out, out): (&mut Out<'_>, &mut Out<'_>),
    ) -> Result<(), GpuModelError> {
        let spans: Vec<(usize, usize)> = runs.iter().map(|r| (r.slot, r.ids.len())).collect();
        self.look(&spans)?;
        let p = self.plan(runs, prompts)?;
        let e = self.exec.clone();
        e.embed_gather_bf16(
            &self.embed,
            &self.scratch.ids,
            &mut self.scratch.y,
            self.cfg.hidden,
            p.n,
            1.0,
        )?;
        let w = self.cfg.hidden;
        for x in &p.shown {
            let y = &mut self.scratch.y;
            e.copy_region(&x.embd.embd, x.src * w, y, x.dst * w, x.len * w)?;
        }
        let mut owed = Owed::Embedding;
        let Self {
            layers,
            exit,
            scratch: s,
            kv,
            tables,
            cfg,
            inv,
            ..
        } = self;
        let eps = (cfg.hc_eps, cfg.hc_magnitude, cfg.eps);
        for l in layers.iter() {
            if let Some(g) = l.engram.as_ref().filter(|_| p.engram > 0) {
                turn(&e, s, owed, None, eps, &p)?;
                owed = Owed::Nothing;
                engram(&e, g, tables, s, &p)?;
            }
            turn(&e, s, owed, Some(&l.attn_in), eps, &p)?;
            let window = match cfg.blocks[l.il] {
                HyV4Block::Sparse => None,
                HyV4Block::Window => Some(cfg.window),
            };
            attention(&e, &l.attn, window, cfg, inv, s, kv, &p)?;
            turn(&e, s, Owed::Output(&l.attn.post), Some(&l.ffn_in), eps, &p)?;
            match &l.ffn {
                Ffn::Dense(d) => dense(&e, (&d.0, &d.1), s, p.n)?,
                Ffn::Moe(m) => experts(&e, m, cfg, s, &p)?,
            }
            owed = Owed::Output(&l.ffn_post);
        }
        if !p.wanted.is_empty() {
            turn(&e, s, owed, Some(exit), eps, &p)?;
            self.keep(runs)?;
            let (lead, rest) = p
                .wanted
                .split_at(p.wanted.partition_point(|w| w.0 < p.lead));
            self.land_rows(lead, 0, lead_out)?;
            self.land_rows(rest, prompts, out)?;
        }
        for r in runs {
            self.file_cuts(r.slot, r.ids.len());
            self.kv.settle(r.slot);
        }
        Ok(())
    }

    /// The head over the `wanted` rows of the final read, of runs from `first`
    /// on.
    fn land_rows(
        &mut self,
        wanted: &[(usize, usize, usize)],
        first: usize,
        out: &mut Out<'_>,
    ) -> Result<(), GpuModelError> {
        let e = self.exec.clone();
        let (w, v) = (self.cfg.hidden, self.cfg.vocab);
        for (ci, chunk) in wanted.chunks(HEAD_ROWS).enumerate() {
            let k = chunk.len();
            let s = &mut self.scratch;
            for (j, &(row, _, _)) in chunk.iter().enumerate() {
                e.copy_region(&s.x, row * w, &mut s.head_x, j * w, w)?;
            }
            let y = s.head_part.as_mut().unwrap_or(&mut s.logits);
            project(&e, &self.head, &s.head_x, y, k)?;
            if let Some(part) = &s.head_part {
                e.tp_gather(part, &mut s.logits, k, &self.head_widths)?;
            }
            match out {
                Out::Nowhere => {}
                Out::Logits(each) => {
                    let host = e.m5_to_host(&s.logits, k * v)?;
                    for (&(_, run, r), l) in chunk.iter().zip(host.chunks_exact(v)) {
                        each(run - first, r, l);
                    }
                }
                Out::Sampled(plans, step) => {
                    let base = ci * HEAD_ROWS;
                    let (rows, plans): (Vec<_>, Vec<_>) =
                        plans[base..base + k].iter().copied().unzip();
                    self.stop.launch(&e, &mut s.logits, 0, v, &rows)?;
                    let (par, tpar) = pack_plans(&plans);
                    e.m5_htod_at(&par, &mut s.d_par, 0)?;
                    e.sample_rows_at(&s.logits, &s.d_par, 0, &mut s.picks, 0, k, v)?;
                    if let Some(t) = tpar {
                        e.m5_htod_at(&t, &mut s.d_tpar, 0)?;
                        let (l, a, b, o) = (&s.logits, &s.d_par, &s.d_tpar, &mut s.picks);
                        e.sample_rows_t_at(l, a, 0, b, 0, o, 0, k, v)?;
                        e.sample_rows_p_at(l, a, 0, b, 0, o, 0, k, v)?;
                    }
                    step.ids.extend(e.m5_to_host(&s.picks, k)?);
                    let whole = |p: &crate::generator::RowSample| {
                        matches!(p, crate::generator::RowSample::Host)
                    };
                    if plans.iter().any(whole) {
                        let host = e.m5_to_host(&s.logits, k * v)?;
                        for (j, l) in host.chunks_exact(v).enumerate() {
                            if whole(&plans[j]) {
                                step.host_rows.push((base + j, l.to_vec()));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Gates: one held layer alone, over `ids` as slot 0's whole sequence, from
    /// the state it starts with to the one it leaves (`[rows][3072][4]`).
    pub fn layer_alone(
        &mut self,
        at: usize,
        ids: &[u32],
        kind: Kind,
        state: &[f32],
    ) -> Result<Vec<f32>, GpuModelError> {
        let run = Run {
            slot: 0,
            ids,
            want: Want::None,
        };
        let p = self.plan(&[run], (kind == Kind::Prompt) as usize)?;
        let e = self.exec.clone();
        if p.pair {
            return Err(bad("a layer alone on one card only"));
        }
        let (s, kv, cfg) = (&mut self.scratch, &mut self.kv, &self.cfg);
        e.m5_htod_at(state, &mut s.h, 0)?;
        let eps = (cfg.hc_eps, cfg.hc_magnitude, cfg.eps);
        let l = &self.layers[at];
        if let Some(g) = l.engram.as_ref().filter(|_| p.engram > 0) {
            engram(&e, g, &self.tables, s, &p)?;
        }
        turn(&e, s, Owed::Nothing, Some(&l.attn_in), eps, &p)?;
        let window = (cfg.blocks[l.il] == HyV4Block::Window).then_some(cfg.window);
        attention(&e, &l.attn, window, cfg, &self.inv, s, kv, &p)?;
        turn(&e, s, Owed::Output(&l.attn.post), Some(&l.ffn_in), eps, &p)?;
        match &l.ffn {
            Ffn::Dense(d) => dense(&e, (&d.0, &d.1), s, p.n)?,
            Ffn::Moe(m) => experts(&e, m, cfg, s, &p)?,
        }
        turn(&e, s, Owed::Output(&l.ffn_post), None, eps, &p)?;
        kv.settle(0);
        Ok(e.m5_to_host(&s.h, p.n * 4 * cfg.hidden)?)
    }

    /// Tokens `slot` holds.
    pub fn held(&self, slot: usize) -> usize {
        self.kv.len(slot)
    }

    /// Gates: empty slot 0.
    pub fn clear(&mut self) {
        self.kv.reset(0);
    }
}

/// From a sublayer's output, which each rank has its part of, to the next
/// one's input on every rank.
fn turn(
    e: &GpuExecutor,
    s: &mut Scratch,
    owed: Owed<'_>,
    read: Option<&Hy4Read>,
    eps: (f32, f32, f32),
    p: &Pass,
) -> Result<(), GpuModelError> {
    if owed.is_nothing() && read.is_none() {
        return Ok(());
    }
    let w = HY4_WIDTH;
    // both ranks have all of the embeddings: nothing has to cross
    let deal = p.deal.as_ref();
    let deal = deal.filter(|_| !matches!(owed, Owed::Embedding));
    if let Some(d) = deal.filter(|_| !owed.is_nothing()) {
        e.tp_send_sums(d, &s.y)?;
    }
    // a tick's rows are on every rank, and turn while the prompts' sums cross
    let from = if deal.is_some() { p.lead } else { 0 };
    if matches!(owed, Owed::Output(_)) && from < p.n {
        // f16 at every width, so that a round's rows are its ticks' bits
        let mut y = e.plane_part(&mut s.y, from * w);
        e.tp_reduce(&mut y, (p.n - from) * w, TpWire::F16)?;
    }
    for (at, n, tick) in sides(p.lead, p.n).filter(|r| r.0 >= from) {
        let y = e.plane_part(&mut s.y, at * w);
        let mut h = e.plane_part(&mut s.h, at * 4 * w);
        let mut gates = e.plane_part(&mut s.gates, at * 4);
        let mut x = e.plane_part(&mut s.x, at * w);
        let to = Hy4Into {
            x: land(&mut x),
            round: p.pair && !tick,
            wire: None,
        };
        let (read, part) = (read.map(|r| (r, to)), tick.then_some(&mut s.turn));
        e.hy4_turn(&mut h, owed.of(&y), &mut gates, read, eps, part, n)?;
    }
    if let Some(d) = deal {
        return dealt_turn(e, s, owed, read, eps, (p, d));
    }
    if p.deal.is_some() && p.mine.start > 0 {
        let (at, n) = (p.mine.start, p.mine.len());
        e.copy_within(&mut s.h, at * 4 * w, 0, n * 4 * w)?;
        e.copy_within(&mut s.gates, at * 4, 0, n * 4)?;
    }
    Ok(())
}

/// [`turn`] over this rank's rows of dealt prompts, whose sums are on their way,
/// a group of them at a time while others cross. The lanes ask that sums and
/// rows take turns, in one order on every rank: they do from the first layer's
/// output to the last read, also where an Engram makes two calls of one turn on
/// the rank that has rows for it.
fn dealt_turn(
    e: &GpuExecutor,
    s: &mut Scratch,
    owed: Owed<'_>,
    read: Option<&Hy4Read>,
    eps: (f32, f32, f32),
    (p, d): (&Pass, &TpDeal),
) -> Result<(), GpuModelError> {
    let (w, at) = (HY4_WIDTH, p.mine.start);
    let me = e.tp().map_or(0, |l| l.at.rank);
    let sums = s.sums.as_mut().ok_or_else(|| bad("no plane for sums"))?;
    for g in 0..d.groups() {
        if !owed.is_nothing() {
            e.tp_fold(d, g, &s.y, sums)?;
        }
        let of = d.of(me, g);
        if !of.is_empty() {
            let y = e.plane_part(sums, of.start * w);
            let mut h = e.plane_part(&mut s.h, of.start * 4 * w);
            let mut gates = e.plane_part(&mut s.gates, of.start * 4);
            let mut x = e.plane_part(&mut s.x, (at + of.start) * w);
            let mut wire = e.tp_rows_out(d, g)?;
            let to = Hy4Into {
                x: land(&mut x),
                round: true,
                wire: Some(&mut wire),
            };
            let read = read.map(|r| (r, to));
            e.hy4_turn(&mut h, owed.of(&y), &mut gates, read, eps, None, of.len())?;
        }
        if read.is_some() {
            e.tp_send_rows(d, g)?;
        }
    }
    if read.is_some() {
        e.tp_land(d, None, Some(&mut s.x))?;
    }
    Ok(())
}

fn engram(
    e: &GpuExecutor,
    g: &Engram,
    tables: &super::engram::Tables,
    s: &mut Scratch,
    p: &Pass,
) -> Result<(), GpuModelError> {
    let n = p.engram;
    let wide = g.kv.in_out().0;
    tables.upload(e, g.at, &mut s.eg_raw)?;
    e.hy4_engram_in(&s.eg_raw, (&g.norm, ENGRAM_EPS), &mut s.eg_in, n)?;
    e.convert_f32_bf16(&s.eg_in, &mut s.eg_in16, n * wide)?;
    project(e, &g.kv, &s.eg_in16, &mut s.eg_kv, n)?;
    Ok(e.hy4_engram(&mut s.h, &s.eg_kv, (&g.cols, ENGRAM_EPS), &s.eg_at, n)?)
}

/// An attention's input through its first planes: the rows into `bt`'s pages of
/// `pool`, and what they ask, in the latent's space, into `s.q`. Leaves both
/// projections (`s.pa`, `s.pb`) for the index and the output gate.
#[allow(clippy::too_many_arguments)]
pub(super) fn ask(
    e: &GpuExecutor,
    a: &Attn,
    (m, eps): (&HyV4Attn, f32),
    inv: &CudaSlice<f32>,
    s: &mut Scratch,
    bt: (&CudaSlice<u32>, usize),
    pool: &mut CudaSlice<u8>,
    n: usize,
) -> Result<(), GpuModelError> {
    project(e, &a.inp, &s.x, &mut s.pa, n)?;
    let rows = MlaRows {
        row_sp: &s.row_sp,
        pos3: &s.pos3,
        n,
    };
    let pa = |off| Cols {
        y: &s.pa,
        stride: width(&a.inp),
        off,
    };
    e.mla_store(pa(m.q_lora), (&a.c_norm, eps), inv, rows, bt, pool)?;
    let norm = (&a.q_norm, eps);
    e.rmsnorm_at(pa(0), norm, m.q_lora, land(&mut s.qc), n)?;
    project(e, &a.qb, &s.qc, &mut s.pb, n)?;
    let pb = Cols {
        y: &s.pb,
        stride: width(&a.qb),
        off: 0,
    };
    Ok(e.mla_query(pb, &a.k, a.heads, inv, rows, &mut s.q)?)
}

/// Attended latents to the sublayer's output: values, gate, projection.
pub(super) fn answer(
    e: &GpuExecutor,
    a: &Attn,
    m: &HyV4Attn,
    s: &mut Scratch,
    n: usize,
) -> Result<(), GpuModelError> {
    let gate = Cols {
        y: &s.pa,
        stride: width(&a.inp),
        off: m.q_lora + m.kv_lora + m.rope,
    };
    e.mla_values(&s.lat, gate, &a.v, a.heads, &mut s.mid, n)?;
    project(e, &a.out, &s.mid, &mut s.y, n)
}

#[allow(clippy::too_many_arguments)]
fn attention(
    e: &GpuExecutor,
    a: &Attn,
    window: Option<usize>,
    c: &paddock_models::hyv4flash::HyV4FlashConfig,
    inv: &[CudaSlice<f32>; 2],
    s: &mut Scratch,
    kv: &mut kv::Kv,
    p: &Pass,
) -> Result<(), GpuModelError> {
    let (n, m, heads) = (p.n, &c.attn, a.heads);
    let far = p.far_rows.len();
    let inv = &inv[window.is_some() as usize];
    let (store, pool) = if window.is_some() {
        (&kv.window, &mut kv.wrows[a.at])
    } else {
        (&kv.sparse, &mut kv.rows[a.at])
    };
    let bt = (&store.bt, store.stride);
    ask(e, a, (m, c.eps), inv, s, bt, pool, n)?;
    let rows = MlaRows {
        row_sp: &s.row_sp,
        pos3: &s.pos3,
        n,
    };
    let sink = (heads, &a.sink);
    // the first `$n` rows a list names, `$lead` of them prompts'
    macro_rules! attend {
        ($list:ident[$n:expr], $lead:expr, $sees:expr, $span:expr) => {
            for (at, n, tick) in sides($lead, $n) {
                let list = e.plane_part(&mut s.$list, at);
                e.mla_attn(
                    &s.q,
                    sink,
                    Some((&list, n)),
                    rows,
                    $sees,
                    bt,
                    pool,
                    &mut s.lat,
                    tick.then_some((SPLITS, $span, &mut s.part)),
                )?
            }
        };
    }
    if let Some(last) = window {
        attend!(every[n], p.lead, MlaSees::Last(last), SPAN_WINDOW);
        return answer(e, a, m, s, n);
    }

    let pa = |off| Cols {
        y: &s.pa,
        stride: width(&a.inp),
        off,
    };
    let token_key = m.q_lora + m.kv_lora + m.rope + heads * m.v_dim;
    let head_weights = token_key + c.index.dim;
    if let Some(ix) = &a.index {
        let w = IndexPool {
            token_norm: &ix.token_norm,
            value: &ix.value,
            gate: &ix.gate,
            ape: &ix.ape,
            key_norm: &ix.key_norm,
            eps: c.eps,
        };
        e.ipool_keys(
            pa(token_key),
            &w,
            inv,
            rows,
            (&s.run_of, &s.run_len),
            bt,
            &mut kv.rings[a.at],
            &mut kv.keys[a.at],
        )?;
    }
    if p.near > 0 {
        attend!(near[p.near], p.near_lead, MlaSees::Last(0), SPAN_SPARSE);
    }
    if far > 0 {
        let k = c.index.groups - 1;
        let mut sel = e.plane_part(&mut s.sel, a.sel * s.rows * k);
        let per = (SCORE_BUDGET / (4 * p.groups)).clamp(8, 1024);
        let want = per.min(far) * p.groups;
        if s.scores.as_ref().is_none_or(|x| x.len() < want) {
            s.scores = Some(e.alloc(want)?);
        }
        let scores = s.scores.as_mut().ok_or_else(|| bad("no score plane"))?;
        for some in p.far_rows.chunks(per) {
            e.m5_htod_at(some, &mut s.far, 0)?;
            let ask = Cols {
                y: &s.pb,
                stride: width(&a.qb),
                off: heads * m.qk_dim(),
            };
            e.ipool_scores(
                ask,
                pa(head_weights),
                inv,
                rows,
                (&s.far, some.len()),
                bt,
                &kv.keys[a.at],
                (&mut *scores, p.groups),
            )?;
            e.m5_topk(
                scores,
                p.groups,
                &s.far_sp,
                &s.far,
                &mut sel,
                &mut s.count,
                some.len(),
                k,
            )?;
            let sees = MlaSees::Groups {
                sel: &sel,
                k,
                count: &s.count,
            };
            let lead = some.partition_point(|&r| (r as usize) < p.lead);
            attend!(far[some.len()], lead, sees, SPAN_SPARSE);
        }
    }
    answer(e, a, m, s, n)
}

pub(super) fn dense(
    e: &GpuExecutor,
    (gu, down): (&DensePlane, &DensePlane),
    s: &mut Scratch,
    n: usize,
) -> Result<(), GpuModelError> {
    let (ff, _) = down.in_out();
    project(e, gu, &s.x, &mut s.pa, n)?;
    let gu = Cols {
        y: &s.pa,
        stride: 2 * ff,
        off: 0,
    };
    let to = land(&mut s.mid);
    e.moe_fold_gated(&s.epart, false, (0, 0), (gu, ff), to, n)?;
    project(e, down, &s.mid, &mut s.y, n)
}

fn experts(
    e: &GpuExecutor,
    m: &Moe,
    c: &paddock_models::hyv4flash::HyV4FlashConfig,
    s: &mut Scratch,
    p: &Pass,
) -> Result<(), GpuModelError> {
    let (n, ne, k, lat) = (p.n, c.n_expert, c.n_expert_used, c.latent);
    project(e, &m.inp, &s.x, &mut s.pa, n)?;
    let pa = |off| Cols {
        y: &s.pa,
        stride: width(&m.inp),
        off,
    };
    let (shared, latent) = (ne, ne + 2 * c.shared_ff);
    let picks = (&mut s.eids, &mut s.ewts);
    e.moe_route_at(pa(0), &m.bias, picks, n, ne, k, c.moe_scale)?;
    let codes = (&mut s.xq, &mut s.xs);
    e.quantize_nvf4_gs_at(pa(latent), lat, codes, n, m.cal.gs_in)?;

    // the experts' rows grouped by expert, 64 to a block where there are enough
    // of them: the block does not show in the bits, the partials' f16 would
    let ring = e.has_nvf4_moe_ring() && c.moe_ff.is_multiple_of(256) && c.moe_ff <= 1024;
    let half = ring;
    let bm = if ring && n * k >= WIDE_BLOCKS * ne {
        64
    } else {
        32
    };
    let nb = blocks(n * k, ne, bm);
    let (srow, sslot, bexp) = (&mut s.srow, &mut s.sslot, &mut s.bexp);
    if bm == 64 {
        e.moe_align_bm(&s.eids, srow, sslot, bexp, n, k, ne, bm, nb)?;
    } else {
        e.moe_align_at(&s.eids, 0, srow, sslot, bexp, n, k, ne, nb)?;
    }
    let sorted = (&s.srow, &s.bexp);
    let cal = (&m.cal.gate_s2, &m.cal.up_s2, &m.cal.gs_mid);
    let done = e.nvf4_moe_gu_swiglu_lim(
        (&m.gate, &m.up),
        cal,
        sorted,
        (&s.xq, &s.xs),
        (&mut s.fq, &mut s.fs),
        (nb, bm),
        0,
        (c.swiglu_limit, ring),
    )?;
    if !done {
        return Err(bad("the expert kernels declined its gate and up planes"));
    }
    let sorted = (&s.srow, &s.sslot, &s.bexp);
    let down_s2 = &m.cal.down_s2;
    let codes = (&s.fq, &s.fs);
    let done = ring
        && e.nvf4_moe_down_ring(
            &m.down,
            Some(down_s2),
            sorted,
            &s.ewts,
            codes,
            &mut s.epart,
            k,
            (nb, bm, half),
            (0, n),
        )?;
    if !done {
        if half {
            return Err(bad("the expert kernels declined its down planes"));
        }
        e.nvf4_moe_down_bs_cal_at(
            &m.down,
            down_s2,
            sorted,
            &s.ewts,
            codes,
            &mut s.epart,
            (k, k, 0),
            nb,
            0,
        )?;
    }
    let gu = (pa(shared), c.shared_ff);
    e.moe_fold_gated(&s.epart, half, (k, lat), gu, land(&mut s.mid), n)?;
    project(e, &m.out, &s.mid, &mut s.y, n)
}
