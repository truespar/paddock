//! The hyper-connection passes of a walk: the combine that folds a block's
//! output into the 4-stream state (fused with the next mix's norm where it
//! can be), and the mix that reduces the state to the next block's input.
//! The state is f32, or f16 on a prompt walk (`Scratch::h16`, see
//! [`hs`] / [`hs_mut`]); the passes take whichever plane the walk keeps.

use super::*;
use crate::gpu::{
    HcBlock, HcChain, HcPlane, HcPlaneMut, MixedRows, Nvf4HcChain, Q4xHcOut, Q4xHcPlanes, TpWire,
};

/// `PADDOCK_Q4X_HC_F32` keeps every walk's hc state in f32 (A/B).
pub(super) fn hc_h16_enabled() -> bool {
    paddock_models::dev_var_os!("PADDOCK_Q4X_HC_F32").is_none()
}

/// The walk's hyper-connection state plane, read.
pub(super) fn hs<'a>(
    d_h: &'a CudaSlice<f32>,
    d_h16: &'a Option<CudaSlice<half::f16>>,
    h16: bool,
) -> HcPlane<'a> {
    match d_h16.as_ref().filter(|_| h16) {
        Some(p) => HcPlane::F16(p),
        None => HcPlane::F32(d_h),
    }
}

/// The walk's hyper-connection state plane, written.
pub(super) fn hs_mut<'a>(
    d_h: &'a mut CudaSlice<f32>,
    d_h16: &'a mut Option<CudaSlice<half::f16>>,
    h16: bool,
) -> HcPlaneMut<'a> {
    match d_h16.as_mut().filter(|_| h16) {
        Some(p) => HcPlaneMut::F16(p),
        None => HcPlaneMut::F32(d_h),
    }
}

/// Sum a sublayer's output over the ranks of a tensor-parallel group; nothing
/// on one card. A prompt walk's state is f16 the moment the combine stores
/// it, so its parts cross in f16; every other walk's cross exactly.
pub(super) fn tp_sum(e: &GpuExecutor, sc: &mut Scratch, n: usize) -> Result<(), GpuModelError> {
    // `PADDOCK_Q4X_NUDGE=3e-6`: one card's sublayer outputs off by that much,
    // which is what the split's other order of summing does to them. How far
    // the logits then move is the checkpoint's own sensitivity.
    if e.tp().is_none()
        && let Some(by) = paddock_models::dev_var!("PADDOCK_Q4X_NUDGE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
    {
        return Ok(e.scale(&mut sc.d_mix, 1.0 + by, n)?);
    }
    let wire = if sc.h16 { TpWire::F16 } else { TpWire::F32 };
    e.tp_reduce(&mut sc.d_mix, n, wire)
        .map_err(GpuModelError::from)
}

/// Rows from which a tensor-parallel prompt walk deals its hyper-connection
/// state out. Below, two exchanges cost more than the halved mixes save.
/// `PADDOCK_Q4X_HC_ROWS` moves it (0 = never), an A/B.
pub(super) fn split_from() -> usize {
    match paddock_models::dev_var!("PADDOCK_Q4X_HC_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 256,
    }
}

/// Deal the state out: from here each rank keeps the rows of its own run, at
/// the front of the plane, and the passes below work on those alone.
///
/// The mixers and experts still read every row - their input is gathered
/// after each mix, and their output, which every rank holds a part of, comes
/// back summed over the rank's own rows. That is an all-reduce in its two
/// halves: the bytes [`tp_sum`] moves, with the combine and the mix, which
/// work row by row, done once a row between the ranks instead of once a rank.
/// A prompt walk's rows are the same bits at every width (inv.rs), so with
/// exact wires the walk's answer does not change by a bit.
pub(super) fn split_state(
    e: &GpuExecutor,
    sc: &mut Scratch,
    n: usize,
    hw: usize,
) -> Result<(), GpuModelError> {
    let at = e.tp().expect("a split outside a group").at;
    let rows = crate::gpu::tp_rows(n, at.ranks);
    let mine = rows[at.rank].clone();
    if mine.start > 0 {
        let (from, len) = (mine.start * hw, mine.len() * hw);
        match sc.d_h16.as_mut().filter(|_| sc.h16) {
            Some(p) => e.copy_within(p, from, 0, len)?,
            None => e.copy_within(&mut sc.d_h, from, 0, len)?,
        }
    }
    sc.rows = rows;
    Ok(())
}

/// Every rank's rows of the state back on every rank; the drafter reads them.
pub(super) fn join_state(
    e: &GpuExecutor,
    sc: &mut Scratch,
    hw: usize,
) -> Result<(), GpuModelError> {
    let rows = std::mem::take(&mut sc.rows);
    match sc.d_h16.as_mut().filter(|_| sc.h16) {
        Some(p) => e.tp_spread_within(p, &mut sc.d_xn, &rows, hw)?,
        None => e.tp_spread_within(&mut sc.d_h, &mut sc.d_xn, &rows, hw)?,
    }
    Ok(())
}

/// Behind a prompt walk's last layer only its prompts' last rows, `ends`, are
/// read: the final mixer and the head run on those. Their normalized rows move
/// up to the front of the plane, and on a dealt walk they are what is dealt
/// from here ([`mixed`] over `ends.len()` rows); the state itself stays where
/// it is, each rank's own rows of it (`Scratch::dealt`), for the drafter.
/// A prompt walk's rows are the same bits at every width, so the answer is too.
pub(super) fn keep_ends(
    e: &GpuExecutor,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    ends: &[usize],
    n: usize,
    hw: usize,
) -> Result<(), GpuModelError> {
    let ranks = std::mem::take(&mut sc.rows);
    let mine = match e.tp().filter(|_| !ranks.is_empty()) {
        Some(l) => ranks[l.at.rank].clone(),
        None => 0..n,
    };
    let here = ends.iter().filter(|&i| mine.contains(i));
    let moves: Vec<_> = here.map(|&i| i - mine.start).enumerate().collect();
    for &(to, from) in moves.iter().filter(|(to, from)| to != from) {
        e.copy_within(&mut sc.d_xn, from * hw, to * hw, hw)?;
    }
    stage.narrow_pick(e, mine.len(), &moves)?;
    let before = |row: usize| ends.partition_point(|&i| i < row);
    sc.rows = ranks
        .iter()
        .map(|r| before(r.start)..before(r.end))
        .collect();
    sc.dealt = ranks;
    Ok(())
}

/// The rows of an `n`-row walk whose state this rank keeps.
pub(super) fn state_rows(e: &GpuExecutor, sc: &Scratch, n: usize) -> usize {
    match e.tp() {
        Some(l) if !sc.rows.is_empty() => sc.rows[l.at.rank].len(),
        _ => n,
    }
}

/// Run `mix`, which leaves a block input in `d_bi`, over the rows this rank
/// keeps (there may be none), and hand every rank all of them.
pub(super) fn mixed<T>(
    e: &GpuExecutor,
    sc: &mut Scratch,
    n: usize,
    h: usize,
    mix: impl FnOnce(&mut Scratch, usize) -> Result<T, GpuModelError>,
) -> Result<T, GpuModelError> {
    let wire = if sc.h16 { TpWire::F16 } else { TpWire::F32 };
    mixed_by(e, sc, (n, h, wire), mix)
}

/// [`mixed`], the rows crossing as `wire`.
pub(super) fn mixed_by<T>(
    e: &GpuExecutor,
    sc: &mut Scratch,
    (n, h, wire): (usize, usize, TpWire),
    mix: impl FnOnce(&mut Scratch, usize) -> Result<T, GpuModelError>,
) -> Result<T, GpuModelError> {
    if sc.rows.is_empty() {
        return mix(sc, n);
    }
    let m = state_rows(e, sc, n);
    std::mem::swap(&mut sc.d_bi, &mut sc.d_part);
    let out = mix(sc, m);
    std::mem::swap(&mut sc.d_bi, &mut sc.d_part);
    e.tp_spread(&sc.d_part, &mut sc.d_bi, &sc.rows, h, wire)?;
    out
}

/// Sum the ranks' parts of `d_mix` and run `fold`, which folds it into the
/// state, over the rows this rank keeps.
pub(super) fn summed<T>(
    e: &GpuExecutor,
    sc: &mut Scratch,
    n: usize,
    h: usize,
    fold: impl FnOnce(&mut Scratch, usize) -> Result<T, GpuModelError>,
) -> Result<T, GpuModelError> {
    if sc.rows.is_empty() {
        tp_sum(e, sc, n * h)?;
        return fold(sc, n);
    }
    let m = state_rows(e, sc, n);
    let wire = if sc.h16 { TpWire::F16 } else { TpWire::F32 };
    e.tp_scatter(&sc.d_mix, &mut sc.d_part, &sc.rows, h, wire)?;
    std::mem::swap(&mut sc.d_mix, &mut sc.d_part);
    let out = fold(sc, m);
    std::mem::swap(&mut sc.d_mix, &mut sc.d_part);
    out
}

/// Groups the rows of an `n`-row dealt walk cross in: two once the first
/// half's work covers the second half's crossing. `PADDOCK_Q4X_HC_GROUPS` sets
/// it (0 = the link's own kernels), an A/B.
fn groups(n: usize) -> usize {
    match paddock_models::dev_var!("PADDOCK_Q4X_HC_GROUPS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        Some(g) => g,
        None if n < 1024 => 1,
        None => 2,
    }
}

/// `PADDOCK_Q4X_HC_TURN=0` keeps the combine and the mix apart (A/B).
fn turn_enabled() -> bool {
    paddock_models::dev_var!("PADDOCK_Q4X_HC_TURN").as_deref() != Ok("0")
}

/// Whether [`turn`] takes the walk's next boundary.
fn turns<'a>(
    e: &GpuExecutor,
    sc: &Scratch,
    stage: &DenseStage,
    inj: Inj,
    next: &'a HcW,
) -> Option<Q4xHcPlanes<'a>> {
    let ours = sc.h16 && stage.inv && matches!(inj, Inj::Separate) && turn_enabled();
    stage.turn_planes(e, next).filter(|_| ours)
}

/// Ahead of a sublayer whose output [`turn`] hands to `next`: how a dealt
/// walk's sums will cross, for the sublayer to compute its peers' rows first
/// ([`sum_order`]) and send them off while it computes this rank's.
pub(super) fn expect(
    e: &GpuExecutor,
    sc: &mut Scratch,
    stage: &DenseStage,
    inj: Inj,
    next: &HcW,
    (n, h): (usize, usize),
) {
    let dealt = !sc.rows.is_empty() && turns(e, sc, stage, inj, next).is_some();
    let d = dealt.then(|| e.tp_deal(&sc.rows, h, groups(n))).flatten();
    sc.leaving = d.map(|d| (d, false));
}

/// The runs of an `n`-row walk a sublayer's last ops go over, one after
/// another, and how many of them are the peers': behind those it calls
/// [`send_sums`].
pub(super) fn sum_order(
    e: &GpuExecutor,
    sc: &Scratch,
    n: usize,
) -> (Vec<std::ops::Range<usize>>, usize) {
    match (&sc.leaving, e.tp()) {
        (Some((d, false)), Some(l)) if !d.run(l.at.rank).is_empty() => {
            let mine = d.run(l.at.rank);
            let mut runs: Vec<_> = others(n, &mine).collect();
            let peers = runs.len();
            runs.push(mine);
            (runs, peers)
        }
        _ => (std::iter::once(0..n).collect(), 0),
    }
}

/// The peers' rows of `d_mix` are there: off they go.
pub(super) fn send_sums(e: &GpuExecutor, sc: &mut Scratch) -> Result<(), GpuModelError> {
    if let Some((d, sent)) = sc.leaving.as_mut().filter(|(_, sent)| !sent) {
        e.tp_send_sums(d, &sc.d_mix)?;
        *sent = true;
    }
    Ok(())
}

/// From a sublayer's output to the next one's input on a prompt walk, in one
/// pass (slot 1188): [`combine`] and `next`'s [`hc_mix_pass`], the same bits.
/// On a dealt walk the rows cross in groups while others are worked on
/// (`gpu/tp/lanes.rs`), and only this rank's rows of the block input are there
/// after it: the sublayer brings in the others' with [`arrive`]. `None`, with
/// nothing done, off such a walk or where the lane's planes or the pack do not
/// take the pass.
pub(super) fn turn(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    inj: Inj,
    next: &HcW,
    n: usize,
) -> Result<Option<Inj>, GpuModelError> {
    let leaving = sc.leaving.take();
    let Some(w) = turns(e, sc, stage, inj, next) else {
        return Ok(None);
    };
    let h = c.hidden;
    if sc.rows.is_empty() {
        tp_sum(e, sc, n * h)?;
        if !on_rows(e, c, sc, stage, w, (0, 0, n), None)? {
            return Err(declined());
        }
        stage.narrow_input(n, true);
        return Ok(Some(inj));
    }
    let deal = || Some((e.tp_deal(&sc.rows, h, groups(n))?, false));
    let Some((d, sent)) = leaving.or_else(deal) else {
        return Ok(None);
    };
    let me = e.tp().expect("a deal outside a group").at.rank;
    if !sent {
        e.tp_send_sums(&d, &sc.d_mix)?;
    }
    for g in 0..d.groups() {
        let rows = d.of(me, g);
        e.tp_fold(&d, g, &sc.d_mix, &mut sc.d_part)?;
        if !rows.is_empty() {
            std::mem::swap(&mut sc.d_mix, &mut sc.d_part);
            let mut wire = e.tp_rows_out(&d, g)?;
            let at = (rows.start, d.run(me).start + rows.start, rows.len());
            let done = on_rows(e, c, sc, stage, w, at, Some(&mut wire));
            std::mem::swap(&mut sc.d_mix, &mut sc.d_part);
            if !done? {
                return Err(declined());
            }
        }
        e.tp_send_rows(&d, g)?;
    }
    stage.narrow_input(n, true);
    sc.coming = Some(d);
    Ok(Some(inj))
}

/// By then the sums are taken; [`DenseStage::turn_planes`] checked the shape.
fn declined() -> GpuModelError {
    GpuModelError::Unsupported("the pack declined a hyper-connection pass".into())
}

/// The pass over `rows` rows: the state, its logits and `d_mix` from this
/// rank's row `at` on, the block input and its bf16 copy from the walk's row
/// `to` on. `d_xn` is its scratch: nothing reads the normalized state after it.
fn on_rows(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    w: Q4xHcPlanes<'_>,
    (at, to, rows): (usize, usize, usize),
    wire: Option<&mut CudaSlice<half::f16>>,
) -> Result<bool, GpuModelError> {
    let (h, hc) = (c.hidden, c.hc_count);
    let state = sc.d_h16.as_mut().expect("a prompt walk's f16 state");
    let mut state = e.plane_part(state, at * hc * h);
    let mix = e.plane_part(&mut sc.d_mix, at * h);
    let mut inj = e.plane_part(&mut sc.d_inj, at * hc);
    let mut y = e.plane_part(&mut sc.d_bi, to * h);
    let mut y16 = stage.narrow_rest().map(|p| e.plane_part(p, to * h));
    let out = Q4xHcOut {
        y: &mut y,
        y16: y16.as_deref_mut(),
        wire,
    };
    let dims = (rows, h, c.eps);
    Ok(e.q4x_hc_turn(w, &mut state, &mix, &mut inj, &mut sc.d_xn, out, dims)?)
}

/// The block input's rows from the other ranks, where [`turn`] left them on
/// their way. `first` starts the sublayer on the rows this rank has while they
/// cross, and says whether it did; the rows it did are returned. Every
/// sublayer calls it before it reads the block input.
pub(super) fn arrive(
    e: &GpuExecutor,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    first: impl FnOnce(
        &mut Scratch,
        &mut DenseStage,
        std::ops::Range<usize>,
    ) -> Result<bool, GpuModelError>,
) -> Result<Option<std::ops::Range<usize>>, GpuModelError> {
    let Some(d) = sc.coming.take() else {
        return Ok(None);
    };
    let mine = d.run(e.tp().expect("a deal outside a group").at.rank);
    let done = !mine.is_empty() && first(sc, stage, mine.clone())?;
    e.tp_land(&d, Some(&mut sc.d_bi), stage.narrow_rest())?;
    Ok(done.then_some(mine))
}

/// The rows of an `n`-row walk beside `mine`.
pub(super) fn others(
    n: usize,
    mine: &std::ops::Range<usize>,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    [0..mine.start, mine.end..n]
        .into_iter()
        .filter(|r| !r.is_empty())
}

/// What a [`combine`] left the next mix ([`combine_leaves`]).
#[derive(Clone, Copy, Default)]
pub(super) struct Combined {
    /// `d_xn` holds that mix's normalized state
    pub(super) normed: bool,
    /// ...and `d_hcq` its down plane's mmq rows (slot 602)
    pub(super) preq: bool,
    /// no normalized state was stored (slot 606): the inject and the up + mix
    /// rebuild it from h off `d_hcaux[rn.0]` (slots 607 / 608) - or, with
    /// `rn.1`, the combine already folded the inject into `d_inj` (slot 609)
    pub(super) rn: Option<(usize, bool)>,
    /// whether the combine itself ran
    pub(super) left: Left,
    /// With [`Left::Tick`]: the block before was a MoE layer that left its
    /// output in parts ([`mix_sums`]) instead of summed in `d_mix`, and where
    /// its shared expert's gate logits lie
    pub(super) parts: Option<GateAt>,
    /// With [`Left::Walk`]: the block before left its output in halves
    /// ([`Halves`]) instead of `d_mix`
    h16: bool,
}

/// What the block behind a mix reads its input as. A mix in one launch lands
/// each of them; the passes land the f32 rows whoever reads them, and the
/// halves are made of those.
#[derive(Clone, Copy)]
pub(super) struct BiReads {
    /// `d_bi`
    pub(super) wide: bool,
    /// the block input of [`Halves`]
    pub(super) h16: bool,
    /// ...and of [`Codes`], made of the halves, which are nobody's afterwards
    pub(super) s8: bool,
    /// NVFP4 rows against this scale: of a mix in one launch alone, which says
    /// so in `Scratch::xq4_ready`
    pub(super) nvf4: Option<f32>,
}

impl BiReads {
    pub(super) const WIDE: Self = Self {
        wide: true,
        h16: false,
        s8: false,
        nvf4: None,
    };
    pub(super) const HALVES: Self = Self {
        wide: false,
        h16: true,
        s8: false,
        nvf4: None,
    };
    pub(super) const S8: Self = Self {
        s8: true,
        ..Self::HALVES
    };
}

impl Combined {
    /// With what the MoE layer before it left in parts ([`mix_sums`]). Only a
    /// combine that is the mix's to launch sums them: one that ran has read a
    /// `d_mix` that nothing wrote, which is an error here.
    pub(super) fn with_parts(mut self, parts: Option<GateAt>) -> Result<Self, GpuModelError> {
        if parts.is_some() && self.left != Left::Tick {
            return Err(GpuModelError::Unsupported(
                "qwen4exp: a MoE layer left its output in parts for a combine that ran \
                 without them"
                    .into(),
            ));
        }
        self.parts = parts;
        Ok(self)
    }
}

/// Whether a combine ran, or is the mix's to launch with its own passes: that
/// mix reads nothing but the state ([`tick_chain_runs`], [`walk_chain_runs`]),
/// and nothing reads the state or the block's output between the two.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Left {
    #[default]
    Ran,
    /// a decode walk's, all of them in one launch ([`tick_chain`])
    Tick,
    /// a prompt walk's, likewise ([`walk_chain`])
    Walk,
}

/// What reads the state a combine writes, as far as the combine can fuse it.
#[derive(Clone, Copy, Default)]
pub(super) struct NextMix<'a> {
    /// the grouped norm of whoever reads the state next
    norm: Option<&'a DeviceTensor>,
    /// the mix that norm belongs to and its `d_hcaux` index; None where it is
    /// the final mixer's or the MTP head's, whose planes take the normalized
    /// state alone
    mix: Option<(&'a HcW, usize)>,
    /// that mix whichever it is: what a walk may run in one launch with the
    /// combine ([`Left`])
    w: Option<&'a HcW>,
}

impl<'a> NextMix<'a> {
    /// A block's mix.
    pub(super) fn block(w: &'a HcW, idx: usize) -> Self {
        Self {
            norm: Some(&w.norm),
            mix: Some((w, idx)),
            w: Some(w),
        }
    }

    /// The final mixer's or an MTP head's, whose planes take the normalized
    /// state alone.
    pub(super) fn mixer(w: &'a HcW) -> Self {
        Self {
            norm: Some(&w.norm),
            mix: None,
            w: Some(w),
        }
    }

    /// The block mix that reads the state next, if a block's: what a
    /// tensor-parallel walk hands its rows to (`turn`, `expect`).
    pub(super) fn block_mix(&self) -> Option<&'a HcW> {
        self.mix.map(|(w, _)| w)
    }
}

/// What a [`combine`] leaves the mix behind it. The widths, the planes and the
/// device decide that, none of the rows: the sublayer in front of a combine
/// asks the same question before it runs ([`mix_sums`]).
#[allow(clippy::too_many_arguments)]
fn combine_leaves(
    e: &GpuExecutor,
    sc: &Scratch,
    inj: Inj,
    next: NextMix<'_>,
    n: usize,
    hc: usize,
    hidden: usize,
    stage: &DenseStage,
) -> Combined {
    if next.norm.is_none() {
        return Combined::default();
    }
    // a mix that runs in one launch takes the combine with it
    let left = match next.w.filter(|_| matches!(inj, Inj::Separate)) {
        Some(w) if tick_chain_runs(w, sc, n, stage) => Left::Tick,
        Some(w) if walk_chain_runs(w, sc, stage) => Left::Walk,
        _ => Left::Ran,
    };
    if left != Left::Ran {
        return Combined {
            left,
            ..Combined::default()
        };
    }
    // when the mix's down plane takes the pre-quantized pipe rung the norm
    // pass emits its rows too (slot 602)
    let preq = next
        .mix
        .is_some_and(|(w, _)| w.down.takes_preq_mmq(e, n, stage))
        && sc.d_hcq.len() >= super::super::hc_preq_bytes(hc * hidden, n);
    // REBUILD (slots 606 - 608): with the down on the pre-quantized rows, the
    // next mix's inject and up + mix are the state's only readers; when both
    // rebuild it from h the combine stores none - a [rows][hc*hidden] write a
    // call (bench/combine_rn_gb10_bench.cu, 1024 rows: the chain 1223 -> 1022
    // us, every output byte-identical)
    // ...and when the pack folds the next mix's inject into this pass (slot
    // 609), the second field says the logits are already in `d_inj`
    let rn = next
        .mix
        .filter(|(w, idx)| {
            preq && *idx < sc.d_hcaux.len() && hc_takes_rn(e, w, n, hc, hidden, stage)
        })
        .map(|(w, idx)| {
            let fold = hc_inj_fold_ok(e, w, n, hc, hidden, sc.d_injp.len());
            (idx, fold)
        });
    Combined {
        normed: true,
        preq,
        rn,
        left: Left::Ran,
        ..Combined::default()
    }
}

/// Whether the MoE layer about to run may leave its output in the parts its
/// launches make: `picks` a row in `d_moe_part`, the shared expert's in
/// `d_shd` under its gate. The mix behind it takes the combine with it
/// ([`tick_chain`]) and sums them where it reads them: the two launches that
/// would do that leave the memory idle, and the mix comes up behind them.
/// `PADDOCK_Q4X_MIX_SUMS=0` is the A/B.
#[allow(clippy::too_many_arguments)]
pub(super) fn mix_sums(
    e: &GpuExecutor,
    sc: &Scratch,
    inj: Inj,
    next: NextMix<'_>,
    n: usize,
    hc: usize,
    hidden: usize,
    picks: usize,
    stage: &DenseStage,
) -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            paddock_models::dev_var!("PADDOCK_Q4X_MIX_SUMS").as_deref(),
            Ok("0")
        )
    }) && sc.hc_words.as_ref().is_some_and(|w| w.sums(n, picks))
        && combine_leaves(e, sc, inj, next, n, hc, hidden, stage).left == Left::Tick
}

/// Apply the combine against whichever place the mix left its inject, FUSING
/// the grouped norm that consumes the result when there is one - which is
/// every combine except the one whose output a PLE layer modifies before the
/// next mix reads it. Says what it left for that mix ([`combine_leaves`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn combine(
    e: &GpuExecutor,
    sc: &mut Scratch,
    inj: Inj,
    next: NextMix<'_>,
    n: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
    stage: &mut DenseStage,
) -> Result<Combined, GpuModelError> {
    let mut leaves = combine_leaves(e, sc, inj, next, n, hc, hidden, stage);
    let Combined { preq, rn, left, .. } = leaves;
    if std::mem::take(&mut sc.out_h16) {
        // a block over halves: the mix in one launch reads them as they are
        leaves.h16 = left == Left::Walk;
        if let Some(h) = sc.halves.as_ref().filter(|_| !leaves.h16) {
            e.q4x_hc_widen_h16(&h.out, 0, &mut sc.d_mix, 0, n * hidden)?;
        }
    }
    let next_rn = next.mix;
    // xn's bf16 MIRROR: this kernel is the only writer of d_xn on the decode
    // path, so mirroring at the store retires the per-consumer cast (the hc
    // down plane's TGV arm cast a [n, 10240] plane every layer). Any path
    // below that does not mirror invalidates, since d_xn is one buffer.
    // d_h, d_mix, d_m/d_inj and d_xn are disjoint fields, so the borrows below
    // are all simultaneous without any shuffling.
    match (inj, next.norm) {
        (Inj::InM(off), Some(nw)) => {
            if let (Some((idx, true)), Some((w, _))) = (rn, next_rn) {
                let wi = w.inject.as_ref().expect("a folded inject has its weight");
                e.q4x_combine_norm_q8mmq_nsi(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    Some((&sc.d_m, off)),
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    &wi.buf,
                    &mut sc.d_injp,
                    &mut sc.d_inj,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if let Some((idx, _)) = rn {
                e.q4x_combine_norm_q8mmq_ns(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_m,
                    off,
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if preq {
                e.q4x_combine_norm_q8mmq(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_m,
                    off,
                    &nw.buf,
                    &mut sc.d_xn,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else {
                e.q4x_combine_norm(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_m,
                    off,
                    &nw.buf,
                    &mut sc.d_xn,
                    stage.narrow_state(n),
                    n,
                    hc,
                    hidden,
                    eps,
                )?;
            }
        }
        (Inj::Separate, Some(nw)) => {
            if left != Left::Ran {
                // the mix's
            } else if let (Some((idx, true)), Some((w, _))) = (rn, next_rn) {
                // this combine's logits are read from d_inj before the fold
                // writes the next mix's there (one buffer, stream order)
                let wi = w.inject.as_ref().expect("a folded inject has its weight");
                e.q4x_combine_norm_q8mmq_nsi(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    None,
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    &wi.buf,
                    &mut sc.d_injp,
                    &mut sc.d_inj,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if let Some((idx, _)) = rn {
                e.q4x_combine_norm_q8mmq_ns(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_inj,
                    0,
                    &nw.buf,
                    &mut sc.d_hcaux[idx],
                    hc * hidden,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else if preq {
                e.q4x_combine_norm_q8mmq(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_inj,
                    0,
                    &nw.buf,
                    &mut sc.d_xn,
                    &mut sc.d_hcq,
                    n,
                    hc,
                    hidden,
                    eps,
                    n.next_multiple_of(128),
                )?;
            } else {
                e.q4x_combine_norm(
                    hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                    &sc.d_mix,
                    &sc.d_inj,
                    0,
                    &nw.buf,
                    &mut sc.d_xn,
                    stage.narrow_state(n),
                    n,
                    hc,
                    hidden,
                    eps,
                )?;
            }
        }
        (Inj::InM(off), None) => {
            e.q4x_hc_combine_at(
                hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                &sc.d_mix,
                &sc.d_m,
                off,
                n,
                hc,
                hidden,
            )?;
        }
        (Inj::Separate, None) => {
            e.q4x_hc_combine(
                hs_mut(&mut sc.d_h, &mut sc.d_h16, sc.h16),
                &sc.d_mix,
                &sc.d_inj,
                n,
                hc,
                hidden,
            )?;
        }
    }
    Ok(leaves)
}

/// Triage dump of the inject logits, wherever the fold put them.
#[allow(clippy::too_many_arguments)]
pub(super) fn dump_inj(
    e: &GpuExecutor,
    dump: &Dump,
    li: usize,
    tag: &str,
    sc: &Scratch,
    inj: Inj,
    n: usize,
    hc: usize,
) -> Result<(), GpuModelError> {
    match inj {
        Inj::InM(off) => {
            let v = e.to_host_len(&sc.d_m, off + n * hc)?;
            dump.put_host(li, tag, &v[off..off + n * hc])
        }
        Inj::Separate => dump.put(e, li, tag, &sc.d_inj, n * hc),
    }
}

/// One hyper-connection mix: grouped (1+w) norm -> low-rank down -> scale+silu
/// -> up -> gated reduce, plus the raw inject logits. Leaves the block input as
/// the block behind it `reads` it and `d_inj` = inject logits.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_mix_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    // what the preceding combine left for this pass - consumed here, never
    // kept
    pre: Combined,
    reads: BiReads,
) -> Result<Inj, GpuModelError> {
    let (h, hc, lr) = (c.hidden, c.hc_count, c.hc_lowrank);
    let Combined {
        normed: pre_normed,
        preq,
        rn,
        left,
        ..
    } = pre;
    if left == Left::Tick || (!pre_normed && tick_chain_runs(w, sc, n, stage)) {
        // (the state a walk's first mix reads is complete, as behind a PLE)
        tick_chain(e, c, w, sc, stage, n, pre)?;
        pm_lap(e, "hc-tick");
        return Ok(Inj::Separate);
    }
    if left == Left::Walk || (!pre_normed && walk_chain_runs(w, sc, stage)) {
        // (likewise)
        walk_chain(e, c, w, sc, stage, n, pre, reads)?;
        pm_lap(e, "hc-walk");
        return Ok(Inj::Separate);
    }
    // `pre_normed`: the preceding combine already produced this mix's
    // normalized state as part of its own single pass (slot 517).
    if !pre_normed {
        // mirror at the store across the whole low-M band, not just n==1:
        // the HC island reads xn as bf16, and an UNMIRRORED write here
        // would leave mir_xn aimed at this same buffer with stale bytes.
        e.q4x_group_norm_1p_hc(
            hs(&sc.d_h, &sc.d_h16, sc.h16),
            &w.norm.buf,
            &mut sc.d_xn,
            stage.narrow_state(n),
            n,
            hc,
            h,
            c.eps,
        )?;
    }
    pm_lap(e, "hc-norm");
    let mut silu_done = false;
    // The NVFP4 class (`HcW::down4`): the decode band reads the low-rank
    // rows' image as it reads the class's wide planes (`DensePlane::matmul`)
    // - the tick, every row of a row-exact walk, the narrow walks beside
    // them, one kernel family - and the inject rows off the folded plane,
    // where they are the checkpoint's. The scale + silu follows on its own.
    let down4 = w
        .down4
        .as_deref()
        .filter(|_| rn.is_none() && stage.band_rows(n));
    let inj = if let Some(p4) = down4 {
        if n == 1 {
            e.nvf4_gemv_row_exact(p4, &sc.d_xn, &mut sc.d_m, None)?;
        } else {
            e.nvf4_gemv_batch(p4, &sc.d_xn, &mut sc.d_m, None, n)?;
        }
        w.down
            .matmul_rows(e, lr, hc, &sc.d_xn, &mut sc.d_inj, n, stage)?;
        pm_lap(e, "hc-down");
        Inj::Separate
    } else if w.inject_rows > 0 && n == 1 && !stage.inv && !stage.exact_band {
        // One launch for both projections: the inject logits come out as the
        // tail of the low-rank output and are read there, so folding the
        // launch does not cost a copy back. The scale+silu that follows is
        // folded into the same launch's epilogue over the low-rank rows -
        // the inject tail must pass through untouched, hence `lr`.
        silu_done = {
            let done =
                w.down
                    .matmul_silu(e, &sc.d_xn, &mut sc.d_m, None, 1, lr, 1.0 / hc as f32)?;
            // record only when the silu path actually wrote the mirror
            done
        };
        if !silu_done {
            w.down.matmul(e, &sc.d_xn, &mut sc.d_m, 1, stage)?;
        }
        pm_lap(e, "hc-down");
        Inj::InM(lr)
    } else if w.inject_rows > 0 {
        // One launch for both segments (the batch-1 arm above already fuses
        // them; above batch 1 the inject tail is not contiguous, so this uses
        // the segmented store instead of two row-range calls). Measured at
        // c32: 2.02 + 2.00 launches/layer and 0.944 + 0.801 ms/step went to
        // one launch - the hc chain was half our whole dense launch count.
        // An exact walk has one of its own, with the low-rank rows' scale +
        // silu in the epilogue: each row the two calls' and the silu's bits
        // (slot 1175).
        if stage.exact_rows(n) && super::super::hc_down_2seg_exact_on() {
            silu_done = w.down.matmul_rows_exact_2seg(
                e,
                lr,
                hc,
                &sc.d_xn,
                &mut sc.d_m,
                &mut sc.d_inj,
                n,
                Some(1.0 / hc as f32),
            )?;
        }
        // (a prompt walk's off the rows the norm narrowed, in its own class)
        let both = stage.state_gemm(e, &w.down, (lr, hc), &mut sc.d_m, Some(&mut sc.d_inj), n)?;
        if !silu_done
            && !both
            && (stage.exact_band
                || stage.inv
                || !w
                    .down
                    .matmul_2seg(e, lr, hc, &sc.d_xn, &mut sc.d_m, &mut sc.d_inj, n)?)
        {
            w.down
                .matmul_rows(e, 0, lr, &sc.d_xn, &mut sc.d_m, n, stage)?;
            w.down
                .matmul_rows(e, lr, hc, &sc.d_xn, &mut sc.d_inj, n, stage)?;
        }
        pm_lap(e, "hc-down");
        Inj::Separate
    } else {
        let taken = preq
            && w.down
                .matmul_preq_mmq(e, &sc.d_hcq, &mut sc.d_m, n, stage)?;
        debug_assert!(
            taken || !preq,
            "a combine emitted mmq rows the hc down did not take"
        );
        // the int8 decode class reads the inject rows in the down plane's
        // launch (slot 1081) - they share its input, and as an f32 matvec of
        // 4 rows they were a second ~10 us launch a mix
        let mut inj_done = false;
        if !taken {
            if rn.is_some() {
                return Err(GpuModelError::Unsupported(
                    "hc down declined the mmq rows of a combine that stored no normalized state"
                        .into(),
                ));
            }
            if let Some(wq) = w.inject_q8.as_ref() {
                inj_done = super::super::q8_int8_sk_pair(
                    e,
                    &w.down,
                    wq,
                    &sc.d_xn,
                    &mut sc.d_m,
                    &mut sc.d_inj,
                    n,
                    stage,
                )?;
            }
            if !inj_done {
                w.down.matmul(e, &sc.d_xn, &mut sc.d_m, n, stage)?;
            }
        }
        pm_lap(e, "hc-down");
        let wi = w.inject.as_ref().expect("unfolded block hc carries inject");
        match rn {
            _ if inj_done => {}
            Some((_, true)) => {} // the combine folded it (slot 609)
            Some((idx, false)) => e.q4x_hc_inject_rn(
                &wi.buf,
                hs(&sc.d_h, &sc.d_h16, sc.h16),
                &sc.d_hcaux[idx],
                &mut sc.d_inj,
                h,
                hc,
                hc,
                n,
            )?,
            None => e.matvec_f32_raw(&wi.buf, hc * h, hc, &sc.d_xn, &mut sc.d_inj, n)?,
        }
        pm_lap(e, "hc-inj");
        Inj::Separate
    };
    if !silu_done {
        e.q4x_scale_silu(&mut sc.d_m, n * lr, 1.0 / hc as f32)?;
    }
    // FUSED mix tail: the up GEMM emits the mixed output straight from its
    // epilogue, so the [rows][hc*hidden] gate plane is never materialised and
    // the separate q4x_hc_mix launch disappears. Bit-exact vs the two-launch
    // path (verified at batch 16/32/64); 1.03 -> 0.79 ms/step at c32 and -96
    // launches. The permute that makes it possible is done once at load.
    // DECODE-BAND only (n <= 32): the fused-epilogue kernel is bf16-only, and
    // at wave widths it was CAPTURING the up plane away from its tc5 twin --
    // 22 ms of the c8 prefill burst ran a 144 us bf16 tile where the f16 lane
    // does the same rows in ~20 us. Above the band the plain matmul below
    // takes the Dual election and the separate q4x_hc_mix launch is noise.
    // ...but not over a plane the band reads its NVFP4 image of
    // (`DensePlane::reads_image`): there the plain pair below runs
    let plain = rn.is_none() && w.up.reads_image(stage, n);
    let fused = !plain
        && rn.is_none()
        && !stage.inv
        && !stage.exact_band
        && match (
            &w.up_hcmix,
            (2..=super::super::DECODE_BAND_ROWS).contains(&n),
        ) {
            (Some(wp), true) => {
                e.bf16_hcmix_gemm(wp, &sc.d_m, &sc.d_xn, &mut sc.d_bi, lr, h, hc, n)?
            }
            _ => false,
        };
    if !fused {
        let upmix = !plain
            && n == 1
            && !stage.inv
            && !stage.exact_band
            && super::super::fuse_upmix_on()
            && match super::super::plane_bytes(&w.up) {
                Some(wp) => {
                    e.bf16_gemv_up_hcmix(wp, &sc.d_m, &sc.d_xn, &mut sc.d_bi, None, h, hc)?
                }
                None => false,
            };
        // prefill widths: the up GEMM with the gated mix in its epilogue (slot
        // 605) - the [rows][hc*hidden] gate plane never lands, byte-identical
        // to the two launches below (bench/hcup_mix_gb10_bench.cu, 1024 rows:
        // 613 -> 415 us a call)
        // only the launch below lands the block input's mmq rows
        stage.bi_q_ready = false;
        if let Some((idx, _)) = rn {
            // the rung the combine elected on (`hc_takes_rn`); declining now
            // would leave a state nobody stored
            // the block input's mmq rows land too, unless its quantize is off
            // (`PADDOCK_Q4X_NO_BI_Q_FUSE` keeps the separate pass, an A/B)
            // (nor where the rows here are not all the mixers' rows)
            let fuse = super::bi_q::bi_preq_enabled()
                && sc.rows.is_empty()
                && paddock_models::dev_var_os!("PADDOCK_Q4X_NO_BI_Q_FUSE").is_none();
            let bq = fuse.then_some(&mut sc.d_hcq);
            if !w.up.matmul_hcmix_rn(
                e,
                &sc.d_m,
                hs(&sc.d_h, &sc.d_h16, sc.h16),
                &sc.d_hcaux[idx],
                &mut sc.d_bi,
                bq,
                n,
                hc,
                h,
                stage,
            )? {
                return Err(GpuModelError::Unsupported(
                    "hc up + mix declined the rebuild rung its combine elected".into(),
                ));
            }
        } else if !upmix
            && (plain
                || stage.exact_band
                || !w
                    .up
                    .matmul_hcmix(e, &sc.d_m, &sc.d_xn, &mut sc.d_bi, n, hc, h, stage)?)
        {
            w.up.matmul(e, &sc.d_m, &mut sc.d_gate, n, stage)?;
            // every row's block input narrowed at the store too, unless the
            // rows are dealt out and the others' are still to come
            let bi16 = stage.narrow_input(n, sc.rows.is_empty());
            e.q4x_hc_mix(&sc.d_xn, &sc.d_gate, &mut sc.d_bi, bi16, n, hc, h)?;
        }
    }
    if let Some(h) = sc.halves.as_mut().filter(|_| reads.h16) {
        e.convert_f32_f16(&sc.d_bi, &mut h.bi, n * c.hidden)?;
        if let Some(codes) = h.codes.as_mut().filter(|_| reads.s8) {
            e.f16_to_s8_rows(&h.bi, &mut codes.bi, n, c.hidden, None)?;
        }
    }
    pm_lap(e, "hc-up");
    Ok(inj)
}

/// The final mixer over the walk's state, its output rows in `d_bi`: what
/// [`hc_mix_pass`] does for a block's mix, with no inject logits and on the
/// silu arms its own planes take.
pub(super) fn final_mix_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    pre: Combined,
) -> Result<(), GpuModelError> {
    let (h, hc, lr) = (c.hidden, c.hc_count, c.hc_lowrank);
    if pre.left == Left::Tick {
        return tick_chain(e, c, w, sc, stage, n, pre);
    }
    if !pre.normed {
        // mirror at the store across the whole low-M band, not just n==1:
        // the HC island reads xn as bf16, and an UNMIRRORED write here
        // would leave mir_xn aimed at this same buffer with stale bytes.
        e.q4x_group_norm_1p_hc(
            hs(&sc.d_h, &sc.d_h16, sc.h16),
            &w.norm.buf,
            &mut sc.d_xn,
            stage.narrow_state(n),
            n,
            hc,
            h,
            c.eps,
        )?;
    }
    // same scale+silu epilogue fold as hc_mix_pass; `lr` rows, no inject
    let fm_done = !stage.exact_band && !stage.inv && {
        let done = w
            .down
            .matmul_silu(e, &sc.d_xn, &mut sc.d_m, None, n, lr, 1.0 / hc as f32)?;
        // record only when the silu path actually wrote the mirror
        done
    };
    if !fm_done {
        if !stage.state_gemm(e, &w.down, (lr, 0), &mut sc.d_m, None, n)? {
            w.down.matmul(e, &sc.d_xn, &mut sc.d_m, n, stage)?;
        }
        e.q4x_scale_silu(&mut sc.d_m, n * lr, 1.0 / hc as f32)?;
    }
    let upmix = n == 1
        && !stage.inv
        && !stage.exact_band
        && super::super::fuse_upmix_on()
        // a plane the band reads its NVFP4 image of takes `matmul`
        && !w.up.reads_image(stage, n)
        && match super::super::plane_bytes(&w.up) {
            Some(wp) => {
                e.bf16_gemv_up_hcmix(wp, &sc.d_m, &sc.d_xn, &mut sc.d_bi, None, h, hc)?
            }
            None => false,
        };
    if !upmix {
        w.up.matmul(e, &sc.d_m, &mut sc.d_gate, n, stage)?;
        e.q4x_hc_mix(&sc.d_xn, &sc.d_gate, &mut sc.d_bi, None, n, hc, h)?;
    }
    Ok(())
}

/// [`final_mix_pass`] over the rows `at` of a prompt walk's state alone, row
/// `j` of `d_bi` that of `at[j]`. The state stays as the last combine left it,
/// for the drafter that reads it next.
///
/// Over all rows of a walk the mixer reads the whole state and writes it
/// normalized (134 MB in f32 at 4096 rows), for the one row the output head
/// reads.
pub(super) fn final_mix_rows(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    at: &[usize],
) -> Result<(), GpuModelError> {
    if at.is_empty() {
        return Ok(());
    }
    let (n, hw) = (at.len(), c.hc_width());
    for (j, &r) in at.iter().enumerate() {
        match sc.d_h16.as_ref().filter(|_| sc.h16) {
            Some(p) => e.q4x_hc_widen_h16(p, r * hw, &mut sc.d_gate, j * hw, hw)?,
            None => e.copy_region(&sc.d_h, r * hw, &mut sc.d_gate, j * hw, hw)?,
        }
    }
    e.q4x_group_norm_1p(
        &sc.d_gate,
        &w.norm.buf,
        &mut sc.d_xn,
        None,
        n,
        c.hc_count,
        c.hidden,
        c.eps,
    )?;
    let pre = Combined {
        normed: true,
        ..Combined::default()
    };
    final_mix_pass(e, c, w, sc, stage, n, pre)
}

/// Whether a walk of `n` rows runs the mix `w` in one launch ([`tick_chain`]):
/// the rows whose planes the decode band reads as NVFP4 images
/// ([`DensePlane::reads_image`]) - the tick, every row of a verify walk, a batch
/// and the narrow passes beside them. All of those, or a tick and a verify
/// row would part: the launch is a class of its own. `PADDOCK_NV4_HC_CHAIN=0`
/// is the pack's A/B arm.
pub(super) fn tick_chain_runs(w: &HcW, sc: &Scratch, n: usize, stage: &DenseStage) -> bool {
    w.chain4.is_some() && sc.hc_words.is_some() && !sc.h16 && stage.band_rows(n)
}

/// A decode walk's mix in one launch (slot 1214): the block's output into the
/// f32 state where the combine `pre` left that to it ([`Left::Tick`]), summed
/// on the way where it is still in parts, the grouped norm, the down with the
/// mix's inject logits, the silu, the up and the gated mix. The state, `d_inj`
/// and `d_bi` hold what the combine's and the mix's own passes leave there;
/// the planes between them (`d_xn`, `d_m`) are not written.
///
/// Those passes are launches of 35.0 us together at four rows on GB10 and 46.8
/// at eight, where the two 4-bit planes are 10 us of its memory: here a warp
/// of each block keeps their words coming from the launch's first instruction,
/// behind whatever launch still runs, and the products are the tensor cores',
/// eight rows for the time of one (12.3 us).
pub(super) fn tick_chain(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    pre: Combined,
) -> Result<(), GpuModelError> {
    let (Some(mix), Some(words)) = (w.chain4.as_ref(), sc.hc_words.as_mut()) else {
        return Err(GpuModelError::Unsupported(
            "a combine left its launch to a mix without the planes for it".into(),
        ));
    };
    let block = match pre.parts {
        Some(at) => HcBlock::Experts {
            picks: &sc.d_moe_part,
            shared: &sc.d_shd,
            gate: match at {
                GateAt::Own => (&sc.d_shgate, 0, 1),
                GateAt::Router { first, stride } => (&sc.d_logits, first, stride),
            },
        },
        None => HcBlock::Rows(&sc.d_mix),
    };
    e.nvf4_hc_chain(
        Nvf4HcChain {
            mix,
            words,
            state: &mut sc.d_h,
            block: (pre.left == Left::Tick).then_some(block),
            inject: &mut sc.d_inj,
            out: &mut sc.d_bi,
        },
        n,
        super::super::hc_shape(c),
        c.eps,
    )?;
    stage.bi_q_ready = false;
    Ok(())
}

/// Whether a prompt walk runs the mix `w` in one launch ([`walk_chain`]): over
/// the f16 state, at every row count (inv.rs), where the mix has its planes.
/// `PADDOCK_HC_CHAIN=0` is the pack's A/B arm.
fn walk_chain_runs(w: &HcW, sc: &Scratch, stage: &DenseStage) -> bool {
    w.chain16.is_some() && sc.hc_room.is_some() && sc.h16 && stage.inv
}

/// A prompt walk's mix in one launch over its f16 state (slot 1230): the
/// block's output where the combine left that to it, the grouped norm, the down
/// with the mix's inject logits, the silu, the up and the gated mix, each group
/// of rows through all of them while its state is in the L2. The state and
/// `d_inj` hold what the passes leave there, and the mixed rows land as the
/// block behind `reads` them.
///
/// The passes go over the state or a normalized f32 copy of it at the memory's
/// rate: the combine and the norm, the two projections' rows, the mix.
#[allow(clippy::too_many_arguments)]
fn walk_chain(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    pre: Combined,
    reads: BiReads,
) -> Result<(), GpuModelError> {
    let (Some(mix), Some(room), Some(state), Some(Halves { bi, out, codes, .. })) = (
        w.chain16.as_ref(),
        sc.hc_room.as_mut(),
        sc.d_h16.as_mut(),
        sc.halves.as_mut(),
    ) else {
        return Err(GpuModelError::Unsupported(
            "a combine left its launch to a mix without the planes for it".into(),
        ));
    };
    e.f16_hc_chain(
        HcChain {
            mix,
            room,
            state,
            block: (pre.left == Left::Walk).then_some(if pre.h16 {
                HcPlane::F16(out)
            } else {
                HcPlane::F32(&sc.d_mix)
            }),
            inject: &mut sc.d_inj,
            low: &mut stage.x16,
            out: MixedRows {
                f32: reads.wide.then_some(&mut sc.d_bi),
                f16: reads.h16.then_some(bi),
                s8: codes.as_mut().filter(|_| reads.s8).map(|c| &mut c.bi),
                nvf4: reads.nvf4.map(|gs| (&mut sc.d_xq4, &mut sc.d_xs4, gs)),
            },
        },
        n,
        super::super::hc_shape(c),
        c.eps,
    )?;
    sc.xq4_ready = reads.nvf4.is_some();
    stage.bi_q_ready = false;
    Ok(())
}

/// Where a mix pass left its inject logits: folded into the tail of the
/// low-rank output at an element offset, or in its own plane.
#[derive(Clone, Copy)]
pub(super) enum Inj {
    InM(usize),
    Separate,
}
