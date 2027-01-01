//! The QSA walk of an attention layer (the Flash-Next QSA design note,
//! attn/qsa.cuh): the indexer's per-walk work, the selection and the sparse
//! attention over it - and the K / V append, whose class (NVFP4 head rows or
//! `KV()` elements) the attention must match.

use super::*;

/// Which attention a walk takes. `Auto` is the serving rule: QSA sparse
/// attention once any row of the walk sees more than `QSA_DENSE_EXACT` tokens.
/// Below that the selection is every block, dense is the same answer, and the
/// dense kernels are the faster way to it (DeepSeek's production rule for its
/// own indexer). `Dense` and `Sparse` pin one path: gate instruments (the
/// sparse path against the dense one where both must agree) and the A/B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaMode {
    Auto,
    Dense,
    Sparse,
}

/// The serving mode, or a pinned one for A/B legs: `PADDOCK_Q38FN_QSA=dense`
/// or `=sparse` (a development switch; `QsaMode::Auto` otherwise).
pub(super) fn qsa_mode_env() -> QsaMode {
    match paddock_models::dev_var!("PADDOCK_Q38FN_QSA")
        .ok()
        .as_deref()
    {
        Some("dense") => QsaMode::Dense,
        Some("sparse") => QsaMode::Sparse,
        _ => QsaMode::Auto,
    }
}

/// Bytes of the per-walk QSA score scratch: rows are scored and selected in
/// batches of as many as fit, so the plane stays this size at any context
/// (65536 blocks x 256 rows at 262K) - but never fewer than
/// `QSA_SCORE_MIN_ROWS` rows.
pub(super) const QSA_SCORE_BYTES: usize = 64 << 20;

/// Rows a QSA score batch holds at least. Every batch re-reads the slot's
/// whole compressed key cache, so at a 1M context's 64-row batches a deep
/// walk's scores were bound on that DRAM stream: 736K deep, 4096 rows, a
/// layer's scores + select 61.1 ms at 64-row batches against 50.2 at 256
/// (GB10, 2026-12-11; 512K 38.0 / 35.2, 128K the same). The plane grows only
/// where 64 MB holds fewer: 256 MB at 1M, unchanged at 262K and below.
pub(super) const QSA_SCORE_MIN_ROWS: usize = 256;

/// QSA attention for this walk's `n` rows, into `d_attn` (where the dense
/// kernels write): every row's blocks scored against the layer's compressed
/// keys and the top k selected, in batches of `qsa_rb` rows (the score plane
/// stays bounded at any context), then each row attends to its selected
/// blocks' tokens plus its tail. Rows that see no more than the window select
/// every block, so a walk mixing short and long rows is exact for both.
/// Decode-width walks split each row's tokens across CTAs to fill the die;
/// a partial's merge is the combine, which for one split just normalizes.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_attend(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    cache: &CudaSlice<half::bf16>,
    kc: &CudaSlice<u8>,
    vc: &CudaSlice<u8>,
    max_ctx: usize,
    tab: &CudaSlice<u32>,
    bps: usize,
    n: usize,
    scale: f32,
    // the pools hold NVFP4 head rows (see `KV4`)
    kv4: bool,
    // a verify walk: the rows of the tick beside it (`DenseStage::tick_rows`)
    tick: usize,
    // a batch-invariant prompt walk (`DenseStage::inv`): the rows from
    // `first` on attend here (the ones before it see too few tokens for QSA
    // and take the dense kernel), on the pair kernel or, over a pool that one
    // does not read (f16, NVFP4), on one split - either way a row's CTAs do
    // not know how wide the walk is
    inv: Option<usize>,
) -> Result<(), GpuModelError> {
    let inv = inv.map(|first| first.min(n));
    let rows = inv.unwrap_or(0)..n;
    qsa_select(e, c, sc, cache, max_ctx, tab, bps, rows, tick)?;
    qsa_attend_selected(e, c, sc, kc, vc, tab, bps, n, scale, kv4, tick, inv)
}

/// The selection half of [`qsa_attend`]: the top k blocks and the count of
/// every row of `rows` into `d_qsa_sel` / `d_qsa_cnt`, scored in batches of
/// `qsa_rb` rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_select(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    cache: &CudaSlice<half::bf16>,
    max_ctx: usize,
    tab: &CudaSlice<u32>,
    bps: usize,
    rows: std::ops::Range<usize>,
    tick: usize,
) -> Result<(), GpuModelError> {
    let (ih, ihd) = (c.idx_heads, c.idx_head_dim);
    let cap = max_ctx.div_ceil(QSA_BLOCK);
    let k = c.idx_budget / c.idx_compress;
    let (score_route, _) = qsa_routes(e, c);
    // the one-read selection: the scorer writes each row's group maxima and
    // the select reads the scores once (slots 1088-1089) - prefill batches
    // on tensor cores; the same blocks as the pair below. It streams a
    // sequence's keys once for the rows of a run, and a verify walk's runs are
    // 2 to 4 rows: 128 rows of 32 slots 424 us a layer against 4 x 50 on the
    // tick's scorer (RTX PRO 6000).
    let gmax =
        tick == 0 && gmax_on(e) && matches!(score_route, QsaRoute::Mma) && cap.is_multiple_of(4);
    let (mut row0, end) = (rows.start, rows.end);
    while row0 < end {
        let rows = sc.qsa_rb.min(end - row0);
        if gmax && rows >= QSA_GMAX_MIN_ROWS {
            e.q4x_qsa_logits_gmax_paged(
                &sc.d_idx_q,
                cache,
                &sc.d_pos,
                &sc.d_slots,
                tab,
                bps,
                &mut sc.d_qsa_scores,
                &mut sc.d_qsa_gmax,
                row0,
                rows,
                ih,
                ihd,
                cap,
                QSA_BLOCK,
                k,
            )?;
            e.q4x_qsa_topk_gmax(
                &sc.d_qsa_scores,
                &sc.d_qsa_gmax,
                &sc.d_pos,
                &mut sc.d_qsa_sel,
                &mut sc.d_qsa_cnt,
                row0,
                rows,
                cap,
                QSA_BLOCK,
                k,
            )?;
            row0 += rows;
            continue;
        }
        e.q4x_qsa_logits_paged(
            score_route,
            &sc.d_idx_q,
            cache,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            &mut sc.d_qsa_scores,
            row0,
            rows,
            ih,
            ihd,
            cap,
            QSA_BLOCK,
            k,
        )?;
        e.q4x_qsa_topk(
            &sc.d_qsa_scores,
            &sc.d_pos,
            &mut sc.d_qsa_sel,
            &mut sc.d_qsa_cnt,
            row0,
            rows,
            cap,
            QSA_BLOCK,
            k,
        )?;
        row0 += rows;
    }
    Ok(())
}

/// The attention half of [`qsa_attend`]: each row over the selection in
/// `d_qsa_sel` / `d_qsa_cnt` plus its tail up to its `d_pos` position, into
/// `d_attn`. An MTP chain step under index sharing comes here with step 0's
/// selection and position staged in its rows' place (`ChainSee`).
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_attend_selected(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    kc: &CudaSlice<u8>,
    vc: &CudaSlice<u8>,
    tab: &CudaSlice<u32>,
    bps: usize,
    n: usize,
    scale: f32,
    kv4: bool,
    tick: usize,
    // `qsa_attend`'s: the first row of a batch-invariant prompt walk that
    // attends here
    inv: Option<usize>,
) -> Result<(), GpuModelError> {
    let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
    let k = c.idx_budget / c.idx_compress;
    let (_, attn_route) = qsa_routes(e, c);
    // enough CTAs to fill the die at decode width; one split once the rows
    // themselves do (the partials plane holds rows x splits <= its rows).
    // A row's split count regroups its partials' merge - the bits move - so a
    // verify walk gives every row the count the tick beside it takes: at 4
    // rows (12 splits against 16) the first layer's output moved in the 7th
    // digit and a later near-tie turned it into a 2.9 logit gap.
    let first = inv.unwrap_or(0);
    if first == n {
        return Ok(());
    }
    if inv.is_some()
        && !kv4
        && !pair_pinned_off()
        && e.q4x_qsa_attn_pair_paged_at(
            &sc.d_qn,
            kc,
            vc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            &sc.d_qsa_sel,
            &sc.d_qsa_cnt,
            &mut sc.d_attn,
            (first, n - first),
            nh,
            nkv,
            hd,
            k,
            QSA_BLOCK,
            scale,
            KV(),
        )?
    {
        return Ok(());
    }
    let ctas = if tick > 0 { tick } else { n } * nkv;
    let fill = 2 * e.sm_count().max(1);
    // prefill widths: row pairs over the union of their selections, the
    // output normalized in place (slot 1055) - a verify keeps the decode
    // tick's kernel and split count, and narrow walks keep the splits that
    // fill the die
    if tick == 0
        && inv.is_none()
        && !kv4
        && n * nkv >= 2 * fill
        && !pair_pinned_off()
        && e.q4x_qsa_attn_pair_paged(
            &sc.d_qn,
            kc,
            vc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            &sc.d_qsa_sel,
            &sc.d_qsa_cnt,
            &mut sc.d_attn,
            n,
            nh,
            nkv,
            hd,
            k,
            QSA_BLOCK,
            scale,
            KV(),
        )?
    {
        return Ok(());
    }
    // a prompt walk always takes one: the count that fills the die is a count
    // of the walk's rows, and on 188 SMs a prompt read in pieces of under 188
    // rows did not land on its own cold walk's bits (20 SMs hid it: there it
    // takes fewer than 20 rows)
    let splits = if inv.is_some() || ctas >= fill {
        1
    } else {
        fill.div_ceil(ctas)
            .clamp(1, 16)
            .min(sc.d_qsa_cnt.len() / n.max(1))
    };
    // the rows that attend here, and only those: `qsa_select` chose no blocks
    // for the ones before them
    let (rows, qw) = (n - first, nh * hd);
    let qn = e.plane_part(&mut sc.d_qn, first * qw);
    let pos = e.plane_part(&mut sc.d_pos, first);
    let slots = e.plane_part(&mut sc.d_slots, first);
    let sel = e.plane_part(&mut sc.d_qsa_sel, first * k);
    let cnt = e.plane_part(&mut sc.d_qsa_cnt, first);
    let mut out = e.plane_part(&mut sc.d_attn, first * qw);
    if kv4 {
        e.q4x_qsa_attn_nvf4_paged(
            attn_route,
            &qn,
            kc,
            vc,
            &pos,
            &slots,
            tab,
            bps,
            &sel,
            &cnt,
            &mut sc.d_qsa_po,
            &mut sc.d_qsa_pml,
            rows,
            nh,
            nkv,
            hd,
            k,
            QSA_BLOCK,
            splits,
            scale,
        )?;
    } else {
        e.q4x_qsa_attn_paged(
            attn_route,
            &qn,
            kc,
            vc,
            &pos,
            &slots,
            tab,
            bps,
            &sel,
            &cnt,
            &mut sc.d_qsa_po,
            &mut sc.d_qsa_pml,
            rows,
            nh,
            nkv,
            hd,
            k,
            QSA_BLOCK,
            splits,
            scale,
            KV(),
        )?;
    }
    e.q4x_qsa_combine(
        &sc.d_qsa_po,
        &sc.d_qsa_pml,
        &mut out,
        rows,
        nh,
        nkv,
        hd,
        splits,
    )?;
    Ok(())
}

/// Rows from which a score batch takes the one-read selection: the
/// streaming scorer's own floor (narrower batches - decode ticks, verify
/// rounds - keep the one-tile scorer and its select).
const QSA_GMAX_MIN_ROWS: usize = 64;

/// The one-read selection is in the pack and not pinned off: dev switch
/// `PADDOCK_Q4X_QSA_NO_GMAX=1` takes the scorer + two-read select pair (A/B;
/// the same blocks either way).
fn gmax_on(e: &GpuExecutor) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    e.has_qsa_gmax()
        && !*OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_QSA_NO_GMAX").is_some())
}

/// The sparse path's kernels: tensor cores wherever the pack has them and
/// the shape fits, the f32 SIMT kernels otherwise - (scores, attention).
/// Dev switch `PADDOCK_Q38FN_QSA_SIMT=1` pins both to SIMT (the parity
/// anchors) for A/B legs.
fn qsa_routes(e: &GpuExecutor, c: &Qwen4ExpConfig) -> (QsaRoute, QsaRoute) {
    static SIMT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let pinned = *SIMT.get_or_init(|| paddock_models::dev_var!("PADDOCK_Q38FN_QSA_SIMT").is_ok());
    let pick = |ok: bool| {
        if ok && !pinned {
            QsaRoute::Mma
        } else {
            QsaRoute::Simt
        }
    };
    (
        pick(
            e.has_qsa_logits_mma() && QsaRoute::logits_fits(c.idx_heads, c.idx_head_dim, QSA_BLOCK),
        ),
        pick(
            e.has_qsa_attn_mma()
                && QsaRoute::attn_fits(c.n_heads, c.n_kv_heads, c.head_dim, QSA_BLOCK),
        ),
    )
}

/// Dev switch `PADDOCK_Q4X_NO_QSA_PAIR=1`: pin prefill walks to the
/// per-row tensor-core kernel + combine (A/B).
fn pair_pinned_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_NO_QSA_PAIR").is_some())
}

/// The QSA indexer for this walk's `n` rows (the Flash-Next QSA design
/// note, attn/qsa.cuh): project q|k off the layer input the main
/// projections read, normalize and rotate the 4 query heads (the scores'
/// left side - rung R2 reads `d_idx_q`), and pool every block a row closes
/// into the compressed cache, the raw keys filed in the slot's ring for the
/// blocks later walks close.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_index(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::AttnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    cache: &mut CudaSlice<half::bf16>,
    ring: &mut CudaSlice<f32>,
    tab: &CudaSlice<u32>,
    bps: usize,
    n: usize,
    // the projection is there
    indexed: bool,
) -> Result<(), GpuModelError> {
    let (ih, ihd) = (c.idx_heads, c.idx_head_dim);
    let ld = (ih + c.idx_kv_heads) * ihd;
    let koff = ih * ihd;
    let yarn = yarn_params(c);
    if !indexed {
        bi_q::bi_matmul(e, &w.idx_qk, &sc.d_bi, None, &mut sc.d_idx_qk, n, stage)?;
    }
    e.q4x_idx_q(
        &sc.d_idx_qk,
        &w.idx_q_norm.buf,
        &mut sc.d_idx_q,
        n,
        ih,
        ihd,
        ld,
        c.eps,
    )?;
    e.imrope(
        &mut sc.d_idx_q,
        &sc.d_mrope,
        n,
        ih,
        ihd,
        c.rotary_dim,
        yarn,
        MROPE_SECTIONS,
    )?;
    e.q4x_idx_pool(
        &sc.d_idx_qk,
        ring,
        &sc.d_pos,
        &sc.d_slots,
        &w.idx_k_norm.buf,
        &mut sc.d_idx_stage,
        &mut sc.d_idx_spos,
        n,
        ihd,
        ld,
        koff,
        QSA_RING,
        QSA_BLOCK,
        c.eps,
    )?;
    e.imrope(
        &mut sc.d_idx_stage,
        &sc.d_idx_bpos,
        n,
        1,
        ihd,
        c.rotary_dim,
        yarn,
        MROPE_SECTIONS,
    )?;
    e.q4x_idx_store_paged(
        &sc.d_idx_qk,
        &sc.d_idx_stage,
        &sc.d_pos,
        &sc.d_slots,
        cache,
        ring,
        tab,
        bps,
        n,
        ihd,
        ld,
        koff,
        QSA_RING,
        QSA_BLOCK,
    )?;
    Ok(())
}

/// Append this walk's K or V rows to a pool: NVFP4 head rows (slot 1048)
/// or the `KV()` element class.
#[allow(clippy::too_many_arguments)]
pub(super) fn kv_append(
    e: &GpuExecutor,
    rows: &CudaSlice<f32>,
    pool: &mut CudaSlice<u8>,
    pos: &CudaSlice<u32>,
    slots: &CudaSlice<u32>,
    tab: &CudaSlice<u32>,
    bps: usize,
    nkv: usize,
    hd: usize,
    n: usize,
    kv4: bool,
) -> Result<(), GpuModelError> {
    if kv4 {
        e.kv_append_nvf4_paged(rows, pool, pos, Some(slots), tab, bps, nkv, hd, n)?;
    } else {
        e.kv_append_batch_paged(rows, pool, pos, Some(slots), tab, bps, nkv * hd, n, KV())?;
    }
    Ok(())
}

/// `Qwen4ExpGpu::qsa_for`'s rule over its parts, for the MTP head's passes,
/// which run with the model borrowed apart: `ready` is whether the walk has
/// index state to attend through at all.
pub(super) fn qsa_takes(ready: bool, mode: QsaMode, max_pos: usize) -> bool {
    ready
        && match mode {
            QsaMode::Auto => max_pos + 1 > QSA_DENSE_EXACT,
            QsaMode::Sparse => true,
            QsaMode::Dense => false,
        }
}

/// The walk's attention-mode election and its guard.
impl Qwen4ExpGpu {
    /// The dense attention walk is the model only while a row sees at most
    /// `QSA_DENSE_EXACT` tokens: past that, QSA attends to its indexer's 512
    /// selected blocks of 4 plus the tail, and dense attends to everything - a
    /// different model (the Flash-Next QSA design note). When dense serves
    /// past it anyway - a pack without the QSA kernels, or `QsaMode::Dense`
    /// pinned - say so the first time a sequence crosses it, rather than
    /// serve the difference silently. Once per process: the condition is the
    /// lane's, not the request's.
    pub(super) fn qsa_dense_guard(&self, slot: usize) {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let dense = !self.qsa_ready || self.qsa_mode == QsaMode::Dense;
        if dense
            && self.pos[slot] > QSA_DENSE_EXACT
            && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            tracing::warn!(
                slot,
                visible = self.pos[slot],
                "qwen4exp: a sequence passed {QSA_DENSE_EXACT} visible tokens on the DENSE attention \
                 path - the model attends through QSA (512 selected blocks of 4) there, which this \
                 lane does not implement yet, so outputs past this point are not the reference \
                 model's"
            );
        }
    }

    /// Whether a walk whose deepest row sits at position `max_pos` takes QSA
    /// (see `QsaMode`): a row there sees `max_pos + 1` tokens.
    pub(super) fn qsa_for(&self, max_pos: usize) -> bool {
        qsa_takes(self.qsa_ready, self.qsa_mode, max_pos)
    }

    /// `qsa_for` over a runs walk: its deepest row ends one of the runs.
    pub(super) fn qsa_for_runs(&self, runs: &[Run]) -> bool {
        let deepest = runs.iter().map(|r| r.row0 + r.len.max(1) - 1).max();
        deepest.is_some_and(|p| self.qsa_for(p))
    }

    /// Pin the attention mode (a gate instrument; `QsaMode::Auto` serves).
    /// Returns false when the lane cannot run QSA at all (an older pack).
    pub fn set_qsa_mode(&mut self, mode: QsaMode) -> bool {
        if KV4() && mode != QsaMode::Sparse {
            // the dense kernels cannot read an NVFP4 pool
            return false;
        }
        self.qsa_mode = mode;
        self.qsa_ready
    }
}
