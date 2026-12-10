//! The QSA walk of an attention layer (the Flash-Next QSA design note,
//! attn/qsa.cuh): the indexer's per-walk work, the selection and the sparse
//! attention over it - and the K / V append, whose class (NVFP4 head rows or
//! `KV()` elements) the attention must match.

use super::*;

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
    // a row-exact walk (the speculative verify): every row at the split count
    // a one-row decode tick takes
    row_exact: bool,
) -> Result<(), GpuModelError> {
    let (ih, ihd) = (c.idx_heads, c.idx_head_dim);
    let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
    let cap = max_ctx.div_ceil(QSA_BLOCK);
    let k = c.idx_budget / c.idx_compress;
    let (score_route, attn_route) = qsa_routes(e, c);
    let mut row0 = 0;
    while row0 < n {
        let rows = sc.qsa_rb.min(n - row0);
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
    // enough CTAs to fill the die at decode width; one split once the rows
    // themselves do (the partials plane holds rows x splits <= its rows).
    // A row's split count regroups its partials' merge - the bits move - so a
    // row-exact walk gives every row the count a one-row tick takes: at 4
    // rows (12 splits against 16) the first layer's output moved in the 7th
    // digit and a later near-tie turned it into a 2.9 logit gap.
    let ctas = if row_exact { nkv } else { n * nkv };
    let fill = 2 * e.sm_count().max(1);
    // prefill widths: row pairs over the union of their selections, the
    // output normalized in place (slot 1055) - a verify keeps the decode
    // tick's kernel and split count, and narrow walks keep the splits that
    // fill the die
    if !row_exact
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
    let splits = if ctas >= fill {
        1
    } else {
        fill.div_ceil(ctas)
            .clamp(1, 16)
            .min(sc.d_qsa_cnt.len() / n.max(1))
    };
    if kv4 {
        e.q4x_qsa_attn_nvf4_paged(
            attn_route,
            &sc.d_qn,
            kc,
            vc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            &sc.d_qsa_sel,
            &sc.d_qsa_cnt,
            &mut sc.d_qsa_po,
            &mut sc.d_qsa_pml,
            n,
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
            &sc.d_qn,
            kc,
            vc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            &sc.d_qsa_sel,
            &sc.d_qsa_cnt,
            &mut sc.d_qsa_po,
            &mut sc.d_qsa_pml,
            n,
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
        &mut sc.d_attn,
        n,
        nh,
        nkv,
        hd,
        splits,
    )?;
    Ok(())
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
) -> Result<(), GpuModelError> {
    let (ih, ihd) = (c.idx_heads, c.idx_head_dim);
    let ld = (ih + c.idx_kv_heads) * ihd;
    let koff = ih * ihd;
    let yarn = yarn_params(c);
    w.idx_qk.matmul(e, &sc.d_bi, &mut sc.d_idx_qk, n, stage)?;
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
        self.qsa_ready
            && match self.qsa_mode {
                QsaMode::Auto => max_pos + 1 > QSA_DENSE_EXACT,
                QsaMode::Sparse => true,
                QsaMode::Dense => false,
            }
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
