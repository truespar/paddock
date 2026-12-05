//! Kolibri 1.1's sparse attention on the batched lane (pack slots 1016-1020;
//! the math is [`Sparse`]'s). One sparse layer of a pass, every row the same
//! way - a decode band, prompt rows and decode ticks alike - with nothing
//! decided on the host from the rows' positions, so the captured decode
//! graphs stay valid as a context grows:
//!
//! 1. an owner stores its K / V (NVFP4-rounded by the walk) and, where an
//!    indexer reads it, the summaries of the blocks this pass completes;
//! 2. an indexer scores each row's complete blocks by their summaries and
//!    keeps the best `blocks` as the row's pool - every block, while a row
//!    has no more than that, which is the plain candidate range;
//! 3. the row's pool keys are scored and the best `top_k` picked;
//! 4. the gather attention over the sinks, the last 128 keys and the picks.
//!
//! The pool plane persists across the pass's layers: the sparse layers
//! after an indexer read its pool until the next indexer rewrites it. A pool
//! block of the cache is exactly an indexer block (16 positions), so a
//! summary sits beside its block (`summ[layer][pool block]`) and lives as
//! long as the block does - a prefix the radix shares keeps its summaries.

use cudarc::driver::CudaSlice;
use half::f16;

use crate::gpu::{GpuError, GpuExecutor, KvDtype};

use super::batch::{BatchScratch, LayerKv};
use super::{Hparams, LagunaLayer, Sparse};

/// The routing heads (the query heads of KV head 0) and their head size.
const ROUTE: usize = 12;
const HD: usize = 128;

/// The selection's planes for one batched lane.
pub(crate) struct SparseState {
    /// routing queries [cap][12][128]
    qr: CudaSlice<f16>,
    /// the token candidates' scores [cap][blocks * 16]
    scores: CudaSlice<f32>,
    /// the complete blocks' scores [cap][bps]
    bscores: CudaSlice<f32>,
    /// the picks [cap][top_k + 1]: the count, then ascending positions
    sel: CudaSlice<u32>,
    /// the last indexer's pool [cap][blocks + 1]: the count, then ascending
    /// logical blocks
    pool: CudaSlice<u32>,
    /// the block summaries of each KV source an indexer reads, per layer
    /// ([pool blocks][128])
    summ: Vec<Option<CudaSlice<f16>>>,
    /// a prompt pass's 4-row key unions (slot 1022): cache rows, row masks,
    /// counts; None on a pack without slots 1021-1023
    union: Option<(CudaSlice<u32>, CudaSlice<u8>, CudaSlice<u32>)>,
    bps: usize,
}

/// What a pass is, for the arm it takes: a decode tick (graph-captured, its
/// few rows split their keys), a prompt pass inside the dense span, and of a
/// prompt pass whether one sequence fills it (its rows then share keys) and
/// its highest position.
#[derive(Clone, Copy)]
pub(super) struct Pass {
    pub decode: bool,
    pub dense: bool,
    pub one_slot: bool,
    pub max_pos: usize,
}

/// The layers whose block summaries an indexer reads (their KV sources).
pub(crate) fn summary_layers(sp: &Sparse, layers: &[LagunaLayer]) -> Vec<bool> {
    let mut need = vec![false; layers.len()];
    for (i, l) in layers.iter().enumerate() {
        if !l.is_swa && sp.indexer[i] {
            need[l.kv_src] = true;
        }
    }
    need
}

/// Summary bytes per pool block (the KV planner prices them with the block).
pub(crate) fn summary_block_bytes(sp: &Sparse, layers: &[LagunaLayer]) -> usize {
    summary_layers(sp, layers).iter().filter(|&&b| b).count() * HD * 2
}

impl SparseState {
    /// The per-pass planes, sized for `cap` rows of slots up to `bps`
    /// blocks (before the KV plan: the grant then sees them).
    pub(crate) fn scratch(
        exec: &GpuExecutor,
        sp: &Sparse,
        cap: usize,
        bps: usize,
    ) -> Result<Self, GpuError> {
        Ok(Self {
            qr: exec.alloc_f16(cap * ROUTE * HD)?,
            scores: exec.alloc(cap * sp.blocks * 16)?,
            bscores: exec.alloc(cap * bps)?,
            sel: exec.alloc_u32(cap * (sp.top_k + 1))?,
            pool: exec.alloc_u32(cap * (sp.blocks + 1))?,
            summ: Vec::new(),
            union: if exec.has_kolibri11_union() {
                let groups = cap.div_ceil(crate::gpu::UNION_ROWS);
                Some((
                    exec.alloc_u32(groups * crate::gpu::UNION_CAP)?,
                    exec.alloc_u8(groups * crate::gpu::UNION_CAP)?,
                    exec.alloc_u32(groups)?,
                ))
            } else {
                None
            },
            bps,
        })
    }

    /// The summary planes, once the pool's size is known.
    pub(crate) fn summaries(
        &mut self,
        exec: &GpuExecutor,
        sp: &Sparse,
        layers: &[LagunaLayer],
        pool_blocks: usize,
    ) -> Result<(), GpuError> {
        self.summ = summary_layers(sp, layers)
            .into_iter()
            .map(|need| need.then(|| exec.alloc_f16(pool_blocks * HD)).transpose())
            .collect::<Result<_, _>>()?;
        Ok(())
    }
}

/// One sparse layer of a pass over `r` rows (the walk's normed q in
/// `sc.qn`, the layer's rounded K / V in `sc.kn` / `sc.v`): its store, the
/// selection and the attention into `sc.attn`. `kvs` is the layer's own
/// planes (an owner) or its source's; `decode` = a decode tick (its few
/// rows split their keys across CTAs and fold through the combine).
/// `pass.dense` = a prompt pass whose rows all sit inside the dense span: the
/// store and the summaries only, and false back - the walk's dense lanes
/// attend (exactly the selection's attention there, at their speed). A
/// prompt pass of one sequence takes the fast arms where the pack has them:
/// under the pool size every row's candidates are the same keys up to its own
/// bound (no block scoring - the pool would be every block - and the
/// row-tiled scorer), and either way the 4-row key unions attend.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend(
    exec: &GpuExecutor,
    sc: &mut BatchScratch,
    st: &mut SparseState,
    kvs: &mut LayerKv,
    (bt, bps): (&CudaSlice<u32>, usize),
    hp: &Hparams,
    (li, layer): (usize, &LagunaLayer),
    r: usize,
    pass: Pass,
) -> Result<bool, GpuError> {
    let sp = hp.sparse.as_ref().expect("a sparse layer");
    let (nh, n_kv, hd) = (layer.n_heads, hp.n_kv_heads, hp.head_dim);
    let kv_dim = n_kv * hd;
    let dt = KvDtype::Fp16;
    if layer.kv_src == li {
        exec.kv_append_batch_paged(
            &sc.kn,
            &mut kvs.k,
            &sc.d_pos,
            Some(&sc.d_slots),
            bt,
            bps,
            kv_dim,
            r,
            dt,
        )?;
        exec.kv_append_batch_paged(
            &sc.v,
            &mut kvs.v,
            &sc.d_pos,
            Some(&sc.d_slots),
            bt,
            bps,
            kv_dim,
            r,
            dt,
        )?;
        if let Some(Some(summ)) = st.summ.get_mut(li) {
            exec.kolibri11_block_summary(
                &kvs.k,
                summ,
                (&sc.d_pos, &sc.d_slots),
                (bt, bps),
                kv_dim,
                r,
            )?;
        }
    }
    if pass.dense {
        return Ok(false);
    }
    // one sequence's prompt rows: the union arms; under the pool size also
    // the shared-candidate scorer (every row's pool is all its blocks)
    let fast = !pass.decode && pass.one_slot && st.union.is_some();
    let under_pool = fast && (pass.max_pos + 1) / 16 <= sp.blocks;
    let rows = (&sc.d_pos, &sc.d_slots);
    let w = 1.0 / (ROUTE as f32 * (HD as f32).sqrt());
    exec.kolibri11_q_route(&sc.qn, &mut st.qr, nh * hd, r)?;
    let pool_stride = sp.blocks + 1;
    if sp.indexer[li] && !under_pool {
        let summ = st
            .summ
            .get(layer.kv_src)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                GpuError::Unsupported("kolibri11: an indexer without summaries".into())
            })?;
        exec.kolibri11_index_scores(
            &st.qr,
            (summ, 2),
            rows,
            (bt, bps, kv_dim),
            None,
            w,
            (&mut st.bscores, st.bps),
            r,
            st.bps,
        )?;
        exec.kolibri11_topk(
            (&st.bscores, st.bps),
            2,
            &sc.d_pos,
            None,
            sp.blocks,
            (&mut st.pool, pool_stride),
            r,
        )?;
    }
    let stride = sp.blocks * 16;
    if under_pool {
        // the candidates [8, p - 128]: at most the pool's keys
        let max_c = (pass.max_pos + 1).saturating_sub(136).clamp(1, stride);
        exec.kolibri11_index_scores_rows(
            &st.qr,
            &kvs.k,
            rows,
            (bt, bps, kv_dim),
            w,
            (&mut st.scores, stride),
            r,
            max_c,
        )?;
        exec.kolibri11_topk(
            (&st.scores, stride),
            0,
            &sc.d_pos,
            None,
            sp.top_k,
            (&mut st.sel, sp.top_k + 1),
            r,
        )?;
    } else {
        let pool = Some((&st.pool, pool_stride));
        exec.kolibri11_index_scores(
            &st.qr,
            (&kvs.k, 1),
            rows,
            (bt, bps, kv_dim),
            pool,
            w,
            (&mut st.scores, stride),
            r,
            stride,
        )?;
        exec.kolibri11_topk(
            (&st.scores, stride),
            1,
            &sc.d_pos,
            pool,
            sp.top_k,
            (&mut st.sel, sp.top_k + 1),
            r,
        )?;
    }
    let scale = 1.0 / (hd as f32).sqrt();
    if fast && let Some((ur, um, uc)) = st.union.as_mut() {
        exec.kolibri11_union(rows, (bt, bps), (&st.sel, sp.top_k + 1), r, (ur, um, uc))?;
        let planes = (&kvs.k, &kvs.v, kv_dim);
        exec.kolibri11_union_attn(
            &sc.qn,
            planes,
            (ur, um, uc),
            (nh, n_kv, scale),
            r,
            &mut sc.attn,
        )?;
        return Ok(true);
    }
    let splits = if pass.decode {
        decode_splits(exec.sm_count(), r, n_kv)
    } else {
        1
    };
    let sel = (&st.sel, sp.top_k + 1);
    let geo = (nh, n_kv, scale);
    let planes = (&kvs.k, &kvs.v);
    if splits > 1 {
        let part = Some((&mut sc.attn_o, &mut sc.attn_ml, splits));
        exec.kolibri11_sparse_attn(
            &sc.qn,
            planes,
            rows,
            (bt, bps, kv_dim),
            sel,
            geo,
            &mut sc.attn,
            part,
            r,
        )?;
        exec.attn_combine_batch(
            &sc.attn_o,
            &sc.attn_ml,
            &sc.sinks,
            &mut sc.attn,
            nh,
            hd,
            splits,
            r,
        )?;
    } else {
        exec.kolibri11_sparse_attn(
            &sc.qn,
            planes,
            rows,
            (bt, bps, kv_dim),
            sel,
            geo,
            &mut sc.attn,
            None,
            r,
        )?;
    }
    Ok(true)
}

/// Key splits for a decode tick: enough CTAs (rows x KV heads x splits) to
/// cover the die twice over, no more than the combine's partial planes hold.
fn decode_splits(sm_count: usize, r: usize, n_kv: usize) -> usize {
    (2 * sm_count)
        .div_ceil((r * n_kv).max(1))
        .clamp(1, super::batch::MAX_ATTN_SPLITS)
}
