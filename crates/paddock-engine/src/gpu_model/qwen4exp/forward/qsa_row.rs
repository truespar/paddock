//! The attention sublayer of a decode walk by rows (pack slots 1224 to 1226;
//! attn/qsa_append.cuh, attn/qsa_row.cuh): the narrow projections, one launch
//! that leaves the rows in the caches and makes the indexer's queries, the
//! selection, one launch from the q | gate rows and the picks to the out
//! projection's rows. `attn_pass`'s way has a launch for each of the norms,
//! the turns, the appends, the split, the splits' sum and the gate: fourteen a
//! layer, each of a few microseconds and each waiting for the one before it.
//! Among the walks that go by rows (`takes`), a row's bits are its own,
//! whichever rows walk with it.

use super::qsa::qsa_select;
use super::*;
use crate::gpu::{QsaAt, QsaCaches, QsaShape};
use crate::gpu_model::qwen4exp::AttnW;

/// Dev switch `PADDOCK_Q4X_NO_QSA_ROW=1`: decode walks keep a launch for every
/// step of the sublayer (A/B).
fn pinned_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_NO_QSA_ROW").is_some())
}

/// What the attention's launches on one stream share; `None` where decode
/// walks do not go by rows: the layers' shape, the device, the pack or the
/// pools are not for it.
pub(super) fn room(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
) -> Result<Option<CudaSlice<u8>>, GpuModelError> {
    if pinned_off() || KV4() || KV() != KvDtype::Fp8E4m3 {
        return Ok(None);
    }
    let room = if e.has_qsa_append() {
        e.q4x_qsa_row_room(&shape(c))?
    } else {
        None
    };
    // (another board is the pack's election, not a loss)
    if room.is_none() && c.qwen4 && e.compute_capability() == (12, 1) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                "qwen4exp: no attention by rows for decode walks (pack slots 1224 - 1226): \
                 they keep a launch for every step"
            );
        });
    }
    Ok(room)
}

/// The longest run of one sequence's rows, for a walk that goes by rows: one
/// of the decode band, in the classes whose ticks and verify rows read the
/// block input as it is, whose runs do not lap the ring of raw keys - its
/// entries of before the walk are read while the walk's own are written.
pub(super) fn takes(
    w: &AttnW,
    sc: &Scratch,
    stage: &DenseStage,
    n: usize,
    phase: Phase,
    runs: &[Run],
) -> Option<usize> {
    let run = match runs.iter().map(|r| r.len).max() {
        Some(longest) => longest,
        None if matches!(phase, Phase::Decode | Phase::DecodeBatch) => 1,
        None => n,
    };
    let plain = |p: &DensePlane| matches!(p, DensePlane::Dual { .. } | DensePlane::Bf16(_));
    // the decode band's rows: a verify walk's and a tick's
    let most = if stage.row_exact {
        moe_layer::VERIFY_BAND_ROWS
    } else {
        32
    };
    (!stage.inv
        && sc.qsa_room.is_some()
        && n <= most
        && run + QSA_BLOCK <= QSA_RING
        && [&w.q, &w.k, &w.v, &w.idx_qk].into_iter().all(plain))
    .then_some(run)
}

pub(super) fn shape(c: &Qwen4ExpConfig) -> QsaShape {
    let [t, h, w, _] = MROPE_SECTIONS;
    QsaShape {
        heads: c.n_heads,
        kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        idx: (c.idx_heads, c.idx_head_dim),
        block: QSA_BLOCK,
        picks: c.idx_budget / c.idx_compress.max(1),
        rotary: (c.rotary_dim, yarn_params(c).0, [t, h, w]),
        eps: c.eps,
    }
}

/// The sublayer over the `n` rows of `d_bi`, into `d_mix`: `attn_pass`'s, for
/// a walk that [`takes`] has told the longest `run` of.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &AttnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    (kc, vc): (&mut CudaSlice<u8>, &mut CudaSlice<u8>),
    (keys, ring): (&mut CudaSlice<half::bf16>, &mut CudaSlice<f32>),
    max_ctx: usize,
    (tab, bps): (&CudaSlice<u32>, usize),
    (n, run): (usize, usize),
    // the narrow projections and the appends beside q's
    fork: bool,
    // append the rows and stop (`attn_pass`)
    kv_only: bool,
    see: Option<&ChainSee>,
) -> Result<(), GpuModelError> {
    let s = shape(c);
    // (a plane that runs its one-row entries row by row stages them in `stage`)
    let twins = !stage.row_exact
        || [&w.q, &w.k, &w.v, &w.idx_qk]
            .iter()
            .all(|p| p.exact_twin(e));
    let forked =
        fork && !kv_only && twins && super::super::gdn_fork_enabled() && e.side_fork().is_ok();
    // until the join no plane may stage rows one at a time (`DenseStage::forked`)
    stage.forked = forked;
    let narrow = &mut [
        (&w.k, &mut sc.d_k),
        (&w.v, &mut sc.d_v),
        (&w.idx_qk, &mut sc.d_idx_qk),
    ];
    if !DensePlane::matmul_together(e, narrow, &sc.d_bi, n, stage)? {
        for (p, y) in narrow {
            p.matmul(e, &sc.d_bi, y, n, stage)?;
        }
    }
    let at = QsaAt {
        pos: &sc.d_pos,
        rope: &sc.d_mrope,
        slots: &sc.d_slots,
        pages: tab,
        pages_per_slot: bps,
        rows: n,
    };
    let ran = e.q4x_qsa_append(
        &s,
        at,
        (&sc.d_idx_bpos, run),
        (&sc.d_k, &sc.d_v, &sc.d_idx_qk),
        [&w.k_norm.buf, &w.idx_q_norm.buf, &w.idx_k_norm.buf],
        QsaCaches {
            k: kc,
            v: vc,
            keys,
            ring,
            ring_len: QSA_RING,
        },
        &mut sc.d_idx_q,
        KV(),
    )?;
    if !ran {
        return Err(declined());
    }
    pm_lap(e, "attn-append");
    if kv_only {
        return Ok(());
    }
    if forked {
        e.side_end()?;
    }
    w.q.matmul(e, &sc.d_bi, &mut sc.d_qg, n, stage)?;
    if forked {
        e.side_join()?;
        stage.forked = false;
    }
    pm_lap(e, "attn-qmm");
    // a chain step sees what step 0 saw (`ChainSee`)
    if let Some(see) = see {
        e.upload_u32(see.pos, &mut sc.d_pos)?;
    }
    if !see.is_some_and(|s| s.staged) {
        qsa_select(e, c, sc, keys, max_ctx, tab, bps, 0..n, stage.tick_rows())?;
    }
    let at = QsaAt {
        pos: &sc.d_pos,
        rope: &sc.d_mrope,
        slots: &sc.d_slots,
        pages: tab,
        pages_per_slot: bps,
        rows: n,
    };
    let ran = e.q4x_qsa_row(
        &s,
        at,
        (&sc.d_qg, &w.q_norm.buf),
        (kc, vc, KV()),
        (&sc.d_qsa_sel, &sc.d_qsa_cnt),
        &mut sc.d_attn,
        sc.qsa_room.as_mut().ok_or_else(declined)?,
        1.0 / (c.head_dim as f32).sqrt(),
    )?;
    if !ran {
        return Err(declined());
    }
    pm_lap(e, "attn-qsa");
    w.o.matmul(e, &sc.d_attn, &mut sc.d_mix, n, stage)?;
    pm_lap(e, "attn-out");
    Ok(())
}

fn declined() -> GpuModelError {
    GpuModelError::Unsupported("the attention by rows declined the walk it was elected for".into())
}
