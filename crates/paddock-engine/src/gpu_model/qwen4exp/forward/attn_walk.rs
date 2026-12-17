//! A prompt walk's attention layers over halves: the q | gate projection lands
//! f16 rows, and one call takes them from there to the rows the out projection
//! reads, eight positions at a time (gpu/qsa_walk.rs) - the norm, the rotary
//! positions, the attention over each row's blocks and the gate. The passes it
//! stands for (attn.rs; they stay for every other model and walk) are five over
//! the rows in memory, gather a row's blocks for two rows, and send a prompt's
//! first tokens, which see every block, through the dense kernel.
//!
//! The device, the pools' class and the layer's planes elect it at load, and
//! neither a walk's width nor its depth does, so a prompt's rows are one class
//! however they come (inv.rs).

use super::super::AttnW;
use super::attn::kv_rows;
use super::qsa::qsa_select;
use super::*;
use crate::gpu::{QsaAt, QsaWalk};

/// `PADDOCK_Q4X_NO_QSA_GROUP=1` keeps a prompt walk's rows in pairs (A/B).
fn pinned_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_NO_QSA_GROUP").is_some())
}

/// Whether prompt walks attend so on this device and over these pools. The
/// loader asks it too: elsewhere nothing reads a layer's planes in s8
/// ([`AttnW::s8`]).
pub(in super::super) fn attends_by_groups(e: &GpuExecutor, c: &Qwen4ExpConfig) -> bool {
    let q_dim = c.n_heads * c.head_dim;
    // (its rows lie in the staging plane and where a GDN layer's gate does)
    !(pinned_off() || KV4() || 2 * q_dim > c.hc_width() || q_dim > c.gdn_z_rows())
        && e.q4x_qsa_walk_takes(&qsa_row::shape(c), KV())
}

/// What walks of up to `t` rows of `slots` sequences attend in; `None` where
/// they do not attend so ([`attends_by_groups`]).
pub(super) fn room(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    t: usize,
    slots: usize,
) -> Result<Option<QsaWalk>, GpuModelError> {
    if !attends_by_groups(e, c) {
        return Ok(None);
    }
    Ok(e.q4x_qsa_walk_room((t, slots), &qsa_row::shape(c), KV())?)
}

/// Set out a prompt walk's `runs` for its attention layers, and say whether
/// they run so: the model attends through its indexer (`sparse`).
pub(super) fn stage(
    e: &GpuExecutor,
    sc: &mut Scratch,
    stage: &DenseStage,
    sparse: bool,
    runs: &[Run],
) -> Result<bool, GpuModelError> {
    if !(stage.inv && sc.h16 && sparse && sc.halves.is_some()) {
        return Ok(false);
    }
    let Some(walk) = sc.attn_walk.as_mut() else {
        return Ok(false);
    };
    e.q4x_qsa_walk_stage(walk, runs.iter().map(|r| (r.row0, r.len)))?;
    Ok(true)
}

/// What the mix in front of the layer lands for it, where its planes run over
/// halves or are read in s8; `None` where they do not.
pub(super) fn reads(e: &GpuExecutor, w: &AttnW, sc: &Scratch) -> Option<BiReads> {
    if w.s8.is_some() && sc.halves.as_ref()?.codes.is_some() {
        return Some(BiReads::S8);
    }
    let wide = [&w.q, &w.o].iter().all(|p| p.lands_f16(e));
    let narrow = [&w.k, &w.v, &w.idx_qk].iter().all(|p| p.lands_f32(e));
    (wide && narrow).then_some(BiReads::HALVES)
}

/// The layer over the walk's `n` rows, from the block input's halves to the
/// block output's ([`Halves`]), where [`stage`] and [`reads`] say so.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &AttnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    (kc, vc): (&mut CudaSlice<u8>, &mut CudaSlice<u8>),
    (keys, ring): (&mut CudaSlice<half::bf16>, &mut CudaSlice<f32>),
    max_ctx: usize,
    (tab, bps): (&CudaSlice<u32>, usize),
    n: usize,
) -> Result<(), GpuModelError> {
    let declined = || GpuModelError::Unsupported("an attention layer without its halves".into());
    let halves = sc.halves.as_ref().ok_or_else(declined)?;
    // (the queries in the staging plane, which none of the passes behind this
    // one takes)
    if let (Some(p), Some(codes)) = (&w.s8, &halves.codes) {
        let narrow = [
            S8Land::F32(&p.k, &mut sc.d_k),
            S8Land::F32(&p.v, &mut sc.d_v),
            S8Land::F32(&p.idx_qk, &mut sc.d_idx_qk),
        ];
        e.pf_tile(&codes.bi, narrow, n)?;
        e.pf_tile(&codes.bi, [S8Land::F16(&p.q, &mut stage.x16)], n)?;
    } else {
        let bi = &halves.bi;
        w.k.land_f32(e, bi, &mut sc.d_k, n)?;
        w.v.land_f32(e, bi, &mut sc.d_v, n)?;
        w.idx_qk.land_f32(e, bi, &mut sc.d_idx_qk, n)?;
        w.q.land_f16(e, bi, &mut stage.x16, n)?;
    }
    pm_lap(e, "attn-proj");
    kv_rows(e, c, w, sc, (kc, vc), (tab, bps), n, false)?;
    pm_lap(e, "attn-qkv");
    qsa_index(e, c, w, sc, stage, keys, ring, tab, bps, n, true)?;
    pm_lap(e, "attn-qsa-index");
    // the rows that see more blocks than they may pick; the others want them all
    let deep = sc.attn_walk.as_ref().ok_or_else(declined)?.deep().to_vec();
    for rows in deep {
        qsa_select(e, c, sc, keys, max_ctx, tab, bps, rows, stage.tick_rows())?;
    }
    pm_lap(e, "attn-qsa-select");
    let Scratch {
        attn_walk: Some(walk),
        halves: Some(Halves { out, zg, codes, .. }),
        d_pos,
        d_mrope,
        d_slots,
        d_qsa_sel,
        d_qsa_cnt,
        ..
    } = sc
    else {
        return Err(declined());
    };
    let at = QsaAt {
        pos: d_pos,
        rope: d_mrope,
        slots: d_slots,
        pages: tab,
        pages_per_slot: bps,
        rows: n,
    };
    e.q4x_qsa_walk(
        walk,
        at,
        (d_qsa_sel, d_qsa_cnt),
        (&stage.x16, &w.q_norm.buf),
        (kc, vc),
        zg,
        1.0 / (c.head_dim as f32).sqrt(),
    )?;
    pm_lap(e, "attn-qsa");
    if let (Some(p), Some(codes)) = (&w.s8, codes) {
        e.f16_to_s8_rows(zg, &mut codes.wide, n, c.attn_o_in(), None)?;
        e.pf_tile(&codes.wide, [S8Land::F16(&p.o, out)], n)?;
    } else {
        w.o.land_f16(e, zg, out, n)?;
    }
    pm_lap(e, "attn-out");
    sc.out_h16 = true;
    Ok(())
}
