//! The routed pair on all-Q8_0 expert seats (the MTP head's block, and a
//! Q8_0 GGUF's whole trunk): token-batched at small widths and on row-exact
//! walks, sorted by expert above `q8_sorted_min_rows()` rows - the prefill
//! shape, where the token-batched arm re-reads an expert's rows for every
//! routed pair.

use cudarc::driver::CudaSlice;

use super::Scratch;
use crate::gpu::GpuExecutor;
use crate::gpu_model::gpt_oss::GpuModelError;
use paddock_models::qwen4exp::Qwen4ExpConfig;

/// Sorted-expert scratch for a Q8_0 seat (`q8_moe_routed` above
/// `q8_sorted_min_rows()` rows), sized for `max_rows` rows.
pub(crate) struct Q8Wide {
    pub srow: CudaSlice<u32>,
    pub sslot: CudaSlice<u32>,
    pub bexp: CudaSlice<u32>,
    pub fused: CudaSlice<f32>,
    pub fq: CudaSlice<i8>,
    pub fs: CudaSlice<f32>,
    pub part: CudaSlice<f32>,
    /// The mmq-tile prefill pair's planes (`pm_ok` seats only): the walk's
    /// activations in the mmq layout, and the down's input over 128-row
    /// blocks.
    pub yq: Option<CudaSlice<u8>>,
    pub yo: Option<CudaSlice<u8>>,
    pub max_rows: usize,
    pub max_blocks: usize,
}

impl Q8Wide {
    /// Scratch for walks of up to `rows` rows (moe_align's bound: every expert
    /// rounds its pairs up to one block), sized for the 128-row blocks'
    /// padding - the 64- and 32-row tiles fit inside it.
    ///
    /// `q8`: a Q8_0 seat rides it (its SwiGLU planes); `f8`: a 128x128 FP8
    /// seat does (the e4m3 record planes, which are the mmq tile's layout).
    pub(super) fn new(
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        rows: usize,
        q8: bool,
        f8: bool,
    ) -> Result<Self, GpuModelError> {
        let nb = (rows * c.n_active).div_ceil(64) * 2 + c.n_expert * 4;
        // the Q8_0 pair's SwiGLU planes; the FP8 seat's bm-8 arm stages its
        // f32 SwiGLU in `fused` too
        let q8n = if q8 || f8 { nb * 32 * c.moe_ff } else { 1 };
        let (yq, yo) = if f8 || (q8 && pm_ok(e, c)) {
            let nb128 = (rows * c.n_active + c.n_expert * (PM_BM - 1)).div_ceil(PM_BM);
            (
                Some(e.alloc_u8(c.hidden / 128 * rows.next_multiple_of(128) * 144)?),
                Some(e.alloc_u8(c.moe_ff / 128 * nb128 * PM_BM * 144)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            srow: e.alloc_u32(nb * 32)?,
            sslot: e.alloc_u32(nb * 32)?,
            bexp: e.alloc_u32(nb)?,
            fused: e.alloc(q8n)?,
            fq: e.alloc_i8(if q8 { q8n } else { 1 })?,
            fs: e.alloc(if q8 { nb * c.moe_ff } else { 1 })?,
            part: e.alloc(rows * c.n_active * c.hidden)?,
            yq,
            yo,
            max_rows: rows,
            max_blocks: nb,
        })
    }
}

/// Rows above which a Q8_0 seat walks its experts on the sorted MMA pair;
/// below it the exact expert-major twins (or the token-batched pair) serve.
/// Measured at this expert shape on GB10 (us a call, gate|up + down): 64
/// rows xm 3635 / MMA 4211, 128 rows 4396 / 4655, 256 rows 5607 / 4840 - the
/// expert-major pair reads each touched expert once and wins until the MMA's
/// 32-pair blocks fill. A row-exact walk (the speculative verify) never takes
/// the MMA pair: that is the decode tick's class, row by row. Dev switch
/// `PADDOCK_Q4X_Q8_SORTED_MIN=<rows>` moves the crossover (A/B).
fn q8_sorted_min_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q4X_Q8_SORTED_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

/// Routed pairs per expert (on average) from which the MMA pair takes 64-row
/// blocks: each expert's weights are read half as often, which pays once the
/// blocks fill; below it the padding costs more than the reads save (the
/// qwen35 lane's election, same kernels).
const Q8_BM64_FILL: usize = 64;

/// The routed pair on all-Q8_0 seats (the MTP head's block): the qwen3.6-A3B
/// Q8_0 SwiGLU class - int8 activations per 32, f32 block scales, exact int
/// dots. Leaves `d_mix` = the top-k-weighted routed output, as the other arms,
/// unless `tail16` (the caller folds the shared expert's gated add next) and
/// the walk takes the mmq-tile pair: then it returns true with the partials
/// left in f16 in `wide.part` for `moe_slot_combine_gated_h16`. The partials
/// are most of a prefill MoE layer's traffic (a 4096-row walk writes and
/// re-reads 268 MB of them in f32), and that fold takes the shared add along.
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_moe_routed(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    gate: &crate::gpu::RepackedQ8,
    up: &crate::gpu::RepackedQ8,
    down: &crate::gpu::RepackedQ8,
    sc: &mut Scratch,
    n: usize,
    wide: Option<&mut Q8Wide>,
    row_exact: bool,
    // a batch-invariant prompt walk (`DenseStage::inv`): the mmq-tile pair
    // at every width, so a row's arithmetic is the same whatever walks
    // beside it (its blocks only group rows)
    inv: bool,
    tail16: bool,
    // `d_hcq` already holds `d_bi`'s mmq rows (bi_q.rs): the pair reads them
    bi_q: bool,
) -> Result<bool, GpuModelError> {
    let (h, k, ff) = (c.hidden, c.n_active, c.moe_ff);
    let sorted = n > q8_sorted_min_rows() && !row_exact;
    // the mmq-tile pair takes the sorted arm once its 128-row blocks fill
    let pm = (inv || sorted && n * k >= c.n_expert * pm_fill())
        && wide.as_deref().is_some_and(|wd| wd.yq.is_some())
        && !pm_pinned_off();
    if !pm {
        e.quantize_q8(&sc.d_bi, &mut sc.d_xq, &mut sc.d_xs, n * h)?;
    }
    match wide {
        Some(wd) if pm => {
            if n > wd.max_rows {
                return Err(GpuModelError::Unsupported(format!(
                    "Q8_0 expert seat: {n} rows, the sorted scratch holds {}",
                    wd.max_rows
                )));
            }
            let nb = (n * k + c.n_expert * (PM_BM - 1)).div_ceil(PM_BM);
            let Q8Wide {
                srow,
                sslot,
                bexp,
                part,
                yq: Some(yq),
                yo: Some(yo),
                max_blocks,
                ..
            } = wd
            else {
                unreachable!("pm checked the planes");
            };
            if nb * PM_BM > *max_blocks * 32 {
                return Err(GpuModelError::Unsupported(format!(
                    "Q8_0 expert seat: {nb} blocks of {PM_BM} overrun the sorted scratch"
                )));
            }
            if !bi_q {
                e.quantize_q8_mmq(&sc.d_bi, yq, h, n)?;
            }
            e.moe_align_bm(&sc.d_idx, srow, sslot, bexp, n, k, c.n_expert, PM_BM, nb)?;
            e.q8_0_moe_gate_up_pm(
                gate,
                up,
                srow,
                bexp,
                if bi_q { &sc.d_hcq } else { yq },
                yo,
                n.next_multiple_of(128),
                nb,
                false,
            )?;
            if tail16 && e.has_q8_moe_tail_h16() && !super::super::moe_part_f32() {
                e.q8_0_moe_down_pm_h16(down, srow, sslot, bexp, &sc.d_topw, yo, part, k, nb)?;
                return Ok(true);
            }
            e.q8_0_moe_down_pm(down, srow, sslot, bexp, &sc.d_topw, yo, part, k, nb)?;
            e.zero_region(&mut sc.d_mix, 0, n * h)?;
            e.moe_slot_combine(part, &mut sc.d_mix, h, k, n)?;
        }
        Some(wd) if sorted => {
            if n > wd.max_rows {
                return Err(GpuModelError::Unsupported(format!(
                    "Q8_0 expert seat: {n} rows, the sorted scratch holds {}",
                    wd.max_rows
                )));
            }
            let mma = mma_pair(e);
            let bm = if mma
                && n * k >= c.n_expert * Q8_BM64_FILL
                && e.kernels().is_ok_and(|t| t.moe_align_bm.is_some())
                && !bm64_pinned_off()
            {
                64
            } else {
                32
            };
            // this walk's bound: every expert rounds its pairs up to a block
            let nb = (n * k + c.n_expert * (bm - 1)).div_ceil(bm);
            if nb * bm > wd.max_blocks * 32 {
                return Err(GpuModelError::Unsupported(format!(
                    "Q8_0 expert seat: {nb} blocks of {bm} overrun the sorted scratch"
                )));
            }
            if bm == 64 {
                e.moe_align_bm(
                    &sc.d_idx,
                    &mut wd.srow,
                    &mut wd.sslot,
                    &mut wd.bexp,
                    n,
                    k,
                    c.n_expert,
                    bm,
                    nb,
                )?;
            } else {
                e.moe_align(
                    &sc.d_idx,
                    &mut wd.srow,
                    &mut wd.sslot,
                    &mut wd.bexp,
                    n,
                    k,
                    c.n_expert,
                    nb,
                )?;
            }
            if mma {
                // the int8-MMA pair: the gate|up pass writes its SwiGLU
                // output already quantized, the down pass the
                // top-k-weighted slot rows
                e.q8_0_moe_gate_up_mma(
                    gate, up, &wd.srow, &wd.bexp, &sc.d_xq, &sc.d_xs, &mut wd.fq, &mut wd.fs, nb,
                    bm,
                )?;
                e.q8_0_moe_down_mma(
                    down,
                    &wd.srow,
                    &wd.sslot,
                    &wd.bexp,
                    &sc.d_topw,
                    &wd.fq,
                    &wd.fs,
                    &mut wd.part,
                    k,
                    nb,
                    bm,
                )?;
            } else {
                e.q8_0_moe_gate_up_sorted(
                    gate,
                    up,
                    &wd.srow,
                    &wd.bexp,
                    &sc.d_xq,
                    &sc.d_xs,
                    &mut wd.fused,
                    nb,
                )?;
                e.quantize_q8(&wd.fused, &mut wd.fq, &mut wd.fs, nb * 32 * ff)?;
                e.q8_0_moe_down_sorted(
                    down,
                    &wd.srow,
                    &wd.sslot,
                    &wd.bexp,
                    &sc.d_topw,
                    &wd.fq,
                    &wd.fs,
                    &mut wd.part,
                    k,
                    nb,
                )?;
            }
            e.zero_region(&mut sc.d_mix, 0, n * h)?;
            e.moe_slot_combine(&wd.part, &mut sc.d_mix, h, k, n)?;
        }
        // The expert-major twins (slots 1050-1051): the token-batched pair's
        // per-pair arithmetic, bit for bit, over moe_align's 8-pair blocks -
        // each expert read once a block, not once a pair. Exact, so it serves
        // the row-exact verify as well as the decode ticks.
        Some(wd) if n >= q8_xm_min_rows() && xm_ok(e, c) => {
            const BM: usize = 8;
            // an expert's pairs round up to whole blocks, and no block is
            // emptier than one pair: the tighter of the two bounds sizes the
            // grid (its spare blocks are PAD and exit at once)
            let nb = (n * k + c.n_expert * (BM - 1)).div_ceil(BM).min(n * k);
            if nb * BM > wd.max_blocks * 32 {
                return Err(GpuModelError::Unsupported(format!(
                    "Q8_0 expert seat: {nb} blocks of {BM} overrun the sorted scratch"
                )));
            }
            e.moe_align_bm(
                &sc.d_idx,
                &mut wd.srow,
                &mut wd.sslot,
                &mut wd.bexp,
                n,
                k,
                c.n_expert,
                BM,
                nb,
            )?;
            e.q8_0_moe_gate_up_xm(
                gate,
                up,
                &wd.srow,
                &wd.sslot,
                &wd.bexp,
                &sc.d_xq,
                &sc.d_xs,
                &mut sc.d_act,
                k,
                BM,
                nb,
                false,
            )?;
            e.quantize_q8(&sc.d_act, &mut sc.d_fq, &mut sc.d_fs, n * k * ff)?;
            e.q8_0_moe_down_xm(
                down,
                &wd.srow,
                &wd.sslot,
                &wd.bexp,
                &sc.d_topw,
                &sc.d_fq,
                &sc.d_fs,
                &mut wd.part,
                k,
                BM,
                nb,
            )?;
            e.zero_region(&mut sc.d_mix, 0, n * h)?;
            e.moe_slot_combine(&wd.part, &mut sc.d_mix, h, k, n)?;
        }
        _ => {
            e.q8_0_moe_gate_up(gate, up, &sc.d_idx, &sc.d_xq, &sc.d_xs, &mut sc.d_act, k, n)?;
            e.quantize_q8(&sc.d_act, &mut sc.d_fq, &mut sc.d_fs, n * k * ff)?;
            e.q8_0_moe_down(
                down,
                &sc.d_idx,
                &sc.d_topw,
                &sc.d_fq,
                &sc.d_fs,
                &mut sc.d_mix,
                k,
                n,
            )?;
        }
    }
    Ok(false)
}

/// Routed rows a block of the mmq-tile prefill pair (slots 1053-1054).
const PM_BM: usize = 128;

/// Routed pairs per expert (on average) from which the mmq-tile pair takes
/// the sorted arm. GB10, gate|up + down a layer at this expert shape: 1024
/// tokens (32 pairs an expert) 5495 us on the 64-row bodies vs 5615, 2048
/// tokens 6099 vs 5940, 4096 7567 vs 6944 - its 128-row blocks pad a third of
/// their rows at 128 pairs an expert, so the bigger tile only paid once the
/// blocks filled (64). Re-elected at 32 once the pair's f16 tail landed
/// (slots 1073-1074, which only the pair has): whole prompts, TTFT at 1.5K
/// tokens 0.42 -> 0.38 s, 1.9K 0.49 -> 0.45. Then 16 (2026-12-10): that sweep
/// never reached the walks the floor actually moves - at 1.5K tokens every
/// expert already holds ~48 pairs - and in the 512..1023-row band the pair
/// wins outright, padding and all, because the walk is a weight stream there
/// and the f16 tail drops the f32 partials' round trip. One prompt, TTFT
/// median of 5-6: 635 tokens 265 -> 245 ms, 880 tokens 311 -> 294 (24 and 16
/// alike there), 405 tokens untouched (below the floor either way).
const PM_FILL: usize = 16;

/// [`PM_FILL`], or `PADDOCK_Q4X_PM_FILL` (sweeps).
fn pm_fill() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q4X_PM_FILL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PM_FILL)
    })
}

/// The mmq-tile prefill pair is in the pack and the shape is its (hidden and
/// expert ff whole 128-K chunks).
fn pm_ok(e: &GpuExecutor, c: &Qwen4ExpConfig) -> bool {
    c.hidden.is_multiple_of(128)
        && c.moe_ff.is_multiple_of(128)
        && e.has_q8_moe_pm()
        && e.kernels().is_ok_and(|t| t.moe_align_bm.is_some())
}

/// Dev switch `PADDOCK_NO_Q8PM=1`: pin the q8 prefill bodies (A/B, and the
/// end-to-end bit check - both arms land the same partials).
fn pm_pinned_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_Q8PM").is_some())
}

/// Dev switch `PADDOCK_NO_QMOE_BM64=1` (the qwen35 lane's): pin the 32-row
/// blocks everywhere - the A/B leg, and the bit-identity check (the tile
/// only regroups rows; padding rows are zeros).
fn bm64_pinned_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_NO_QMOE_BM64").is_some())
}

/// Rows from which the expert-major twins replace the token-batched pair
/// (dev switch `PADDOCK_Q4X_Q8_XM_MIN=<rows>`, 0 = never; A/B).
fn q8_xm_min_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        match paddock_models::dev_var!("PADDOCK_Q4X_Q8_XM_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(0) => usize::MAX,
            Some(r) => r,
            None => 4,
        }
    })
}

/// The expert-major twins and the bm-sort they read are in the pack, and the
/// shape is theirs (rows of whole 512-wide chunk groups: hidden <= 4096,
/// expert ff <= 2048).
fn xm_ok(e: &GpuExecutor, c: &Qwen4ExpConfig) -> bool {
    c.hidden.is_multiple_of(512)
        && c.hidden <= 4096
        && c.moe_ff.is_multiple_of(512)
        && c.moe_ff <= 2048
        && e.has_q8_moe_xm()
        && e.kernels().is_ok_and(|t| t.moe_align_bm.is_some())
}

/// The sorted int8-MMA pair is in the pack (the dp4a sorted pair otherwise).
fn mma_pair(e: &GpuExecutor) -> bool {
    e.compute_capability().0 >= 8
        && e.kernels()
            .is_ok_and(|k| k.q8_0_moe_gate_up_mma.is_some() && k.q8_0_moe_down_mma.is_some())
}

/// The routed experts of a 128x128 block-scaled FP8 seat (slots 1056-1058):
/// the walk's rows quantized per 128 to e4m3 records, sorted into blocks of
/// `f8g_bm` tokens, gate|up + SwiGLU (landing as the down's records), the
/// down into per-pair partials, the fixed-order slot combine. Every width
/// runs the same tile, so there is no row-exact arm to elect: a verify row
/// already lands where the decode tick lands it. (Where the device elects
/// `moe_layer::band_rows`, every decode walk takes that launch instead.)
#[allow(clippy::too_many_arguments)]
pub(super) fn f8g_moe_routed(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    gate: &crate::gpu::F8gPlane,
    up: &crate::gpu::F8gPlane,
    down: &crate::gpu::F8gPlane,
    sc: &mut Scratch,
    n: usize,
    wide: Option<&mut Q8Wide>,
) -> Result<(), GpuModelError> {
    let (h, k) = (c.hidden, c.n_active);
    let unsup = |m: String| GpuModelError::Unsupported(m);
    let wd = wide.ok_or_else(|| unsup("FP8 expert seat without its sorted scratch".into()))?;
    if n > wd.max_rows {
        return Err(unsup(format!(
            "FP8 expert seat: {n} rows, the sorted scratch holds {}",
            wd.max_rows
        )));
    }
    let bm = f8g_bm(n * k, c.n_expert);
    // every expert rounds its pairs up to a block, and no block is emptier
    // than one pair: the tighter bound sizes the grid (spare blocks are PAD)
    let nb = (n * k + c.n_expert * (bm - 1)).div_ceil(bm).min(n * k);
    if nb * bm > wd.max_blocks * 32 {
        return Err(unsup(format!(
            "FP8 expert seat: {nb} blocks of {bm} overrun the sorted scratch"
        )));
    }
    let (Some(yq), Some(yo)) = (wd.yq.as_mut(), wd.yo.as_mut()) else {
        return Err(unsup("FP8 expert seat without its record planes".into()));
    };
    e.f8g_quant(&sc.d_bi, yq, n, h)?;
    e.moe_align_bm(
        &sc.d_idx,
        &mut wd.srow,
        &mut wd.sslot,
        &mut wd.bexp,
        n,
        k,
        c.n_expert,
        bm,
        nb,
    )?;
    e.f8g_moe_gate_up(
        gate,
        up,
        &wd.srow,
        &wd.bexp,
        yq,
        yo,
        &mut wd.fused,
        n,
        bm,
        nb,
    )?;
    e.f8g_moe_down(
        down,
        &wd.srow,
        &wd.sslot,
        &wd.bexp,
        &sc.d_topw,
        yo,
        &mut wd.part,
        k,
        bm,
        nb,
    )?;
    e.zero_region(&mut sc.d_mix, 0, n * h)?;
    e.moe_slot_combine(&wd.part, &mut sc.d_mix, h, k, n)?;
    Ok(())
}

/// Which sorted-expert scratch a set of seats needs: (a Q8_0 seat, a 128x128
/// FP8 seat).
pub(super) fn wide_kinds<'a>(
    seats: impl Iterator<Item = &'a crate::gpu_model::qwen4exp::ExpertSeats>,
) -> (bool, bool) {
    use crate::gpu_model::qwen4exp::ExpertSeats;
    seats.fold((false, false), |(q8, f8), s| {
        (
            q8 || matches!(s, ExpertSeats::Q8 { .. }),
            f8 || matches!(s, ExpertSeats::F8g { .. }),
        )
    })
}

/// Tokens a block of the FP8 tile carries: the smallest block that keeps
/// the walk's experts fed, since every block re-reads its expert's planes
/// (values are the same at every size).
fn f8g_bm(pairs: usize, n_expert: usize) -> usize {
    let per = pairs / n_expert.max(1);
    match per {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        _ => 64,
    }
}
