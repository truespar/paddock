//! The four-stream residual graph, retaining the elected GGUF's folded gamma
//! and F32 activation contract across c=1, c=4 and prefill. Tiny projections
//! use register reuse; wider rows use bounded F32 TensorOps tiles.
use super::geometry::Geometry;
use super::{affine, mlx};
use crate::{
    device::{Buffer, Commands, MetalDevice, MetalError, Result},
    weights::Weight,
};
use paddock_models::mapped::MappedGguf;

pub(super) const WIDTH: usize = 2560;
pub(super) const WIDE: usize = WIDTH * 4;
const LOW: usize = 320;
pub(super) const EPS: f32 = 1e-6;
#[cfg(test)]
thread_local! {
    pub(super) static HC_VECTOR_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static HC_UP_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static HC_COMBINE_NORM_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static HC_DOWN_MULTI_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static HC_COMMIT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// q4a_hc_norm_down_ks (split over k by stream) for committed sites.
    pub(super) static HC_KSPLIT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Most rows a committed HC site takes (production: 1).
    pub(super) static HC_COMMIT_ROWS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    /// q4a_hc_up_mix_rows for 2..=4 decode rows.
    pub(super) static HC_UP_ROWS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// q4a_hc_up_mix_vector_early (norm loads hoisted before the dot).
    pub(super) static HC_UP_EARLY_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Down columns per q4a_hc_norm_down threadgroup (8, 4 or 2).
    pub(super) static HC_NORM_COLUMNS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(8) };
    pub(super) static STATUS_NORM_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static STATUS_NORM_F32_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static FOLD_NORM_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static WIDE_NORM_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static HC_DOWN_THREADS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(512) };
    pub(super) static HC_UP_COLUMNS_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(2) };
}

/// The MoE fold's inputs and output plane (q4b_fold's buffers), for an HC
/// site that folds while it combines.
pub(super) struct FoldInputs<'a> {
    pub routed: &'a Buffer,
    pub weights: &'a Buffer,
    pub shared: &'a Buffer,
    pub scale: &'a Buffer,
    pub output: &'a Buffer,
}

/// A closing layer's status inputs (q4x_layer_status): the MoE routing
/// flags, a QSA layer's selection counts, and the batch's bad-flag word.
pub(super) struct LayerStatus<'a> {
    pub invalid: &'a Buffer,
    pub counts: Option<&'a Buffer>,
    pub bad: &'a Buffer,
}

impl LayerStatus<'_> {
    /// The separate status launch, over the residual H the layer left.
    pub(super) fn encode(&self, cmd: &Commands<'_>, h: &Buffer, rows: usize) {
        let wide = cmd.qwen_geometry().wide();
        cmd.dispatch(
            if cmd.bf16_residual() {
                "q4x_layer_status_bh"
            } else {
                "q4x_layer_status"
            },
            &[
                self.invalid,
                self.counts.unwrap_or(self.invalid),
                h,
                self.bad,
            ],
            &[
                rows as u32,
                (rows * wide) as u32,
                self.counts.is_some() as u32,
            ],
            [(rows * wide).div_ceil(256), 1, 1],
            256,
        );
    }
}

/// What a producer left for the next HC site: nothing (the site normalizes
/// H itself), the site's norm plane (q4b_hc_combine_norm), or a committed
/// residual (q4b_fold_commit / affine::project_commit; the site runs
/// q4a_hc_norm_down).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ahead {
    Raw,
    Normalized,
    Committed,
}

impl HyperConnection {
    /// Encode this HC site for what the producer left (see Ahead).
    pub(super) fn encode_ahead(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        s: &Workspace,
        rows: usize,
        ahead: Ahead,
    ) {
        match ahead {
            Ahead::Raw => self.encode(cmd, h, s, rows),
            Ahead::Normalized => self.encode_normalized(cmd, s, rows),
            Ahead::Committed => self.encode_committed(cmd, h, s, rows),
        }
    }
}

pub(super) fn load_weight(
    d: &MetalDevice,
    map: &MappedGguf,
    name: &str,
    dims: &[usize],
    ty: u32,
) -> Result<Weight> {
    if map.tensor_info(name).is_none_or(|t| t.raw_type != ty) {
        return Err(MetalError::Model(format!(
            "Flash Next {name}: expected type {ty}"
        )));
    }
    if crate::iquant::is_iq(ty) {
        Weight::load_iq(d, map, name, dims)
    } else {
        Weight::load(d, map, name, dims)
    }
}

/// `norm` over the residual streams H, in the pass's storage
/// (Commands::bf16_residual).
pub(super) fn norm_residual(
    cmd: &Commands<'_>,
    h: &Buffer,
    weight: &Weight,
    output: &Buffer,
    rows: usize,
) {
    if !cmd.bf16_residual() {
        return norm(cmd, h, weight, output, rows);
    }
    assert!(
        weight.ty == mlx::FOLDED_NORM,
        "BF16 residual streams need the MLX norm"
    );
    let g = cmd.qwen_geometry();
    cmd.dispatch(
        "q4b_norm_bh",
        &[h, &weight.buffer, output],
        &[g.width as u32, 4, EPS.to_bits()],
        [4, rows, 1],
        256,
    );
}

pub(super) fn norm(
    cmd: &Commands<'_>,
    input: &Buffer,
    weight: &Weight,
    output: &Buffer,
    rows: usize,
) {
    let g = cmd.qwen_geometry();
    cmd.dispatch(
        if weight.ty == mlx::FOLDED_NORM {
            "q4b_norm"
        } else {
            "q4x_norm"
        },
        &[input, &weight.buffer, output],
        &[g.width as u32, 4, EPS.to_bits()],
        [4, rows, 1],
        256,
    );
}

/// Decode router logits plus the shared-expert gate scalar in one launch
/// (q4b_router_shared_*), when `project` would run them as the batched
/// router and the step-8 affine vector program. Returns false otherwise.
pub(super) fn project_router_shared(
    cmd: &Commands<'_>,
    router: &Weight,
    shared: &Weight,
    x: &Buffer,
    logits: &Buffer,
    scale: &Buffer,
    rows: usize,
) -> bool {
    let affine_type = if cmd.qwen_geometry().qwen4() {
        affine::A4G64
    } else {
        affine::A4G32
    };
    if router.ty != mlx::BF16_MATRIX
        || !router.k.is_multiple_of(512)
        || !cmd.independent_rows()
        || shared.ty != affine_type
        || (shared.k, shared.n) != (router.k, 1)
    {
        return false;
    }
    let (name, reuse) = match rows {
        1 => ("q4b_router_shared_b1u16", 1),
        2 => ("q4b_router_shared_b2u16", 2),
        3..=4 => ("q4b_router_shared_b4u8", 4),
        _ => return false,
    };
    assert!(
        x.len() >= rows * router.k * 4
            && logits.len() >= rows * router.n * 4
            && scale.len() >= rows * 4
    );
    cmd.dispatch(
        name,
        &[&router.buffer, x, logits, &shared.buffer, scale],
        &[router.k as u32, router.n as u32, rows as u32],
        [router.n.div_ceil(4) + 1, rows.div_ceil(reuse), 1],
        128,
    );
    true
}

/// The routing outputs q4b_route writes, plus the arrival counter of the
/// launch that routes in its last threadgroup (project_router_route).
pub(super) struct RouteOutputs<'a> {
    pub ids: &'a Buffer,
    pub weights: &'a Buffer,
    pub invalid: &'a Buffer,
    pub count: &'a Buffer,
}

/// project_router_shared and q4b_route in one launch (q4b_router_route_*):
/// the last threadgroup to finish routes every row. Same bits; returns false
/// where project_router_shared would.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_router_route(
    cmd: &Commands<'_>,
    router: &Weight,
    shared: &Weight,
    x: &Buffer,
    logits: &Buffer,
    scale: &Buffer,
    route: &RouteOutputs<'_>,
    rows: usize,
) -> bool {
    let g = cmd.qwen_geometry();
    let affine_type = if g.qwen4() {
        affine::A4G64
    } else {
        affine::A4G32
    };
    if router.ty != mlx::BF16_MATRIX
        || !router.k.is_multiple_of(512)
        || !cmd.independent_rows()
        || shared.ty != affine_type
        || (shared.k, shared.n) != (router.k, 1)
        || router.n != g.experts
    {
        return false;
    }
    let (name, reuse) = match rows {
        1 => ("q4b_router_route_b1u16", 1),
        2 => ("q4b_router_route_b2u16", 2),
        3..=4 => ("q4b_router_route_b4u8", 4),
        _ => return false,
    };
    assert!(
        x.len() >= rows * router.k * 4
            && logits.len() >= rows * router.n * 4
            && scale.len() >= rows * 4
            && route.ids.len() >= rows * g.active * 4
            && route.weights.len() >= rows * g.active * 4
            && route.invalid.len() >= rows * 4
            && route.count.len() >= 4
    );
    cmd.dispatch(
        name,
        &[
            &router.buffer,
            x,
            logits,
            &shared.buffer,
            scale,
            route.ids,
            route.weights,
            route.invalid,
            route.count,
        ],
        &[router.k as u32, router.n as u32, rows as u32],
        [router.n.div_ceil(4) + 1, rows.div_ceil(reuse), 1],
        128,
    );
    true
}

/// This projection API is intentionally narrower than Weight::linear: the
/// residual/PLE planes are Q8 or F32, and never accept a prepared F16 input.
pub(super) fn project(cmd: &Commands<'_>, w: &Weight, x: &Buffer, y: &Buffer, rows: usize) {
    if affine::is_affine(w.ty) {
        return affine::project(cmd, w, x, y, rows);
    }
    if w.ty == mlx::BF16_MATRIX {
        // Share weights across independent rows without changing the scalar
        // lane walk or SIMD sum. This also covers decode beside prompt work.
        // The batched-load entries keep the identical lane walk and SIMD sum
        // (bit-compared against `linear` in the router tests) but issue a
        // block of strided loads before the in-order FMAs. Isolated M5 Max
        // medians: 1 row 9.8 -> 2.7 us, 4 rows 32.0 -> 4.0 us, 2048 rows
        // 1105 -> 511 us. They need K to fill whole unrolled blocks.
        let (name, reuse, columns) = match rows {
            _ if !w.k.is_multiple_of(512) => match rows {
                1 => ("q4b_router_r1", 1, 1),
                2..=4 => ("q4b_router_r4", 4, 1),
                32.. if cmd.tensor_accelerated() => ("q4b_router_r4c4", 4, 4),
                _ => ("q4b_router_r8", 8, 1),
            },
            1 => ("q4b_router_b1c1u16", 1, 1),
            2 => ("q4b_router_b2c1u16", 2, 1),
            3..=4 => ("q4b_router_b4c1u8", 4, 1),
            5..=31 => ("q4b_router_b4c2u8", 4, 2),
            _ => ("q4b_router_b8c4u4", 8, 4),
        };
        cmd.dispatch(
            name,
            &[&w.buffer, x, y],
            &[w.k as u32, w.n as u32, rows as u32],
            [w.n.div_ceil(4 * columns), rows.div_ceil(reuse), 1],
            128,
        );
        return;
    }
    assert!(matches!(w.ty, 0 | 8) && w.k.is_multiple_of(32));
    let p = [w.k as u32, w.n as u32, rows as u32, w.ty, 1f32.to_bits()];
    if w.ty == 8 {
        let (name, n, r) = match rows {
            1 => ("linear_q8_r1", 4, 1),
            2..=4 => ("linear_q8_r4", 4, 4),
            5..=8 => ("linear_q8_r8", 4, 8),
            _ => ("q4x_q8_mm", 32, 32),
        };
        cmd.dispatch(
            name,
            &[&w.buffer, x, y],
            &p,
            [w.n.div_ceil(n), rows.div_ceil(r), 1],
            128,
        );
    } else {
        cmd.dispatch(
            "linear",
            &[&w.buffer, x, y],
            &p,
            [w.n.div_ceil(4), rows, 1],
            128,
        );
    }
}

pub(super) struct HyperConnection {
    norm: Weight,
    down: Weight,
    up: Weight,
    inject: Option<Weight>,
}
pub(super) struct Workspace {
    rows: usize,
    pub(super) norm: Buffer,
    pub(super) low: Buffer,
    pub(super) gate: Buffer,
    pub(super) inject: Buffer,
    pub(super) mixed: Buffer,
    /// q4a_hc_norm_down_ks term scratch and arrival counters (KS_ROWS rows).
    pub(super) ks_terms: Buffer,
    pub(super) ks_count: Buffer,
}
/// Rows the split-k HC scratch covers (decode batches).
pub(super) const KS_ROWS: usize = 4;
impl Workspace {
    #[cfg(test)]
    pub(super) fn bytes(rows: usize) -> Result<usize> {
        Self::bytes_for(Geometry::FLASH, rows)
    }

    pub(super) fn bytes_for(g: Geometry, rows: usize) -> Result<usize> {
        if !(1..=affine::MAX_ROWS).contains(&rows) {
            return Err(MetalError::Model(
                "Flash Next residual rows must be 1..=2048".into(),
            ));
        }
        let ks = rows.min(KS_ROWS) * (g.low / 8 + 1);
        Ok(rows * (g.wide() * 2 + g.low + 4 + g.width) * 4 + ks * (g.wide() / 2 + 1) * 4)
    }
    pub(super) fn new(d: &MetalDevice, rows: usize) -> Result<Self> {
        let g = d.qwen_geometry();
        Self::bytes_for(g, rows)?;
        Ok(Self {
            rows,
            norm: d.alloc(rows * g.wide() * 4)?,
            low: d.alloc(rows * g.low * 4)?,
            gate: d.alloc(rows * g.wide() * 4)?,
            inject: d.alloc(rows * 4 * 4)?,
            mixed: d.alloc(rows * g.width * 4)?,
            ks_terms: d.alloc(rows.min(KS_ROWS) * (g.low / 8 + 1) * g.wide() / 2 * 4)?,
            ks_count: {
                let n = rows.min(KS_ROWS) * (g.low / 8 + 1);
                let b = d.alloc(n * 4)?;
                // SAFETY: freshly allocated, no GPU work references it yet.
                unsafe { b.write_u32(&vec![0; n]) };
                b
            },
        })
    }
}
impl HyperConnection {
    pub(super) fn load_mlx(
        d: &MetalDevice,
        s: &mlx::Source,
        prefix: &str,
        inject: bool,
    ) -> Result<Self> {
        let w = |suffix: &str| s.weight(d, &format!("{prefix}.{suffix}"));
        Ok(Self {
            norm: w("hc_norm.weight")?,
            down: w("input_mix_weight_down")?,
            up: w("input_mix_weight_up")?,
            inject: if inject {
                Some(w("block_inject_weight")?)
            } else {
                None
            },
        })
    }
    pub(super) fn load(
        d: &MetalDevice,
        map: &MappedGguf,
        prefix: &str,
        inject: bool,
    ) -> Result<Self> {
        let w = |suffix: &str, dims: &[usize], ty| {
            load_weight(d, map, &format!("{prefix}_{suffix}.weight"), dims, ty)
        };
        Ok(Self {
            norm: w("norm", &[WIDE], 0)?,
            down: w("down", &[WIDE, LOW], 8)?,
            up: w("up", &[LOW, WIDE], 8)?,
            inject: if inject {
                Some(w("inject", &[WIDE, 4], 0)?)
            } else {
                None
            },
        })
    }

    pub(super) fn encode(&self, cmd: &Commands<'_>, h: &Buffer, s: &Workspace, rows: usize) {
        let g = cmd.qwen_geometry();
        assert!(rows > 0 && rows <= s.rows && h.len() >= rows * g.wide() * 4);
        if self.bf16_norm(cmd, rows) {
            cmd.dispatch(
                if cmd.bf16_residual() {
                    "q4b_norm_bf_bh"
                } else {
                    "q4b_norm_bf"
                },
                &[h, &self.norm.buffer, &s.norm],
                &[g.width as u32, 4, EPS.to_bits()],
                [4, rows, 1],
                256,
            );
        } else {
            norm_residual(cmd, h, &self.norm, &s.norm, rows);
        }
        self.encode_normalized(cmd, s, rows);
    }

    /// Prefill sites keep the normalized streams as BF16 rows (the values
    /// are BF16 already): the split-K down projection reads them in place
    /// instead of a q4a_input copy, and the injection walk and the mix read
    /// half the bytes. Producer (encode, normalize_after) and consumer
    /// (encode_normalized) ask with the same rows, so they agree. Per 1024-row
    /// pass: HC 55.3 -> 39.7 ms, q4a_input 17.8 -> 10.3 ms (long-prefill
    /// profile), every result bit unchanged.
    pub(super) fn bf16_norm(&self, cmd: &Commands<'_>, rows: usize) -> bool {
        let g = cmd.qwen_geometry();
        g.qwen4()
            && self.norm.ty == mlx::FOLDED_NORM
            && affine::is_affine(self.down.ty)
            && affine::bf16_input_routes(cmd, &self.down, rows)
            && self
                .inject
                .as_ref()
                .is_some_and(|w| affine::bf16_input_routes(cmd, w, rows))
    }

    /// Decode rows whose MoE fold this site can run inside its combine/norm
    /// (fold_combine_norm): the F32-plane status route of normalize_after.
    pub(super) fn fold_norm_eligible(&self, cmd: &Commands<'_>, rows: usize) -> bool {
        #[cfg(test)]
        let enabled = HC_COMBINE_NORM_FOR_TEST.with(|v| v.get())
            && STATUS_NORM_FOR_TEST.with(|v| v.get())
            && STATUS_NORM_F32_FOR_TEST.with(|v| v.get())
            && FOLD_NORM_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let enabled = true;
        enabled
            && cmd.qwen_geometry().qwen4()
            && cmd.tensor_accelerated()
            && rows <= 8
            && self.norm.ty == mlx::FOLDED_NORM
            && !cmd.bf16_residual()
            && !self.bf16_norm(cmd, rows)
    }

    /// q4b_fold + normalize_after's F32 status route in one launch
    /// (q4b_fold_combine_norm_status): same residual, norm plane, FFN output
    /// and status word bits. The caller checked fold_norm_eligible.
    pub(super) fn fold_combine_norm(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        fold: &FoldInputs<'_>,
        s: &Workspace,
        rows: usize,
        st: &LayerStatus<'_>,
    ) {
        let g = cmd.qwen_geometry();
        assert!(
            self.fold_norm_eligible(cmd, rows)
                && rows <= s.rows
                && h.len() >= rows * g.wide() * 4
                && fold.output.len() >= rows * g.width * 4
        );
        cmd.dispatch(
            "q4b_fold_combine_norm_status",
            &[
                fold.routed,
                fold.weights,
                fold.shared,
                fold.scale,
                fold.output,
                h,
                &s.inject,
                &self.norm.buffer,
                &s.norm,
                st.invalid,
                st.counts.unwrap_or(st.invalid),
                st.bad,
            ],
            &[
                g.width as u32,
                4,
                EPS.to_bits(),
                rows as u32,
                st.counts.is_some() as u32,
            ],
            [4, rows, 1],
            1024,
        );
    }

    /// Consume the previous block's injection before this HC overwrites it.
    /// No deferred residual state escapes the call: both H and norm are written.
    /// With `status`, the BF16 route also runs the closing layer's
    /// q4x_layer_status checks (Some(true)); otherwise the caller still must.
    /// None: nothing was encoded.
    pub(super) fn normalize_after(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        delta: &Buffer,
        s: &Workspace,
        rows: usize,
        status: Option<&LayerStatus<'_>>,
    ) -> Option<bool> {
        let g = cmd.qwen_geometry();
        #[cfg(test)]
        let enabled = HC_COMBINE_NORM_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let enabled = true;
        if !enabled || !cmd.tensor_accelerated() || self.norm.ty != mlx::FOLDED_NORM {
            return None;
        }
        assert!(
            rows > 0
                && rows <= s.rows
                && h.len() >= rows * g.wide() * 4
                && delta.len() >= rows * g.width * 4
        );
        let bf16 = self.bf16_norm(cmd, rows);
        // BF16 residual streams are elected only where every HC site takes
        // the BF16 norm route (forward: the pass's first site decides).
        let residual = cmd.bf16_residual();
        assert!(
            bf16 || !residual,
            "BF16 residual streams need the BF16 HC norm route"
        );
        #[cfg(test)]
        let status = status.filter(|_| STATUS_NORM_FOR_TEST.with(|v| v.get()));
        // F32 norm planes (decode rows) close the layer the same way: one
        // launch fewer per layer.
        #[cfg(test)]
        let f32_status = STATUS_NORM_F32_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let f32_status = true;
        // F32 planes (decode rows) on 1024 threads: four threadgroups a row
        // hide nothing at 256 (4 rows: ~7 -> ~3 us a site).
        #[cfg(test)]
        let wide = !bf16 && WIDE_NORM_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let wide = !bf16;
        let threads = if wide { 1024 } else { 256 };
        if let Some(st) = status.filter(|_| bf16 || f32_status) {
            // One read of H fewer per layer (2048 rows: 175 us).
            cmd.dispatch(
                if residual {
                    "q4b_hc_combine_norm_bf_status_bh"
                } else if bf16 {
                    "q4b_hc_combine_norm_bf_status"
                } else if wide {
                    "q4b_hc_combine_norm_status_wide"
                } else {
                    "q4b_hc_combine_norm_status"
                },
                &[
                    h,
                    delta,
                    &s.inject,
                    &self.norm.buffer,
                    &s.norm,
                    st.invalid,
                    st.counts.unwrap_or(st.invalid),
                    st.bad,
                ],
                &[
                    g.width as u32,
                    4,
                    EPS.to_bits(),
                    rows as u32,
                    st.counts.is_some() as u32,
                ],
                [4, rows, 1],
                threads,
            );
            return Some(true);
        }
        cmd.dispatch(
            if residual {
                "q4b_hc_combine_norm_bf_bh"
            } else if bf16 {
                "q4b_hc_combine_norm_bf"
            } else if wide {
                "q4b_hc_combine_norm_wide"
            } else {
                "q4b_hc_combine_norm"
            },
            &[h, delta, &s.inject, &self.norm.buffer, &s.norm],
            &[g.width as u32, 4, EPS.to_bits()],
            [4, rows, 1],
            threads,
        );
        Some(false)
    }

    /// Single-row decode sites whose residual the producer commits in its
    /// own epilogue (q4b_fold_commit, affine::project_commit): the site is
    /// then q4a_hc_norm_down + q4a_hc_up_mix_vector. Isolated per site:
    /// combine_norm + down 8.2 -> norm_down 6.5 us (qwen4_hc_norm_down_cost);
    /// full step, same-process A/B: 6.67 -> 6.58 ms. Two or more rows lose:
    /// each norm_down threadgroup re-normalizes its row (4 rows: norm_down
    /// 12.0 vs combine_norm + down_o4 11.6 us), and even norm + down_o4 after
    /// the commit epilogues measured +0.1 ms per four-row step.
    pub(super) fn commit_eligible(&self, cmd: &Commands<'_>, rows: usize) -> bool {
        #[cfg(test)]
        if !HC_COMMIT_FOR_TEST.with(|v| v.get()) {
            return false;
        }
        #[cfg(test)]
        let commit_rows = HC_COMMIT_ROWS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let commit_rows = 1;
        let g = cmd.qwen_geometry();
        g.qwen4()
            && !cmd.bf16_residual()
            && cmd.tensor_accelerated()
            && cmd.independent_rows()
            && rows <= commit_rows
            && self.norm.ty == mlx::FOLDED_NORM
            && (self.down.ty, self.down.k, self.down.n) == (affine::A4G64, g.wide(), g.low)
            && (self.up.ty, self.up.k, self.up.n) == (affine::A4G64, g.low, g.wide())
            && self
                .inject
                .as_ref()
                .is_some_and(|w| (w.ty, w.k, w.n) == (affine::A4G64, g.wide(), 4))
    }

    /// The HC site of a committed residual (see commit_eligible): norm and
    /// down/injection in one launch, then the fused up/mix. Same bits as
    /// normalize_after + encode_normalized on the uncommitted residual.
    pub(super) fn encode_committed(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        s: &Workspace,
        rows: usize,
    ) {
        let g = cmd.qwen_geometry();
        assert!(
            self.commit_eligible(cmd, rows) && rows <= s.rows && h.len() >= rows * g.wide() * 4
        );
        #[cfg(test)]
        let columns = HC_NORM_COLUMNS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let columns = 8;
        #[cfg(test)]
        let ksplit = HC_KSPLIT_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let ksplit = true;
        if ksplit && rows <= KS_ROWS {
            cmd.dispatch(
                "q4a_hc_norm_down_ks",
                &[
                    &self.down.buffer,
                    &self.inject.as_ref().expect("checked injection").buffer,
                    h,
                    &self.norm.buffer,
                    &s.norm,
                    &s.low,
                    &s.inject,
                    &s.ks_terms,
                    &s.ks_count,
                ],
                &[EPS.to_bits()],
                [4 * (g.low / 8 + 1), rows, 1],
                256,
            );
            self.encode_up_mix(cmd, s, rows);
            return;
        }
        cmd.dispatch(
            match columns {
                4 => "q4a_hc_norm_down4",
                2 => "q4a_hc_norm_down2",
                _ => "q4a_hc_norm_down",
            },
            &[
                &self.down.buffer,
                &self.inject.as_ref().expect("checked injection").buffer,
                h,
                &self.norm.buffer,
                &s.norm,
                &s.low,
                &s.inject,
            ],
            &[EPS.to_bits()],
            [g.low / columns + 1, rows, 1],
            256,
        );
        self.encode_up_mix(cmd, s, rows);
    }

    fn encode_up_mix(&self, cmd: &Commands<'_>, s: &Workspace, rows: usize) {
        let g = cmd.qwen_geometry();
        #[cfg(test)]
        let multi = HC_UP_ROWS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let multi = true;
        #[cfg(test)]
        let columns = HC_UP_COLUMNS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let columns = 2;
        if multi && (2..=4).contains(&rows) && g.qwen4() {
            cmd.dispatch(
                match columns {
                    2 => "q4a_hc_up_mix_rows_c2",
                    1 => "q4a_hc_up_mix_rows_c1",
                    _ => "q4a_hc_up_mix_rows",
                },
                &[&self.up.buffer, &s.low, &s.norm, &s.gate, &s.mixed],
                &[rows as u32],
                [g.width / 4, 1, 1],
                128 * 4 / columns.clamp(1, 4),
            );
            return;
        }
        #[cfg(test)]
        let early = HC_UP_EARLY_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let early = true;
        cmd.dispatch(
            if early {
                "q4a_hc_up_mix_vector_early"
            } else {
                "q4a_hc_up_mix_vector"
            },
            &[&self.up.buffer, &s.low, &s.norm, &s.gate, &s.mixed],
            &[rows as u32],
            [g.width / 4, rows, 1],
            128,
        );
    }

    pub(super) fn encode_normalized(&self, cmd: &Commands<'_>, s: &Workspace, rows: usize) {
        let g = cmd.qwen_geometry();
        assert!(rows > 0 && rows <= s.rows);
        let mlx = affine::is_affine(self.down.ty);
        if self.bf16_norm(cmd, rows) {
            // Prefill on BF16 norm rows (see bf16_norm): the unfused
            // route below, each consumer reading the BF16 rows in place.
            let inject = self.inject.as_ref().expect("bf16_norm checked injection");
            affine::project_bf16(cmd, &self.down, &s.norm, &s.low, rows);
            cmd.dispatch(
                "q4b_scale_silu",
                &[&s.low],
                &[(rows * g.low) as u32],
                [(rows * g.low).div_ceil(256), 1, 1],
                256,
            );
            if !affine::project_up_mix(cmd, &self.up, &s.low, &s.norm, &s.mixed, rows) {
                project(cmd, &self.up, &s.low, &s.gate, rows);
                cmd.dispatch(
                    "q4b_hc_mix_bf",
                    &[&s.norm, &s.gate, &s.mixed],
                    &[g.width as u32, rows as u32],
                    [(rows * g.width).div_ceil(256), 1, 1],
                    256,
                );
            }
            affine::project_bf16(cmd, inject, &s.norm, &s.inject, rows);
            cmd.dispatch(
                "q4b_injection",
                &[&s.inject],
                &[(rows * 4) as u32],
                [(rows * 4).div_ceil(256), 1, 1],
                256,
            );
            return;
        }
        #[cfg(test)]
        let fused = HC_VECTOR_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let fused = true;
        let affine_type = if g.qwen4() {
            affine::A4G64
        } else {
            affine::A4G32
        };
        let fused = fused
            && cmd.tensor_accelerated()
            && cmd.independent_rows()
            && rows <= 8
            && (self.down.ty, self.down.k, self.down.n) == (affine_type, g.wide(), g.low)
            && self
                .inject
                .as_ref()
                .is_some_and(|w| (w.ty, w.k, w.n) == (affine_type, g.wide(), 4));
        // Two to four decode rows: four HC-down outputs per threadgroup share
        // one activation load (q4a_hc_down_o4, the same per-output lane order
        // and post-op). Isolated: 4 rows 10.9 -> 9.0 us; one row is faster
        // on the one-output schedule (5.3 vs 5.5 us), so it keeps it.
        #[cfg(test)]
        let multi = HC_DOWN_MULTI_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let multi = true;
        #[cfg(test)]
        let down_threads = HC_DOWN_THREADS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let down_threads = 512;
        if fused && multi && g.qwen4() && (2..=4).contains(&rows) {
            cmd.dispatch(
                match down_threads {
                    256 => "q4a_hc_down_o4_t256",
                    512 => "q4a_hc_down_o4_t512",
                    _ => "q4a_hc_down_o4",
                },
                &[
                    &self.down.buffer,
                    &self.inject.as_ref().expect("checked injection").buffer,
                    &s.norm,
                    &s.low,
                    &s.inject,
                ],
                &[rows as u32],
                [g.low / 4 + 1, rows, 1],
                down_threads,
            );
        } else if fused {
            cmd.dispatch(
                if g.qwen4() && rows <= 4 {
                    "q4a_hc_down_cooperative"
                } else {
                    "q4a_hc_down_vector"
                },
                &[
                    &self.down.buffer,
                    &self.inject.as_ref().expect("checked injection").buffer,
                    &s.norm,
                    &s.low,
                    &s.inject,
                ],
                &[rows as u32],
                [if g.qwen4() { g.low + 4 } else { g.low / 8 + 2 }, rows, 1],
                if g.qwen4() {
                    if rows <= 4 { 128 } else { 32 }
                } else {
                    64
                },
            );
        } else if rows > 8 && !mlx {
            // N=320 gives only 10..40 prefill tiles at our serving sizes.
            // Split the long reduction to occupy the GPU. The 32 partial
            // planes fit exactly in the existing gate buffer (lowrank*32=wide),
            // which is dead until the later up projection. Dispatch barriers
            // fence reduction reads before that overwrite; no new allocation.
            const SPLITS: usize = 32;
            debug_assert_eq!(g.low * SPLITS, g.wide());
            cmd.dispatch(
                "q4x_hc_down_split",
                &[&self.down.buffer, &s.norm, &s.gate],
                &[rows as u32, SPLITS as u32],
                [g.low / 32, rows.div_ceil(32), SPLITS],
                128,
            );
            cmd.dispatch(
                "q4x_hc_down_reduce",
                &[&s.gate, &s.low],
                &[rows as u32, SPLITS as u32],
                [(rows * g.low).div_ceil(256), 1, 1],
                256,
            );
        } else {
            project(cmd, &self.down, &s.norm, &s.low, rows);
        }
        if !fused {
            cmd.dispatch(
                if mlx {
                    "q4b_scale_silu"
                } else {
                    "q4x_scale_silu"
                },
                &[&s.low],
                &[(rows * g.low) as u32],
                [(rows * g.low).div_ceil(256), 1, 1],
                256,
            );
        }
        #[cfg(test)]
        let fused_up = HC_UP_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let fused_up = true;
        let fused_up = fused_up
            && cmd.tensor_accelerated()
            && cmd.independent_rows()
            && rows <= 8
            && (self.up.ty, self.up.k, self.up.n) == (affine_type, g.low, g.wide());
        if fused_up {
            self.encode_up_mix(cmd, s, rows);
        } else {
            project(cmd, &self.up, &s.low, &s.gate, rows);
            cmd.dispatch(
                if mlx { "q4b_hc_mix" } else { "q4x_hc_mix" },
                &[&s.norm, &s.gate, &s.mixed],
                &[g.width as u32, rows as u32],
                [(rows * g.width).div_ceil(256), 1, 1],
                256,
            );
        }
        if !fused && let Some(w) = &self.inject {
            if mlx {
                project(cmd, w, &s.norm, &s.inject, rows);
                cmd.dispatch(
                    "q4b_injection",
                    &[&s.inject],
                    &[(rows * 4) as u32],
                    [(rows * 4).div_ceil(256), 1, 1],
                    256,
                );
                return;
            }
            // Four tiny outputs cannot occupy the GPU with one SIMD each.
            // Use a fixed eight-SIMD reduction per output for every batch
            // shape, preserving F32 inputs and deterministic summation.
            // The shape/type is enforced by HyperConnection::load.
            cmd.dispatch(
                "q4x_inject_parallel",
                &[&w.buffer, &s.norm, &s.inject],
                &[rows as u32],
                [4, rows, 1],
                256,
            );
        }
    }

    pub(super) fn combine(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        delta: &Buffer,
        s: &Workspace,
        rows: usize,
    ) {
        let g = cmd.qwen_geometry();
        assert!(
            self.inject.is_some()
                && rows > 0
                && rows <= s.rows
                && h.len() >= rows * g.wide() * 4
                && delta.len() >= rows * g.width * 4
        );
        assert!(
            !cmd.bf16_residual() || affine::is_affine(self.down.ty),
            "BF16 residual streams need the MLX combine"
        );
        cmd.dispatch(
            if cmd.bf16_residual() {
                "q4b_hc_combine_bh"
            } else if affine::is_affine(self.down.ty) {
                "q4b_hc_combine"
            } else {
                "q4x_hc_combine"
            },
            &[h, delta, &s.inject],
            &[g.width as u32, rows as u32],
            [(rows * g.wide()).div_ceil(256), 1, 1],
            256,
        );
    }
}
