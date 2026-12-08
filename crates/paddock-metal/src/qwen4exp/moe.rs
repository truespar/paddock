//! Full native Flash Next FFN: HC mix -> 512/top10 routed + shared experts
//! -> HC scatter. Scratch is reusable across all 48 layers; encoding never
//! allocates, reads routing to the host or submits a command buffer.
use super::geometry::Geometry;
use super::residual::{self, Ahead, HyperConnection, WIDTH, load_weight};
use super::{affine, mlx};
use crate::{
    device::{Buffer, Commands, MetalDevice, MetalError, Result},
    weights::Weight,
};
use paddock_models::mapped::MappedGguf;

const EXPERTS: usize = 512;
const ACTIVE: usize = 10;
const FF: usize = 640;
#[cfg(test)]
thread_local! {
    pub(super) static ROUTER_ROUTE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static BASELINE_EXPERT_TAIL_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static EXPERT_LOADER_FOR_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(2) };
    pub(super) static FUSED_GATE_UP_FOR_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(3) };
    pub(super) static GU_DEPTH2_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static GU_NAX_FOR_TEST: std::cell::Cell<usize> = const { std::cell::Cell::new(64) };
    pub(super) static EXPERT_S16_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static NAX_DOWN_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static GU_GX_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static DIRECT_EXPERT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static BF16_ROUTED_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static SHARED_EXPERT_REUSE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static EXPERT_ROWS64_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static VECTOR_GATE_UP_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static PAIRED_GATE_UP_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static PROMPT_GATE_UP_FOR_TEST: std::cell::Cell<u8> = const { std::cell::Cell::new(4) };
    pub(super) static EXTENDED_ORDER_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// q4a_expert_order4k for joint passes of 2049..=4096 vector entries.
    pub(super) static JOINT_ORDER_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Routed experts below the matrix threshold on the slice walk
    /// (qwen4exp_experts.metal) instead of the ordered vector programs.
    pub(super) static SLICE_EXPERTS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static SHARE_EXPERT_INPUT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static HOIST_EXPERT_INPUT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static PREFETCH_EXPERT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static JOINED_MOE_DECODE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static ROUTER_MATRIX_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

pub(super) struct Weights {
    router: Weight,
    shared_router: Option<Weight>,
    gate: Weight,
    up: Weight,
    down: Weight,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    hc: HyperConnection,
}
impl Weights {
    pub(super) fn load_mlx(d: &MetalDevice, s: &mlx::Source, layer: usize) -> Result<Self> {
        if layer >= s.geometry.layers {
            return Err(MetalError::Model("invalid Flash Next MoE layer".into()));
        }
        let root = format!("{}.layers.{layer}", mlx::ROOT);
        let w = |suffix: &str| s.weight(d, &format!("{root}.mlp.{suffix}"));
        Ok(Self {
            router: w(if s.geometry.qwen4() {
                "gate.weight"
            } else {
                "gate"
            })?,
            shared_router: Some(w("shared_expert_gate")?),
            gate: w("switch_mlp.gate_proj")?,
            up: w("switch_mlp.up_proj")?,
            down: w("switch_mlp.down_proj")?,
            shared_gate: w("shared_expert.gate_proj")?,
            shared_up: w("shared_expert.up_proj")?,
            shared_down: w("shared_expert.down_proj")?,
            hc: HyperConnection::load_mlx(d, s, &format!("{root}.mlp_hyper_connection"), true)?,
        })
    }
    pub(super) fn load(d: &MetalDevice, map: &MappedGguf, layer: usize) -> Result<Self> {
        if layer >= 48 {
            return Err(MetalError::Model("invalid Flash Next MoE layer".into()));
        }
        let w = |name: &str, dims: &[usize], types: &[u32]| {
            let name = format!("blk.{layer}.{name}.weight");
            let (info, bytes) = map
                .tensor_bytes(&name)
                .map_err(|e| MetalError::Model(e.to_string()))?;
            if !types.contains(&info.raw_type)
                || (info.raw_type == 0
                    && !bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|b| f32::from_le_bytes(*b).is_finite()))
            {
                return Err(MetalError::Model(format!("invalid Flash Next MoE {name}")));
            }
            load_weight(d, map, &name, dims, info.raw_type)
        };
        // Byte concatenation only: no cast/requantization or host model math.
        // One F32 projection covers 512 routed logits and the shared gate.
        let mut bytes = Vec::with_capacity((EXPERTS + 1) * WIDTH * 4);
        for (suffix, dims) in [
            ("ffn_gate_inp", vec![WIDTH as u64, EXPERTS as u64]),
            ("ffn_gate_inp_shexp", vec![WIDTH as u64]),
        ] {
            let name = format!("blk.{layer}.{suffix}.weight");
            let (info, raw) = map
                .tensor_bytes(&name)
                .map_err(|e| MetalError::Model(e.to_string()))?;
            if info.raw_type != 0
                || info.dims != dims
                || raw.len() != dims.iter().product::<u64>() as usize * 4
                || !raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|b| f32::from_le_bytes(*b).is_finite())
            {
                return Err(MetalError::Model(format!(
                    "invalid Flash Next router {name}"
                )));
            }
            bytes.extend_from_slice(raw);
        }
        let router = Weight {
            buffer: d.upload(&bytes)?,
            ty: 0,
            k: WIDTH,
            n: EXPERTS + 1,
        };
        let ty = if layer == 2 { 21 } else { 22 };
        Ok(Self {
            router,
            shared_router: None,
            gate: w("ffn_gate_exps", &[WIDTH, FF, EXPERTS], &[ty])?,
            up: w("ffn_up_exps", &[WIDTH, FF, EXPERTS], &[ty])?,
            down: w("ffn_down_exps", &[FF, WIDTH, EXPERTS], &[20])?,
            shared_gate: w("ffn_gate_shexp", &[WIDTH, FF], &[8, 14])?,
            shared_up: w("ffn_up_shexp", &[WIDTH, FF], &[8, 14])?,
            shared_down: w("ffn_down_shexp", &[FF, WIDTH], &[8])?,
            hc: HyperConnection::load(d, map, &format!("blk.{layer}.hc_ffn"), true)?,
        })
    }

    /// Whether this block's HC site can take a committed residual (the
    /// mixer's output projection commits it: affine::project_commit).
    pub(super) fn commit_eligible(&self, cmd: &Commands<'_>, rows: usize) -> bool {
        self.hc.commit_eligible(cmd, rows)
    }

    /// Caller must validate the whole batch before any stateful layer encodes
    /// and check invalid routing after completion before publishing results.
    pub(super) fn prepare_after_mixer(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        delta: &Buffer,
        hc: &residual::Workspace,
        rows: usize,
    ) -> bool {
        self.hc
            .normalize_after(cmd, h, delta, hc, rows, None)
            .is_some()
    }

    /// The FFN block alone (tests; serving runs encode_ffn_site).
    #[cfg(test)]
    pub(super) fn encode_ffn(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        hc: &residual::Workspace,
        s: &Workspace,
        rows: usize,
        normalized: bool,
        next: Option<&residual::HyperConnection>,
    ) -> Result<bool> {
        let ahead = if normalized {
            Ahead::Normalized
        } else {
            Ahead::Raw
        };
        Ok(self.encode_ffn_site(cmd, h, hc, s, rows, ahead, next, None)? == Ahead::Normalized)
    }

    /// The FFN block for an HC site left as `ahead`. With `next` (the next
    /// layer's attention HC), also prepare that site: commit the residual in
    /// the fold epilogue (q4b_fold_commit, which with `status` also runs
    /// q4x_layer_status's checks: QSA counts if any, the bad-flag buffer),
    /// or leave its norm plane (q4b_hc_combine_norm). Returns what it left;
    /// Ahead::Committed means the layer status was checked too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_ffn_site(
        &self,
        cmd: &Commands<'_>,
        h: &Buffer,
        hc: &residual::Workspace,
        s: &Workspace,
        rows: usize,
        ahead: Ahead,
        next: Option<&residual::HyperConnection>,
        status: Option<(Option<&Buffer>, &Buffer)>,
    ) -> Result<Ahead> {
        s.validate(h, rows, true)?;
        s.validate(&hc.mixed, rows, false)?;
        self.hc.encode_ahead(cmd, h, hc, rows, ahead);
        let commit = match (next, status) {
            (Some(n), Some((counts, bad)))
                if self.shared_router.is_some() && n.commit_eligible(cmd, rows) =>
            {
                Some(FoldCommit {
                    h,
                    gain: &hc.inject,
                    counts,
                    bad,
                })
            }
            _ => None,
        };
        // With `status`, this site also closes the layer's status checks:
        // inside the next site's combine/norm where that applies, else as
        // the separate q4x_layer_status over the residual it leaves.
        let status = status.map(|(counts, bad)| residual::LayerStatus {
            invalid: &s.invalid,
            counts,
            bad,
        });
        // Decode rows: the next site's combine/norm can run the fold itself
        // (q4b_fold_combine_norm_status), one launch fewer per layer.
        let fold_next = next
            .zip(status.as_ref())
            .filter(|(n, _)| commit.is_none() && n.fold_norm_eligible(cmd, rows));
        let fold = match (&commit, fold_next) {
            (Some(c), _) => Fold::Commit(c),
            (None, Some(_)) => Fold::Defer,
            (None, None) => Fold::Plain,
        };
        match self.encode_committing(cmd, &hc.mixed, s, rows, fold)? {
            FoldDone::Committed => return Ok(Ahead::Committed),
            FoldDone::Deferred => {
                let (n, st) = fold_next.expect("deferred folds have a next site");
                let inputs = residual::FoldInputs {
                    routed: &s.down,
                    weights: &s.weights,
                    shared: &s.shared_output,
                    scale: &s.shared_scale,
                    output: &s.output,
                };
                n.fold_combine_norm(cmd, h, &inputs, hc, rows, st);
                return Ok(Ahead::Normalized);
            }
            FoldDone::Folded => {}
        }
        // With `next`, also leave the next HC's norm in hc.norm when the
        // fused combine/norm applies; it consumes this injection first.
        let (ahead, checked) = match next
            .and_then(|n| n.normalize_after(cmd, h, &s.output, hc, rows, status.as_ref()))
        {
            Some(checked) => (Ahead::Normalized, checked),
            None => {
                self.hc.combine(cmd, h, &s.output, hc, rows);
                (Ahead::Raw, false)
            }
        };
        if !checked && let Some(status) = &status {
            status.encode(cmd, h, rows);
        }
        Ok(ahead)
    }

    #[cfg(test)]
    pub(super) fn encode(
        &self,
        cmd: &Commands<'_>,
        x: &Buffer,
        s: &Workspace,
        rows: usize,
    ) -> Result<()> {
        self.encode_committing(cmd, x, s, rows, Fold::Plain)
            .map(|_| ())
    }

    /// encode, with the fold optionally committing the residual
    /// (q4b_fold_commit) or left to the next HC site (Fold::Defer); only the
    /// MLX graph has those folds. Returns what the fold did.
    fn encode_committing(
        &self,
        cmd: &Commands<'_>,
        x: &Buffer,
        s: &Workspace,
        rows: usize,
        fold: Fold<'_>,
    ) -> Result<FoldDone> {
        s.validate(x, rows, false)?;
        if let Some(shared_router) = &self.shared_router {
            return Ok(self.encode_mlx(cmd, x, s, rows, shared_router, fold));
        }
        if rows <= 8 {
            residual::project(cmd, &self.router, x, &s.logits, rows);
        } else {
            cmd.dispatch(
                "q4m_router_mm",
                &[&self.router.buffer, x, &s.logits],
                &[rows as u32],
                [513usize.div_ceil(32), rows.div_ceil(32), 1],
                128,
            );
        }
        cmd.dispatch(
            "iq_route512",
            &[&s.logits, &s.ids, &s.weights, &s.shared_scale, &s.invalid],
            &[rows as u32],
            [rows, 1, 1],
            32,
        );
        self.encode_experts(cmd, x, s, rows, rows > 8, false);
        for (w, y) in [
            (&self.shared_gate, &s.shared_gate),
            (&self.shared_up, &s.shared_up),
        ] {
            if w.ty == 14 {
                crate::projection::project(cmd, &[(w, y)], x, rows);
            } else {
                residual::project(cmd, w, x, y, rows);
            }
        }
        cmd.dispatch(
            "q4m_silu",
            &[&s.shared_gate, &s.shared_up, &s.shared_gate],
            &[(rows * FF) as u32],
            [(rows * FF).div_ceil(256), 1, 1],
            256,
        );
        residual::project(
            cmd,
            &self.shared_down,
            &s.shared_gate,
            &s.shared_output,
            rows,
        );
        cmd.dispatch(
            "q4m_fold",
            &[
                &s.down,
                &s.weights,
                &s.shared_output,
                &s.shared_scale,
                &s.invalid,
                &s.output,
            ],
            &[rows as u32],
            [(rows * WIDTH / 4).div_ceil(256), 1, 1],
            256,
        );
        Ok(FoldDone::Folded)
    }

    fn encode_mlx(
        &self,
        cmd: &Commands<'_>,
        x: &Buffer,
        s: &Workspace,
        rows: usize,
        shared_router: &Weight,
        fold: Fold<'_>,
    ) -> FoldDone {
        let g = cmd.qwen_geometry();
        #[cfg(test)]
        let joined = JOINED_MOE_DECODE_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let joined = true;
        let entries = rows * g.active;
        let mut matrix_mask = [0u32; affine::MAX_ROWS.div_ceil(32)];
        if let Some(spans) = cmd.projection_rows() {
            for &(start, count, logical) in spans {
                // Match the checkpoint's sorted RHS matrix contraction at
                // B/E >= 4, anchored to the logical prompt chunk. A neighbour
                // must never switch a decoding row's arithmetic.
                if logical * g.active >= g.experts * 4 {
                    for row in start..start + count {
                        matrix_mask[row / 32] |= 1 << (row % 32);
                    }
                }
            }
        }
        let matrix = matrix_mask.iter().any(|&v| v != 0);
        let vectors = (0..rows).any(|r| matrix_mask[r / 32] & (1 << (r % 32)) == 0);
        #[cfg(test)]
        let route_joined = joined && ROUTER_ROUTE_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let route_joined = joined;
        let routed = route_joined
            && residual::project_router_route(
                cmd,
                &self.router,
                shared_router,
                x,
                &s.logits,
                &s.shared_scale,
                &residual::RouteOutputs {
                    ids: &s.ids,
                    weights: &s.weights,
                    invalid: &s.invalid,
                    count: &s.route_count,
                },
                rows,
            );
        if !routed
            && !(joined
                && residual::project_router_shared(
                    cmd,
                    &self.router,
                    shared_router,
                    x,
                    &s.logits,
                    &s.shared_scale,
                    rows,
                ))
        {
            #[cfg(test)]
            let router_matrix = ROUTER_MATRIX_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let router_matrix = true;
            // The same matrix class takes the prompt router as a sequential-K
            // tensor contraction (q4b_router_mm); every other row keeps the
            // lane walk, which runs first so matrix rows overwrite it.
            let router_matrix = router_matrix
                && matrix
                && cmd.tensor_accelerated()
                && self.router.ty == mlx::BF16_MATRIX
                && self.router.k.is_multiple_of(64)
                && self.router.n.is_multiple_of(64);
            if vectors || !router_matrix {
                residual::project(cmd, &self.router, x, &s.logits, rows);
            }
            if router_matrix {
                let mut p = vec![self.router.k as u32, self.router.n as u32, rows as u32];
                p.extend_from_slice(&matrix_mask[..rows.div_ceil(32)]);
                cmd.dispatch(
                    "q4b_router_mm",
                    &[&self.router.buffer, x, &s.logits],
                    &p,
                    [self.router.n / 64, rows.div_ceil(32), 1],
                    128,
                );
            }
            affine::project(cmd, shared_router, x, &s.shared_scale, rows);
        }
        if !routed {
            cmd.dispatch(
                "q4b_route",
                &[&s.logits, &s.ids, &s.weights, &s.shared_scale, &s.invalid],
                &[rows as u32],
                [rows, 1, 1],
                32,
            );
        }
        #[cfg(test)]
        let vector_gate_up = VECTOR_GATE_UP_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let vector_gate_up = true;
        // Only true singleton contracts may use the fused vector activation.
        // Small physical prefill batches can have a matrix/split-K contract;
        // neither their projections nor mixed decode/prefill may change here.
        let vector_gate_up = vector_gate_up
            && cmd.tensor_accelerated()
            && cmd.independent_rows()
            && !matrix
            && rows <= 8
            && [&self.gate, &self.up, &self.shared_gate, &self.shared_up]
                .iter()
                .enumerate()
                .all(|(i, w)| {
                    w.ty == if g.qwen4() {
                        affine::A4G64
                    } else {
                        affine::A4G32
                    } && w.k == g.width
                        && w.n == if i < 2 { g.experts * g.ff } else { g.ff }
                });
        if matrix {
            cmd.dispatch(
                "moe_align",
                &[&s.ids, &s.lists, &s.counts],
                &[entries as u32],
                [g.experts, 1, 1],
                256,
            );
            cmd.dispatch(
                "iq_tiles512",
                &[&s.counts, &s.tiles],
                &[g.experts as u32],
                [1, 1, 1],
                512,
            );
        }
        #[cfg(test)]
        let extended_order = EXTENDED_ORDER_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let extended_order = true;
        let order = if !matrix
            && ordered_vector_entries(entries, extended_order && cmd.tensor_accelerated())
        {
            cmd.dispatch(
                "q4a_expert_order",
                &[&s.ids, &s.lists],
                &[entries as u32],
                [1, 1, 1],
                256,
            );
            Some(&s.lists)
        } else if !matrix
            && joint_ordered_entries(entries, extended_order && cmd.tensor_accelerated())
            && s.lists.len() >= entries * 4
        {
            // Joint passes of several short prompts (independent rows, every
            // prompt below the matrix threshold): without an order every
            // route entry re-streams its expert (q4a_expertx_o2u1), 4x76-token
            // prompts 274 ms a pass; ordered, the same per-entry arithmetic
            // shares each expert's loads like a single prompt's pass does.
            cmd.dispatch(
                "q4a_expert_order4k",
                &[&s.ids, &s.lists],
                &[entries as u32],
                [1, 1, 1],
                1024,
            );
            Some(&s.lists)
        } else {
            None
        };
        #[cfg(test)]
        let slices = SLICE_EXPERTS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let slices = true;
        // Routed experts below the matrix threshold, prompts and joint
        // passes alike, on the slice walk (qwen4exp_experts.metal): every
        // entry keeps the singleton contract (bits of gate/up/down on
        // q4a_expert4_fast_ordered and mlx_swiglu), each SIMD walking its
        // expert's codes once per step for several columns. Isolated, one
        // 75-row prompt: gate/up 1025 -> 645 us, down 617 -> 408 us a layer.
        // Joint passes beyond the 2048-key order (eight or more entries per
        // expert) walk two entries of one expert at a time: 300 rows, gate/up
        // 2727 -> 2294 us and down 1626 -> 1484 us against one entry.
        let slice_order = order.filter(|_| {
            slices
                && g.qwen4()
                && cmd.tensor_accelerated()
                && !matrix
                && [&self.gate, &self.up]
                    .iter()
                    .all(|w| w.ty == affine::A4G64 && w.k == g.width && w.n == g.experts * g.ff)
                && self.down.ty == affine::A4G64
                && self.down.k == g.ff
                && self.down.n == g.experts * g.width
        });
        let slice_pairs = slice_order.is_some() && entries > 2048;
        if let Some(order) = slice_order.filter(|_| slice_pairs) {
            // Router logits are dead after q4b_route: they hold the list.
            assert!(s.logits.len() >= (1 + 2 * entries) * 4 && g.experts <= 512);
            cmd.dispatch(
                "q4a_expert_segments",
                &[&s.ids, order, &s.logits],
                &[entries as u32, 2],
                [1, 1, 1],
                g.experts,
            );
        }
        let slice_grid = |n: usize, columns: usize| {
            [
                n.div_ceil(4 * columns),
                if slice_pairs {
                    entries.min(g.experts + entries.div_ceil(2))
                } else {
                    entries
                },
                1,
            ]
        };
        #[cfg(test)]
        let prompt_choice = PROMPT_GATE_UP_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let prompt_choice = 4;
        // Unlike the shared expert, routed experts below the matrix threshold
        // retain singleton arithmetic even in a prompt. Fuse only that work.
        // Selection changes loading/scheduling, never a row's contraction.
        let prompt_kernel = order
            .filter(|_| {
                cmd.tensor_accelerated()
                    && !cmd.independent_rows()
                    && !matrix
                    && [&self.gate, &self.up].iter().all(|w| {
                        w.ty == if g.qwen4() {
                            affine::A4G64
                        } else {
                            affine::A4G32
                        } && w.k == g.width
                            && w.n == g.experts * g.ff
                    })
            })
            .and_then(|order| {
                let (name, columns, stripes) = match prompt_choice {
                    0 => return None,
                    1 => ("q4a_expert_gate_up_ordered", 4, 8),
                    2 => ("q4a_expert_gate_up_ordered_pair2", 2, 4),
                    3 => ("q4a_expert_gate_up_ordered_pair4", 4, 4),
                    _ => {
                        let columns = prompt_pair_columns(rows)?;
                        (
                            if columns == 2 {
                                "q4a_expert_gate_up_ordered_pair2"
                            } else {
                                "q4a_expert_gate_up_ordered_pair4"
                            },
                            columns,
                            4,
                        )
                    }
                };
                Some((order, name, columns, stripes))
            });
        // All-matrix prompt passes store the routed down outputs as BF16 for
        // the fold (values unchanged; see q4b_fold_bf). Mixed passes keep F32:
        // their vector rows' singleton kernels write the same plane.
        #[cfg(test)]
        let bf16_routed = matrix && !vectors && BF16_ROUTED_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let bf16_routed = matrix && !vectors;
        // Whether s.logits holds the 64-row tile list of this pass's routes
        // (q4a_expert_tiles_rows): gate/up builds it, the down reuses it.
        let rows64_tiles = std::cell::Cell::new(false);
        // Whether s.act holds BF16 activations [entries, ff] (from
        // q4a_expert_gu_nax64_bf): only the fragment down kernel reads them.
        let act_bf16 = std::cell::Cell::new(false);
        #[cfg(test)]
        let nax_down = NAX_DOWN_FOR_TEST.with(|v| v.get())
            && EXPERT_LOADER_FOR_TEST.with(|v| v.get()) == 2
            && !BASELINE_EXPERT_TAIL_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let nax_down = true;
        // Routed down on SIMD-owned fragments (q4a_expert_nax_body), BF16
        // activations read through the sorted list: no pack/staging pass.
        let nax_down = nax_down
            && matrix
            && !vectors
            && cmd.tensor_accelerated()
            && g.qwen4()
            && g.experts <= 512
            && self.down.k.is_multiple_of(64)
            && (self.down.n / g.experts).is_multiple_of(64)
            && s.logits.len() >= (1 + 2 * (entries.div_ceil(64) + g.experts)) * 4;
        // Returns whether the outputs went to y as BF16 (only when asked,
        // and only from the direct/prefetch tile kernels), and whether x now
        // sits in the projection workspace as staged BF16 rows (q4a_input).
        let project_experts = |w: &Weight,
                               x: &Buffer,
                               y: &Buffer,
                               per_entry: bool,
                               input_ready: bool|
         -> (bool, bool) {
            let mut bf16_out = false;
            let mut staged = false;
            if matrix {
                let n = w.n / g.experts;
                let mut p = [0u32; 5 + affine::MAX_ROWS.div_ceil(32)];
                p[..5].copy_from_slice(&[
                    w.k as u32,
                    n as u32,
                    entries as u32,
                    u32::from(per_entry),
                    g.experts as u32,
                ]);
                p[5..].copy_from_slice(&matrix_mask);
                let tail = cmd.tensor_accelerated();
                #[cfg(test)]
                let tail = tail && !BASELINE_EXPERT_TAIL_FOR_TEST.with(|v| v.get());
                #[cfg(test)]
                let loader = EXPERT_LOADER_FOR_TEST.with(|v| v.get());
                #[cfg(not(test))]
                let loader = 2;
                let input_rows = if per_entry { entries } else { rows };
                // Sorting is elected only for full-width down projections.
                // The 1024-row fixture win did not carry over to real agent
                // prompts. Keep gate/up and narrower batches unchanged.
                // Reuse the existing projection arena; router
                // logits are dead after q4b_route and hold the 512 offsets.
                // Mixed decoding rows retain the vector arithmetic below.
                if per_entry && act_bf16.get() {
                    assert!(nax_down && rows64_tiles.get());
                    bf16_out = bf16_routed;
                    #[cfg(test)]
                    let s16 = EXPERT_S16_FOR_TEST.with(|v| v.get());
                    #[cfg(not(test))]
                    let s16 = true;
                    cmd.dispatch(
                        match (bf16_out, s16) {
                            (true, true) => "q4a_expert_down_s16_bf",
                            (false, true) => "q4a_expert_down_s16",
                            (true, false) => "q4a_expert_down_nax64_bf",
                            (false, false) => "q4a_expert_down_nax64",
                        },
                        &[&w.buffer, x, &s.lists, &s.counts, &s.logits, y],
                        &p,
                        [n / 64, entries.div_ceil(64) + g.experts, 1],
                        128,
                    );
                    return (bf16_out, staged);
                }
                let direct = tail && loader == 2 && per_entry && rows == affine::MAX_ROWS;
                #[cfg(test)]
                let direct = direct && DIRECT_EXPERT_FOR_TEST.with(|v| v.get());
                let direct = cmd
                    .projection_workspace()
                    .filter(|workspace| direct && workspace.len() >= entries * w.k * 2);
                if let Some(sorted) = direct {
                    // Diagnostic only: exact, but the short-agent confirmation
                    // regressed. Production retains the qualified 32-row route.
                    #[cfg(not(test))]
                    let wide = false;
                    #[cfg(test)]
                    let wide = EXPERT_ROWS64_FOR_TEST.with(|v| v.get());
                    // Gate/up have finished using the 32-row schedule. Reuse
                    // its buffer for the down tiles; no extra live allocation.
                    if wide {
                        cmd.dispatch(
                            "q4a_expert_plan64",
                            &[&s.counts, &s.logits, &s.tiles],
                            &[g.experts as u32],
                            [1, 1, 1],
                            g.experts,
                        );
                    } else {
                        cmd.dispatch(
                            "q4a_expert_offsets",
                            &[&s.counts, &s.logits],
                            &[g.experts as u32],
                            [1, 1, 1],
                            g.experts,
                        );
                    }
                    cmd.dispatch(
                        if wide {
                            "q4a_expert_pack64"
                        } else {
                            "q4a_expert_pack"
                        },
                        &[x, &s.lists, &s.counts, &s.tiles, &s.logits, sorted],
                        &p,
                        [w.k.div_ceil(512), Workspace::tiles_for(g, rows), 1],
                        128,
                    );
                    bf16_out = per_entry && bf16_routed && !wide;
                    cmd.dispatch(
                        if wide {
                            "q4a_expert_mm_direct64"
                        } else if bf16_out {
                            "q4a_expert_mm_direct_bf"
                        } else {
                            "q4a_expert_mm_direct"
                        },
                        &[
                            &w.buffer, sorted, &s.lists, &s.counts, &s.tiles, &s.logits, y,
                        ],
                        &p,
                        [n.div_ceil(64), Workspace::tiles_for(g, rows), 1],
                        128,
                    );
                } else {
                    let packed = cmd.projection_workspace().filter(|workspace| {
                        tail && loader == 2
                            && workspace.len() >= input_rows.div_ceil(32) * 32 * w.k * 2
                    });
                    if let Some(packed) = packed.filter(|_| !input_ready) {
                        cmd.dispatch(
                            "q4a_input",
                            &[x, packed],
                            &[w.k as u32, n as u32, input_rows as u32, 0, 0, 0, 0],
                            [(input_rows.div_ceil(32) * 32 * w.k).div_ceil(256), 1, 1],
                            256,
                        );
                        staged = !per_entry;
                    }
                    cmd.dispatch(
                        if packed.is_some() {
                            #[cfg(test)]
                            let hoisted = HOIST_EXPERT_INPUT_FOR_TEST.with(|v| v.get());
                            #[cfg(not(test))]
                            let hoisted = true;
                            // Same tiles and K order, next step's loads
                            // issued before the current matmul. Isolated
                            // gate projection, 1024 rows: 727 -> 647 us
                            // (spread routes), 786 -> 732 (concentrated).
                            #[cfg(test)]
                            let prefetch = PREFETCH_EXPERT_FOR_TEST.with(|v| v.get());
                            #[cfg(not(test))]
                            let prefetch = true;
                            if hoisted && prefetch {
                                bf16_out = per_entry && bf16_routed;
                                if bf16_out {
                                    "q4a_expert_mm_prefetch_bf"
                                } else {
                                    "q4a_expert_mm_prefetch"
                                }
                            } else if hoisted {
                                "q4a_expert_mm_hoisted"
                            } else {
                                "q4a_expert_mm_group32_packed"
                            }
                        } else if tail && loader > 0 {
                            "q4a_expert_mm_group32_pad"
                        } else if tail {
                            "q4a_expert_mm_tail"
                        } else {
                            "q4a_expert_mm_wide"
                        },
                        &[
                            &w.buffer,
                            packed.unwrap_or(x),
                            &s.lists,
                            &s.counts,
                            &s.tiles,
                            y,
                        ],
                        &p,
                        [n.div_ceil(64), Workspace::tiles_for(g, rows), 1],
                        128,
                    );
                }
                if vectors {
                    cmd.dispatch(
                        "q4a_expert_vector_masked",
                        &[&w.buffer, x, &s.ids, y],
                        &p,
                        [n.div_ceil(16), entries, 1],
                        128,
                    );
                }
            } else if let Some(order) = slice_order.filter(|_| per_entry) {
                let n = w.n / g.experts;
                cmd.dispatch(
                    if slice_pairs {
                        "q4a_expert_slice2c8"
                    } else {
                        "q4a_expert_slice1c8"
                    },
                    &[&w.buffer, x, &s.ids, order, &s.logits, y],
                    &[w.k as u32, n as u32, entries as u32, 1],
                    slice_grid(n, 8),
                    128,
                );
            } else {
                affine::experts_ordered(cmd, w, x, &s.ids, y, entries, per_entry, order);
            }
            (bf16_out, staged)
        };
        // Mode 3 (production): q4a_expert_gu_prefetch, the prefetch tile
        // loop for gate and up together with SwiGLU in its epilogue, on
        // all-matrix passes (vector rows keep the separate projections).
        // Same bits as gate + up + mlx_swiglu. Modes 1/2: older test-only
        // fusions.
        #[cfg(test)]
        let fused = match FUSED_GATE_UP_FOR_TEST.with(|v| v.get()) {
            3 if EXPERT_LOADER_FOR_TEST.with(|v| v.get()) != 2
                || BASELINE_EXPERT_TAIL_FOR_TEST.with(|v| v.get())
                || !PREFETCH_EXPERT_FOR_TEST.with(|v| v.get())
                || !HOIST_EXPERT_INPUT_FOR_TEST.with(|v| v.get()) =>
            {
                0
            }
            f => f,
        };
        #[cfg(not(test))]
        let fused = 3;
        // Qwen4 only: the Flash Next geometry keeps its qualified route.
        let fused = if fused == 3
            && (vectors || !g.qwen4() || (self.gate.k, self.gate.n) != (self.up.k, self.up.n))
        {
            0
        } else {
            fused
        };
        let mut staged_x = false;
        let packed = cmd.projection_workspace().filter(|workspace| {
            fused > 0
                && matrix
                && cmd.tensor_accelerated()
                && workspace.len() >= rows.next_multiple_of(32) * self.gate.k * 2
        });
        let mut shared_done = false;
        if vector_gate_up {
            // The enclosing election proves M5, independent singleton rows,
            // at most eight requests and the exact affine-4/group-32 shapes.
            // Equal expert IDs share loads, never reductions or output slots.
            #[cfg(test)]
            let paired = PAIRED_GATE_UP_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let paired = true;
            // gate_up_x: the pair kernel's arithmetic and pairing, one
            // column per SIMD with four steps' loads in flight
            let kernel = if paired {
                "q4a_gate_up_x_c1u1"
            } else {
                "q4a_expert_gate_up_vector"
            };
            cmd.dispatch(
                kernel,
                &[
                    &self.gate.buffer,
                    &self.up.buffer,
                    &self.shared_gate.buffer,
                    &self.shared_up.buffer,
                    x,
                    &s.ids,
                    &s.act,
                    &s.shared_gate,
                ],
                &[g.width as u32, g.ff as u32, rows as u32, g.experts as u32],
                [
                    g.ff.div_ceil(if paired { 4 } else { 8 }),
                    rows * (g.active + 1),
                    1,
                ],
                if paired { 128 } else { 64 },
            );
        } else if let Some(order) = slice_order {
            cmd.dispatch(
                if slice_pairs {
                    "q4a_expert_gu_slice2c4"
                } else {
                    "q4a_expert_gu_slice1c4"
                },
                &[
                    &self.gate.buffer,
                    &self.up.buffer,
                    x,
                    &s.ids,
                    order,
                    &s.logits,
                    &s.act,
                ],
                &[g.width as u32, g.ff as u32, entries as u32, 0],
                slice_grid(g.ff, 4),
                128,
            );
        } else if let Some((order, name, columns, stripes)) = prompt_kernel {
            cmd.dispatch(
                name,
                &[
                    &self.gate.buffer,
                    &self.up.buffer,
                    &self.shared_gate.buffer,
                    &self.shared_up.buffer,
                    x,
                    &s.ids,
                    &s.act,
                    &s.shared_gate,
                    order,
                ],
                &[g.width as u32, g.ff as u32, rows as u32, g.experts as u32],
                [g.ff.div_ceil(2 * columns) * stripes, entries.div_ceil(8), 1],
                64,
            );
        } else if let Some(packed) = packed {
            let mut p = [0u32; 5 + affine::MAX_ROWS.div_ceil(32)];
            p[..5].copy_from_slice(&[
                self.gate.k as u32,
                g.ff as u32,
                entries as u32,
                0,
                g.experts as u32,
            ]);
            p[5..].copy_from_slice(&matrix_mask);
            cmd.dispatch(
                "q4a_input",
                &[x, packed],
                &[self.gate.k as u32, g.ff as u32, rows as u32, 0, 0, 0, 0],
                [
                    (rows.next_multiple_of(32) * self.gate.k).div_ceil(256),
                    1,
                    1,
                ],
                256,
            );
            staged_x = true;
            // q4a_expert_gu_nax64: SIMD-owned fragments, 64-row tiles,
            // activations read through the sorted list, double-buffered
            // weights. Same bits as the prefetch kernel; 2048-row pass,
            // per layer 2271 -> 1814 us (96 and 128-row tiles: slower
            // end to end, 4047-token chat prefill 1.088 -> 1.046 s).
            #[cfg(test)]
            let nax = GU_NAX_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let nax = 64usize;
            if fused == 3 && nax > 0 && self.gate.k.is_multiple_of(64) && g.ff.is_multiple_of(32) {
                // BM-row tiles in the router-logit buffer: dead from
                // q4b_route until the down projection's offsets.
                assert!(
                    g.experts <= 512
                        && s.logits.len() >= (1 + 2 * (entries.div_ceil(nax) + g.experts)) * 4
                );
                cmd.dispatch(
                    "q4a_expert_tiles_rows",
                    &[&s.counts, &s.logits],
                    &[g.experts as u32, nax as u32],
                    [1, 1, 1],
                    g.experts.next_multiple_of(32),
                );
                rows64_tiles.set(nax == 64);
                // Down will read the activations on fragments: write BF16.
                let bf16_act = nax == 64 && nax_down;
                act_bf16.set(bf16_act);
                #[cfg(test)]
                let gx = GU_GX_FOR_TEST.with(|v| v.get()) && bf16_act;
                #[cfg(not(test))]
                let gx = false;
                let tiles_y = entries.div_ceil(nax) + g.experts;
                // q4a_expert_gu_s16_bf: the same tiles and bits on the
                // pipelined 16-row schedule (see q4a_mm4_nax_s16).
                #[cfg(test)]
                let s16 = EXPERT_S16_FOR_TEST.with(|v| v.get());
                #[cfg(not(test))]
                let s16 = true;
                cmd.dispatch(
                    match nax {
                        64 if gx => "q4a_expert_gu_nax64_bf_gx",
                        64 if bf16_act && s16 => "q4a_expert_gu_s16_bf",
                        64 if bf16_act => "q4a_expert_gu_nax64_bf",
                        64 => "q4a_expert_gu_nax64",
                        96 => "q4a_expert_gu_nax96",
                        128 => "q4a_expert_gu_nax128",
                        _ => unreachable!(),
                    },
                    &[
                        &self.gate.buffer,
                        &self.up.buffer,
                        packed,
                        &s.lists,
                        &s.counts,
                        &s.logits,
                        &s.act,
                    ],
                    &p,
                    if gx {
                        [32, tiles_y.div_ceil(32) * (g.ff / 32), 1]
                    } else {
                        [g.ff / 32, tiles_y, 1]
                    },
                    nax * 2,
                );
            } else if fused == 3 {
                #[cfg(test)]
                let deep = GU_DEPTH2_FOR_TEST.with(|v| v.get());
                #[cfg(not(test))]
                let deep = false;
                cmd.dispatch(
                    if deep && self.gate.k.is_multiple_of(128) {
                        "q4a_expert_gu_prefetch2"
                    } else {
                        "q4a_expert_gu_prefetch"
                    },
                    &[
                        &self.gate.buffer,
                        &self.up.buffer,
                        packed,
                        &s.lists,
                        &s.counts,
                        &s.tiles,
                        &s.act,
                    ],
                    &p,
                    [g.ff.div_ceil(64), Workspace::tiles_for(g, rows), 1],
                    128,
                );
            } else if fused == 2 {
                cmd.dispatch(
                    "q4a_expert_gate_up_dispatch",
                    &[
                        &self.gate.buffer,
                        &self.up.buffer,
                        packed,
                        &s.lists,
                        &s.counts,
                        &s.tiles,
                        &s.act,
                        &s.down,
                    ],
                    &p,
                    [g.ff.div_ceil(64), Workspace::tiles_for(g, rows), 2],
                    128,
                );
            } else {
                cmd.dispatch(
                    "q4a_expert_gate_up_packed",
                    &[
                        &self.gate.buffer,
                        &self.up.buffer,
                        packed,
                        &s.lists,
                        &s.counts,
                        &s.tiles,
                        &s.act,
                    ],
                    &p,
                    [g.ff.div_ceil(64), Workspace::tiles_for(g, rows), 1],
                    128,
                );
            }
            if vectors {
                for (w, y) in [(&self.gate, &s.act), (&self.up, &s.down)] {
                    cmd.dispatch(
                        "q4a_expert_vector_masked",
                        &[&w.buffer, x, &s.ids, y],
                        &p,
                        [g.ff.div_ceil(16), entries, 1],
                        128,
                    );
                }
                if fused == 1 {
                    cmd.dispatch(
                        "q4a_expert_swiglu_masked",
                        &[&s.act, &s.down],
                        &p,
                        [(entries * g.ff).div_ceil(256), 1, 1],
                        256,
                    );
                }
            }
            if fused == 2 {
                cmd.dispatch(
                    "mlx_swiglu",
                    &[&s.act, &s.down],
                    &[(entries * g.ff) as u32],
                    [(entries * g.ff).div_ceil(256), 1, 1],
                    256,
                );
            }
        } else {
            let (_, staged) = project_experts(&self.gate, x, &s.act, false, false);
            staged_x = staged;
            // The down-output allocation is dead until gate/up activation is
            // complete, and is larger than the routed up plane. Reuse its prefix.
            // These adjacent projections share the same immutable source and
            // arena; gate only reads the packed input. No dispatch in between
            // overwrites it. A different K or an unavailable arena still takes
            // the existing conversion/fallback. This is not projection fusion:
            // tile selection, contractions and BF16 boundaries stay identical.
            let shared_input = self.gate.k == self.up.k;
            #[cfg(test)]
            let shared_input = shared_input && SHARE_EXPERT_INPUT_FOR_TEST.with(|v| v.get());
            let _ = project_experts(&self.up, x, &s.down, false, shared_input);
            cmd.dispatch(
                "mlx_swiglu",
                &[&s.act, &s.down],
                &[(entries * g.ff) as u32],
                [(entries * g.ff).div_ceil(256), 1, 1],
                256,
            );
        }
        // The shared expert's gate/up read the same x: run them while the
        // routed gate/up's staged rows are still in the workspace (the
        // routed down restages it with its own input), instead of staging x
        // twice more. Independent work, unchanged arithmetic.
        #[cfg(test)]
        let staged_x = staged_x && SHARED_EXPERT_REUSE_FOR_TEST.with(|v| v.get());
        if staged_x && !vector_gate_up {
            affine::project_pair_prestaged(
                cmd,
                [
                    (&self.shared_gate, &s.shared_gate),
                    (&self.shared_up, &s.shared_up),
                ],
                x,
                rows,
            );
            cmd.dispatch(
                "mlx_swiglu",
                &[&s.shared_gate, &s.shared_up],
                &[(rows * g.ff) as u32],
                [(rows * g.ff).div_ceil(256), 1, 1],
                256,
            );
            shared_done = true;
        }
        // Decode: one launch for the routed and the shared down projection.
        let joined_down = joined
            && vector_gate_up
            && order.is_none()
            && affine::experts_with_shared(
                cmd,
                &self.down,
                &s.act,
                &s.ids,
                &s.down,
                entries,
                (&self.shared_down, &s.shared_gate, &s.shared_output),
                rows,
            );
        let routed_bf16 =
            !joined_down && project_experts(&self.down, &s.act, &s.down, true, false).0;
        if !vector_gate_up && !shared_done {
            affine::project(cmd, &self.shared_gate, x, &s.shared_gate, rows);
            affine::project(cmd, &self.shared_up, x, &s.shared_up, rows);
            cmd.dispatch(
                "mlx_swiglu",
                &[&s.shared_gate, &s.shared_up],
                &[(rows * g.ff) as u32],
                [(rows * g.ff).div_ceil(256), 1, 1],
                256,
            );
        }
        if !joined_down {
            affine::project(
                cmd,
                &self.shared_down,
                &s.shared_gate,
                &s.shared_output,
                rows,
            );
        }
        if let Fold::Defer = fold
            && !routed_bf16
        {
            // The next HC site folds while it combines (residual::
            // HyperConnection::fold_combine_norm).
            return FoldDone::Deferred;
        }
        if let Fold::Commit(c) = fold {
            assert!(!routed_bf16, "committing folds read F32 routed outputs");
            let qsa = c.counts.is_some();
            cmd.dispatch(
                "q4b_fold_commit",
                &[
                    &s.down,
                    &s.weights,
                    &s.shared_output,
                    &s.shared_scale,
                    &s.output,
                    c.h,
                    c.gain,
                    &s.invalid,
                    c.counts.unwrap_or(&s.invalid),
                    c.bad,
                ],
                &[rows as u32, qsa as u32],
                [(rows * g.width).div_ceil(256), 1, 1],
                256,
            );
            return FoldDone::Committed;
        }
        cmd.dispatch(
            if routed_bf16 {
                "q4b_fold_bf"
            } else {
                "q4b_fold"
            },
            &[
                &s.down,
                &s.weights,
                &s.shared_output,
                &s.shared_scale,
                &s.output,
            ],
            &[rows as u32],
            [(rows * g.width).div_ceil(256), 1, 1],
            256,
        );
        FoldDone::Folded
    }

    // Internal test seam compares sparse SIMD / TensorOps / adaptive routes
    // on identical weights and activations. There is no serving env switch.
    fn encode_experts(
        &self,
        cmd: &Commands<'_>,
        x: &Buffer,
        s: &Workspace,
        rows: usize,
        grouped: bool,
        force_tensor: bool,
    ) {
        let entries = rows * ACTIVE;
        let p = [
            FF as u32,
            WIDTH as u32,
            entries as u32,
            1,
            EXPERTS as u32,
            u32::from(force_tensor),
        ];
        if grouped {
            cmd.dispatch(
                "moe_align",
                &[&s.ids, &s.lists, &s.counts],
                &[entries as u32],
                [EXPERTS, 1, 1],
                256,
            );
            cmd.dispatch(
                "iq_tiles512",
                &[&s.counts, &s.tiles],
                &[EXPERTS as u32],
                [1, 1, 1],
                512,
            );
            cmd.dispatch(
                if self.gate.ty == 21 {
                    "q4m_gu_mm21"
                } else {
                    "q4m_gu_mm22"
                },
                &[
                    &self.gate.buffer,
                    &self.up.buffer,
                    x,
                    &s.lists,
                    &s.counts,
                    &s.tiles,
                    &s.act,
                ],
                &[rows as u32, u32::from(force_tensor)],
                [FF / 32, Workspace::tiles(rows), 1],
                128,
            );
            cmd.dispatch(
                "q4m_down_grouped",
                &[
                    &self.down.buffer,
                    &s.act,
                    &s.lists,
                    &s.counts,
                    &s.tiles,
                    &s.down,
                ],
                &p,
                [WIDTH / 32, Workspace::tiles(rows), 1],
                128,
            );
        } else {
            cmd.dispatch(
                if self.gate.ty == 21 {
                    "q4m_gu_mv21"
                } else {
                    "q4m_gu_mv22"
                },
                &[&self.gate.buffer, &self.up.buffer, x, &s.ids, &s.act],
                &[rows as u32],
                [FF / 4, entries, 1],
                128,
            );
            cmd.dispatch(
                "iq_expert_mv20",
                &[&self.down.buffer, &s.act, &s.ids, &s.down],
                &p[..5],
                [WIDTH / 4, entries, 1],
                128,
            );
        }
    }
}

// M5 full-model qualification: preserve the earlier route for very small
// launches and for larger prompts whose existing pair route already reuses
// weights. No data-dependent or expert-occupancy numerical dispatch.
fn prompt_pair_columns(rows: usize) -> Option<usize> {
    match rows {
        7..=32 => Some(2),
        33..=96 => Some(4),
        _ => None,
    }
}

// The existing sorting network has 2048 keys. Extending its election does
// not enlarge scratch or change top-k/reduction order. Extended election is
// M5-only; 129..=204 vector rows reuse the already allocated network.
fn ordered_vector_entries(entries: usize, extended: bool) -> bool {
    (64..=if extended { 2048 } else { 1280 }).contains(&entries)
}

// The 4096-key network (q4a_expert_order4k) beyond the 2048-key one: up to
// 512 vector rows of top-8. M5 only, like the extended 2048 election.
fn joint_ordered_entries(entries: usize, extended: bool) -> bool {
    #[cfg(test)]
    if !JOINT_ORDER_FOR_TEST.with(|v| v.get()) {
        return false;
    }
    extended && (2049..=4096).contains(&entries)
}

#[test]
fn vector_order_election_respects_network_bound() {
    for entries in 0..=affine::MAX_ROWS * ACTIVE {
        assert_eq!(
            ordered_vector_entries(entries, false),
            (64..=1280).contains(&entries)
        );
        assert_eq!(
            ordered_vector_entries(entries, true),
            (64..=2048).contains(&entries)
        );
    }
}

#[test]
fn prompt_pair_election_is_bounded() {
    for rows in 0..=affine::MAX_ROWS {
        let expected = if (7..=32).contains(&rows) {
            Some(2)
        } else if (33..=96).contains(&rows) {
            Some(4)
        } else {
            None
        };
        assert_eq!(prompt_pair_columns(rows), expected);
    }
}

/// How the MLX MoE block ends: its own fold, the committing fold, or no
/// fold - the next HC site folds while it combines.
#[derive(Clone, Copy)]
enum Fold<'a> {
    Plain,
    Commit(&'a FoldCommit<'a>),
    Defer,
}

/// What the block's fold did (encode_committing).
#[derive(Clone, Copy, PartialEq, Eq)]
enum FoldDone {
    Folded,
    Committed,
    Deferred,
}

/// The FFN residual commit and layer status q4b_fold_commit carries.
pub(super) struct FoldCommit<'a> {
    h: &'a Buffer,
    gain: &'a Buffer,
    /// QSA layers' selection counts (q4x_layer_status's flag 2).
    counts: Option<&'a Buffer>,
    bad: &'a Buffer,
}

pub(super) struct Workspace {
    geometry: Geometry,
    capacity: usize,
    pub(super) logits: Buffer,
    pub(super) ids: Buffer,
    pub(super) weights: Buffer,
    pub(super) shared_scale: Buffer,
    pub(super) invalid: Buffer,
    lists: Buffer,
    counts: Buffer,
    tiles: Buffer,
    act: Buffer,
    pub(super) down: Buffer,
    shared_gate: Buffer,
    shared_up: Buffer,
    pub(super) shared_output: Buffer,
    pub(super) output: Buffer,
    /// q4b_router_route_*'s arrival counter (zero between launches).
    route_count: Buffer,
}
impl Workspace {
    fn tiles(rows: usize) -> usize {
        Self::tiles_for(Geometry::FLASH, rows)
    }

    pub(super) fn tiles_for(g: Geometry, rows: usize) -> usize {
        (rows * g.active).div_ceil(32) + g.experts
    }
    #[cfg(test)]
    pub(super) fn bytes(rows: usize) -> Result<usize> {
        Self::bytes_for(Geometry::FLASH, rows)
    }

    pub(super) fn bytes_for(g: Geometry, rows: usize) -> Result<usize> {
        if !(1..=affine::MAX_ROWS).contains(&rows) {
            return Err(MetalError::Model(
                "Flash Next MoE rows must be 1..=2048".into(),
            ));
        }
        Ok(4 * (rows
            * ((g.experts + 1)
                + 2 * g.active
                + 2
                + g.experts * g.active
                + g.active * (g.ff + g.width)
                + 2 * g.ff
                + 2 * g.width)
            + g.experts
            + 2
            + 2 * Self::tiles_for(g, rows)))
    }
    pub(super) fn new(d: &MetalDevice, rows: usize) -> Result<Self> {
        let g = d.qwen_geometry();
        Self::bytes_for(g, rows)?;
        let b = |n| d.alloc(n * 4);
        Ok(Self {
            geometry: g,
            capacity: rows,
            logits: b(rows * (g.experts + 1))?,
            ids: b(rows * g.active)?,
            weights: b(rows * g.active)?,
            shared_scale: b(rows)?,
            invalid: b(rows)?,
            lists: b(g.experts * rows * g.active)?,
            counts: b(g.experts)?,
            tiles: b(1 + 2 * Self::tiles_for(g, rows))?,
            act: b(rows * g.active * g.ff)?,
            down: b(rows * g.active * g.width)?,
            shared_gate: b(rows * g.ff)?,
            shared_up: b(rows * g.ff)?,
            shared_output: b(rows * g.width)?,
            output: b(rows * g.width)?,
            route_count: {
                let c = b(1)?;
                // SAFETY: freshly allocated, no GPU work references it yet.
                unsafe { c.write_u32(&[0]) };
                c
            },
        })
    }
    fn validate(&self, x: &Buffer, rows: usize, hyper: bool) -> Result<()> {
        let g = self.geometry;
        if rows == 0
            || rows > self.capacity
            || x.len() < rows * g.width * 4 * if hyper { 4 } else { 1 }
        {
            return Err(MetalError::Model(
                "Flash Next MoE invalid rows/input buffer".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
