//! Flash Next's affine storage. This is deliberately separate from the
//! qualified dense-Qwen group-64 kernels: changing that arithmetic would
//! invalidate an unrelated model's parity gate. No host dequantization.
use crate::{
    device::{Buffer, Commands, MetalDevice, MetalError, Result},
    weights::Weight,
};
use paddock_models::safetensors::{ShardedSafetensors, StDtype};

pub(super) const A4G32: u32 = 0x101;
pub(super) const A8G64: u32 = 0x102;
pub(super) const A4G64: u32 = 0x104;
#[cfg(test)]
thread_local! {
    pub(super) static SEPARATE_SPANS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static VECTOR_SET_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static FMA_ROWS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Three- and four-row decode projections on the slice walk (slice_rows).
    pub(super) static SLICE_ROWS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// project_head's prepared four-row route (q4a_mvx_prep + q4a_mvx_p4c2f).
    pub(super) static HEAD_PREP_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static SHAPE_ONLY_SPANS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static INLINE_INPUT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static PLAIN_DENSE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static PLAIN_SPLIT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static PADDED_TILES_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static TILE_REUSE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static STAGED_ROUTER_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static SHARED_INPUT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static SMALL_STAGED_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static JOINED_INPUT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static JOINED_SLAB_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static JOINED_ROW_GROUP_FOR_TEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(super) static PACKED_WIDE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static ROW_REUSE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static BF16_INPUT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Reuse unpacked weights without starving small projections of independent
/// threadgroups. Physical rows select reuse, never the contraction arithmetic:
/// the caller must first elect the wide contract from the logical prompt.
pub(super) fn wide_row_group(rows: usize, columns: usize) -> usize {
    let groups = columns.div_ceil(8);
    if (rows / 4) * groups >= 128 {
        4
    } else if (rows / 2) * groups >= 128 {
        2
    } else {
        1
    }
}

/// Valid only within an explicit group of projections of the same immutable
/// input. The arena's prefix contains BF16 rows; slab weights and staged
/// split-K partials live strictly after it. A fallback that can overwrite the
/// prefix invalidates this record. No buffer-address cache survives a call.
#[derive(Default)]
struct InputReuse {
    enabled: bool,
    staged: std::cell::Cell<Option<[u32; 3]>>,
    /// The input rows are already BF16 (row stride K): routes read them in
    /// place and nothing is staged. Only the routes bf16_input_routes
    /// admits may see such an input.
    bf16: bool,
}

impl InputReuse {
    fn stage(&self, cmd: &Commands<'_>, x: &Buffer, scratch: &Buffer, p: &[u32]) {
        if self.bf16 {
            return;
        }
        let key = [p[0], p[2], p[6]]; // K, physical rows, source-row offset
        if self.enabled && self.staged.replace(Some(key)) == Some(key) {
            return;
        }
        cmd.dispatch(
            "q4a_input",
            &[x, scratch],
            p,
            [
                (p[2] as usize)
                    .next_multiple_of(32)
                    .saturating_mul(p[0] as usize)
                    .div_ceil(256),
                1,
                1,
            ],
            256,
        );
    }
}

/// Multi-row decode GEMVs (2..4 rows) on q4a_mvx_shared<2,2,false,true>:
/// each column's codes are converted once for both rows of a SIMD, and each
/// sub-dot's later products are added by fma. Every row keeps its singleton
/// arithmetic bit for bit (BF16 activations make every product exact; see
/// the note in qwen4exp_decode.metal). rows=4, k=2048: n=8192 47.5 -> 38.4
/// us, n=4096 29.0 -> 22.0, k=4096 n=2048 27.0 -> 22.9
/// (qwen4_matvec_schedules_cost).
fn fma_rows() -> bool {
    #[cfg(test)]
    return FMA_ROWS_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    true
}

/// HC residual commit carried by a decode output projection's epilogue
/// (q4a_mvx_o1u4_commit): with every output y[c],
/// stream s of the row's residual h gains bf(y[c]*gain[s]) - q4b_hc_combine's
/// arithmetic without its launch. The next HC site then normalizes the
/// committed residual (residual::HyperConnection::encode_committed).
pub(super) struct Commit<'a> {
    pub(super) h: &'a Buffer,
    pub(super) gain: &'a Buffer,
}

/// Project and commit when the projection takes the single-row decode
/// vector route (A4G64, K a multiple of 512 up to 4096, N the Qwen4 model
/// width): the projection arithmetic is q4a_mvx_o1u4's. False: nothing was
/// encoded. (Multi-row sites keep the separate combine; see
/// residual::HyperConnection::commit_eligible.)
pub(super) fn project_commit(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    y: &Buffer,
    rows: usize,
    commit: &Commit<'_>,
) -> bool {
    let g = cmd.qwen_geometry();
    if !g.qwen4()
        || rows != 1
        || !cmd.independent_rows()
        || !cmd.tensor_accelerated()
        || w.ty != A4G64
        || !w.k.is_multiple_of(512)
        || w.k > 4096
        || w.n != g.width
        || x.len() < rows * w.k * 4
        || y.len() < rows * w.n * 4
        || commit.h.len() < rows * g.wide() * 4
        || commit.gain.len() < rows * 4 * 4
    {
        return false;
    }
    cmd.dispatch(
        "q4a_mvx_o1u4_commit",
        &[&w.buffer, x, y, commit.h, commit.gain],
        &[w.k as u32, w.n as u32, 1, 4, 64, 1, 0],
        [w.n.div_ceil(4), 1, 1],
        128,
    );
    true
}

/// Share preparation, never arithmetic: every weight still elects its own
/// coalesced spans, split-K count, quantization format and original kernel.
/// Decode projections of one input in one q4a_mvx_set launch, when every
/// plane would otherwise take q4a_mvx_o1u4 (one row) or q4a_mvx_r{2,4}c1
/// (2..4 rows): A4G64, independent rows, K a multiple of 512, N >= 512 and a
/// multiple of 8, and not project()'s half-group route (K >= 8192, N <= 512).
/// The per-output arithmetic is those kernels'. False: nothing was encoded.
pub(super) fn project_vector_set(
    cmd: &Commands<'_>,
    weights: &[(&Weight, &Buffer)],
    x: &Buffer,
    rows: usize,
) -> bool {
    #[cfg(test)]
    if !VECTOR_SET_FOR_TEST.with(|v| v.get())
        || std::env::var_os("PADDOCK_FLASH_NEXT_MLX_MV_AUDIT").is_some()
    {
        return false;
    }
    let Some(&(first, _)) = weights.first() else {
        return false;
    };
    let k = first.k;
    if !(2..=4).contains(&weights.len())
        || !(1..=4).contains(&rows)
        || !cmd.independent_rows()
        || !cmd.tensor_accelerated()
        || !k.is_multiple_of(512)
        || x.len() < rows * k * 4
        || weights.iter().any(|&(w, y)| {
            w.ty != A4G64
                || w.k != k
                || w.n < 512
                || !w.n.is_multiple_of(8)
                || (w.k >= 8192 && w.n <= 512)
                || y.len() < rows * w.n * 4
        })
    {
        return false;
    }
    let shared = rows >= 2 && fma_rows();
    let reuse = match rows {
        1 => 1,
        2 | 3 => 2,
        _ if shared => 2,
        _ => 4,
    };
    let mut buffers = [&weights[0].0.buffer; 4]
        .into_iter()
        .chain(std::iter::once(x))
        .chain([weights[0].1; 4])
        .collect::<Vec<_>>();
    let mut p = [k as u32, 0, 0, 0, 0, rows as u32];
    for (i, &(w, y)) in weights.iter().enumerate() {
        buffers[i] = &w.buffer;
        buffers[5 + i] = y;
        p[1 + i] = w.n as u32;
    }
    let columns: usize = weights.iter().map(|w| w.0.n).sum();
    // Three and four rows: the slice walk (q4a_mvx_set_v2), same per-row
    // arithmetic. See slice_rows().
    let slice = shared && slice_rows(rows);
    cmd.dispatch(
        match reuse {
            _ if slice => "q4a_mvx_set_v2",
            _ if shared => "q4a_mvx_set_s2",
            1 => "q4a_mvx_set_r1",
            2 => "q4a_mvx_set_r2",
            _ => "q4a_mvx_set_r4",
        },
        &buffers,
        &p,
        [
            columns.div_ceil(if slice {
                16
            } else if shared {
                8
            } else {
                4
            }),
            rows.div_ceil(reuse),
            1,
        ],
        128,
    );
    true
}

/// Decode rows that take the slice walk (q4a_mvx_slice_rows<2,4>: each
/// step's four columns' codes load once and every 4-value activation slice
/// is applied to all of them) instead of q4a_mvx_shared<2,2>, which reloads
/// and re-prepares the rows' activations for every column pair. Same
/// singleton arithmetic per row (qwen4_rows_kernels_are_exact). Isolated,
/// cold weights, four rows: K2048 N12288 54.4 -> 47.8 us, K4096 N2048
/// 22.9 -> 20.2, K2048 N8192 38.5 -> 33.8; three rows tie and two rows
/// tie or lose, so they keep the pair schedule.
fn slice_rows(rows: usize) -> bool {
    #[cfg(test)]
    if !SLICE_ROWS_FOR_TEST.with(|v| v.get()) {
        return false;
    }
    rows >= 3
}

pub(super) fn project_group(
    cmd: &Commands<'_>,
    weights: &[(&Weight, &Buffer)],
    x: &Buffer,
    rows: usize,
) {
    if project_vector_set(cmd, weights, x, rows) {
        return;
    }
    #[cfg(test)]
    let enabled = SHARED_INPUT_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let enabled = false; // exact, but no repeatable full-model performance win yet
    let input = InputReuse {
        enabled,
        ..Default::default()
    };
    let joined = project_input_pair(cmd, weights, x, rows);
    for &(w, y) in &weights[if joined { 2 } else { 0 }..] {
        project_reusing(cmd, w, x, y, rows, &input);
    }
}

/// Projections of one input split across a pass: the BF16 staging of the
/// last projection stays known, so a later projection of the same rows
/// (same K, same spans) reads it instead of restaging - and, on a tracked
/// encoder, does not wait for the readers of the workspace in between.
/// Callers must not stage anything else into the workspace between uses
/// (non-projection dispatches never do). Exact: the same staged bytes.
pub(super) struct SharedInput(InputReuse);

/// project_group for prompt rows, keeping the staging for project_shared.
/// Not for decode (vector sets) or joined QKV/Z pairs: the caller takes
/// this route only where project_group would use neither.
pub(super) fn project_group_shared(
    cmd: &Commands<'_>,
    weights: &[(&Weight, &Buffer)],
    x: &Buffer,
    rows: usize,
) -> SharedInput {
    let input = InputReuse {
        enabled: true,
        ..Default::default()
    };
    for &(w, y) in weights {
        project_reusing(cmd, w, x, y, rows, &input);
    }
    SharedInput(input)
}

pub(super) fn project_shared(
    cmd: &Commands<'_>,
    input: &SharedInput,
    w: &Weight,
    x: &Buffer,
    y: &Buffer,
    rows: usize,
) {
    project_reusing(cmd, w, x, y, rows, &input.0);
}

/// Whether project_group would join a QKV/Z-style pair (project_input_pair
/// with the joined slab off) or take decode vector sets: prompt rows from
/// 1536 up project each weight separately.
pub(super) fn separate_prompt_projections(rows: usize) -> bool {
    #[cfg(test)]
    let slab = JOINED_SLAB_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let slab = false;
    rows >= 1536 && !slab
}

/// Join QKV/Z launch grids, not their arithmetic. Keep the two packed weight
/// planes and output strides; a workgroup still owns exactly one original
/// output tile. Singleton recurrent gates deliberately remain vector kernels.
fn project_input_pair(
    cmd: &Commands<'_>,
    weights: &[(&Weight, &Buffer)],
    x: &Buffer,
    rows: usize,
) -> bool {
    #[cfg(test)]
    let enabled = JOINED_INPUT_FOR_TEST.with(|v| v.get())
        && !SEPARATE_SPANS_FOR_TEST.with(|v| v.get())
        && !INLINE_INPUT_FOR_TEST.with(|v| v.get())
        && !PLAIN_DENSE_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let enabled = true;
    #[cfg(test)]
    let slab_enabled = JOINED_SLAB_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let slab_enabled = false; // isolated win did not translate into a c=4 win
    if !enabled || rows < 64 || (!slab_enabled && rows >= 1536) {
        return false;
    }
    let Some(&(a, ay)) = weights.first() else {
        return false;
    };
    let Some(&(b, by)) = weights.get(1) else {
        return false;
    };
    let Some(scratch) = cmd.projection_workspace() else {
        return false;
    };
    if !cmd.tensor_accelerated()
        || cmd.independent_rows()
        || !padded_tiles()
        || !tile_reuse()
        || !matches!(
            (a.ty, b.ty, a.k, b.k, a.n, b.n),
            (A4G32, A4G32, 2560, 2560, 10240, 6144) | (A4G64, A4G64, 2048, 2048, 8192, 4096)
        )
        || scratch.len() < 32 * a.k * 2
        || (cmd.projection_rows().is_none() && rows > MAX_LOGICAL_ROWS)
    {
        return false;
    }
    let default = [(0, rows, rows)];
    let spans = cmd.projection_rows().unwrap_or(&default);
    let plan = |w: &Weight| coalesced_spans(w.k, w.n, w.ty, Some(scratch.len()), spans);
    // Split-K can differ for the two N dimensions. Never coalesce by the
    // concatenated width, or perturb either projection's original row groups.
    if !plan(a).eq(plan(b)) {
        return false;
    }
    assert!(x.len() >= rows * a.k * 4 && ay.len() >= rows * a.n * 4 && by.len() >= rows * b.n * 4);
    for (start, count, logical) in plan(a) {
        if count < 64
            || [a, b]
                .iter()
                .any(|w| contraction(w.k, w.n, w.ty, logical) != (2, 1))
        {
            project_span_reusing(
                cmd,
                a,
                x,
                ay,
                (count, start, logical),
                &InputReuse::default(),
            );
            project_span_reusing(
                cmd,
                b,
                x,
                by,
                (count, start, logical),
                &InputReuse::default(),
            );
            continue;
        }
        #[cfg(test)]
        let slab = slab_enabled
            && slab_shape(a.k, a.n, count)
            && (scratch.len() / (a.k * 2)).saturating_sub(256) >= 32;
        #[cfg(not(test))]
        let slab = false;
        let capacity =
            ((scratch.len() / (a.k * 2)).saturating_sub(if slab { 256 } else { 0 }) / 32) * 32;
        for offset in (0..count).step_by(capacity) {
            let len = capacity.min(count - offset);
            let mut p = [0u32; 17];
            #[cfg(test)]
            {
                p[16] = JOINED_ROW_GROUP_FOR_TEST.with(|v| v.get());
            }
            #[cfg(not(test))]
            {
                p[16] = 0;
            }
            if p[16] == 0 {
                p[16] = if slab { 8 } else { 1 };
            }
            assert!([1, 4, 8, 16].contains(&p[16]));
            p[..7].copy_from_slice(&[
                a.k as u32,
                a.n as u32,
                len as u32,
                4,
                format(a.ty).1 as u32,
                1,
                (start + offset) as u32,
            ]);
            p.copy_within(..7, 7);
            p[8] = b.n as u32;
            InputReuse::default().stage(cmd, x, scratch, &p);
            if slab {
                let input_bytes = len.next_multiple_of(32) * a.k * 2;
                // Every slab and the QKV/Z boundary align to full 64-column
                // tiles, so no tensor tile changes its shape or K reduction.
                let columns = (scratch.len() - input_bytes) / (a.k * 2) / 64 * 64;
                for first in (0..a.n + b.n).step_by(columns) {
                    let width = columns.min(a.n + b.n - first);
                    p[14] = first as u32;
                    p[15] = width as u32;
                    cmd.dispatch_at(
                        "q4a_weight_pair_slab",
                        &[&a.buffer, &b.buffer, scratch],
                        &[0, 0, input_bytes],
                        &p,
                        [(width * a.k / 32).div_ceil(256), 1, 1],
                        256,
                    );
                    cmd.dispatch_at(
                        "q4a_mm4_pair_slab",
                        &[scratch, scratch, ay, by],
                        &[input_bytes, 0, 0, 0],
                        &p,
                        [width.div_ceil(64), len.div_ceil(64), 1],
                        128,
                    );
                }
            } else {
                // Qwen4 keeps its original 32-column tensor contraction.
                // Sharing the launch must not elect a different tile shape.
                let wide = len >= 512 && a.ty == A4G32;
                let m64 = !wide && dense_m64(a.ty, a.k, len, scratch.len());
                cmd.dispatch(
                    if wide {
                        "q4a_mm4_pair_wide"
                    } else if m64 {
                        "q4a_mm4_pair_m64"
                    } else {
                        "q4a_mm4_pair"
                    },
                    &[&a.buffer, &b.buffer, scratch, ay, by],
                    &p,
                    [
                        (a.n + b.n).div_ceil(if wide { 64 } else { 32 }),
                        len.div_ceil(if m64 { 64 } else { 32 }),
                        1,
                    ],
                    128,
                );
            }
        }
    }
    true
}

#[cfg(test)]
thread_local! {
    pub(super) static DENSE_M64_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static NAX_S16_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static SPLIT_S16_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static UP_MIX_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Qwen4 (A4G64) prefill: 64-row output tiles. Same operands and per-element
/// dot products as the 32-row tiles (qwen4_dense_tiles_are_exact); 1024 rows
/// -9..13% per projection. The kernel reads staged input rows up to the next
/// multiple of 64, so those must lie inside the workspace.
fn dense_m64(ty: u32, k: usize, rows: usize, workspace: usize) -> bool {
    #[cfg(test)]
    if !DENSE_M64_FOR_TEST.with(|v| v.get()) {
        return false;
    }
    ty == A4G64 && rows >= 256 && rows.next_multiple_of(64) * k * 2 <= workspace
}

fn tile_reuse() -> bool {
    #[cfg(test)]
    return TILE_REUSE_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    true
}

/// Reuse only measured single-part M5 affine-4 shapes. Split-K and decode
/// keep their existing arithmetic. Small matrices retain on-chip unpacking.
fn slab_shape(k: usize, n: usize, rows: usize) -> bool {
    matches!((k, n), (2560, 6144 | 10240 | 12288)) && rows >= 1536
        || (k, n) == (320, 10240) && rows >= 512
        || (k, n) == (2560, 640) && rows >= 1024
}

// Reserve at least 256 weight columns alongside the padded input, then bound
// both physical row slices and column slabs by the actual arena. No global
// weight expansion, extra allocation, or change to logical contraction.
#[cfg(test)]
pub(super) fn project_slab(
    cmd: &Commands<'_>,
    w: &Buffer,
    x: &Buffer,
    scratch: &Buffer,
    y: &Buffer,
    p: &[u32; 7],
) -> bool {
    project_slab_reusing(cmd, w, x, scratch, y, p, &InputReuse::default())
}

fn project_slab_reusing(
    cmd: &Commands<'_>,
    w: &Buffer,
    x: &Buffer,
    scratch: &Buffer,
    y: &Buffer,
    p: &[u32; 7],
    input: &InputReuse,
) -> bool {
    let (k, n, rows) = (p[0] as usize, p[1] as usize, p[2] as usize);
    assert!(k.is_multiple_of(64) && k > 0 && n > 0 && rows > 0);
    assert_eq!((p[3], p[4], p[5]), (4, 32, 1));
    let minimum_columns = 256.min(n.next_multiple_of(32));
    let capacity = (scratch.len() / (k * 2)).saturating_sub(minimum_columns) / 32 * 32;
    if capacity < 32 {
        return false;
    }
    for offset in (0..rows).step_by(capacity) {
        let count = capacity.min(rows - offset);
        let input_bytes = count.next_multiple_of(32) * k * 2;
        let columns = ((scratch.len() - input_bytes) / (k * 2) / 32) * 32;
        let mut q = [0u32; 9];
        q[..7].copy_from_slice(p);
        q[2] = count as u32;
        q[6] += offset as u32;
        input.stage(cmd, x, scratch, &q);
        for first in (0..n).step_by(columns) {
            let width = columns.min((n - first).next_multiple_of(32));
            q[7] = first as u32;
            q[8] = width as u32;
            cmd.dispatch_at(
                "q4a_weight_slab",
                &[w, scratch],
                &[0, input_bytes],
                &q,
                [(width * k / 32).div_ceil(256), 1, 1],
                256,
            );
            cmd.dispatch_at(
                "q4a_mm4_slab",
                &[scratch, scratch, y],
                &[input_bytes, 0, 0],
                &q,
                [width.div_ceil(64), count.div_ceil(64), 1],
                128,
            );
        }
    }
    true
}

// Padding changes only the on-chip weight pitch, not the logical tensor,
// accumulation or split/join contract. The previous pitch remains a test
// comparator; production elects this only in the staged M5 matrix paths.
fn padded_tiles() -> bool {
    #[cfg(test)]
    return PADDED_TILES_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    true
}
// Split-K partials and bounded BF16 inputs share one reusable allocation
// with single-part dense and routed-expert input staging. Wide dense
// projections slice physical rows to fit, retaining their logical contraction;
// top-10 expert-down K=640 needs 6400 values per model row. These uses never
// overlap. No persistent expanded weights or post-load GPU allocation.
// Physical dispatch capacity is independent from a prompt's immutable
// arithmetic shape. Wider shared passes must not re-elect split-K or masks.
pub(super) const MAX_LOGICAL_ROWS: usize = 1024;
pub(super) const MAX_ROWS: usize = 2048;
#[cfg(test)]
pub(super) const WORKSPACE_BYTES: usize = MAX_ROWS * 6400 * 2;
pub(super) const fn workspace_bytes(capacity: usize) -> usize {
    capacity * 6400 * 2
}
pub(super) fn is_affine(ty: u32) -> bool {
    matches!(ty, A4G32 | A8G64 | A4G64)
}

pub(super) fn format(ty: u32) -> (usize, usize) {
    match ty {
        A4G32 => (4, 32),
        A4G64 => (4, 64),
        A8G64 => (8, 64),
        _ => panic!("not a Flash Next affine tensor"),
    }
}

/// Complete row-count-dependent dense contraction: vector, wide vector or
/// tiled split-K. Prefix compatibility consumes the very same election as
/// dispatch, not a separately maintained list of numerical breakpoints.
pub(super) fn contraction(k: usize, n: usize, ty: u32, rows: usize) -> (u8, usize) {
    if ty == A4G64 && rows > 1 && n > 48 {
        // Fixed logical-row contract: tensor contractions for wide outputs
        // from four rows, and F32 split accumulators for short matrix grids.
        let vector_limit = if k <= 2048 && n <= 2048 {
            33
        } else if k <= 4096 && n <= 4096 {
            25
        } else {
            13
        };
        let tensor = ((4..=16).contains(&rows) && n >= 512 && k >= 1024)
            || rows >= vector_limit
            || (rows >= 8 && rows * n >= 16384);
        if !tensor {
            return (1, 1);
        }
        if rows <= 16 && n >= 512 && k >= 1024 {
            return (2, 1);
        }
        let tiles = n.div_ceil(64) * rows.div_ceil(64);
        let target = if k <= 2048 { 240 } else { 256 };
        let mut parts = 1;
        while parts < 4
            && tiles * parts * 2 <= target
            && k.is_multiple_of(parts * 2 * 64)
            && k / (parts * 2) >= 256
        {
            parts *= 2;
        }
        return (2, parts);
    }
    if rows == 1 || n <= 48 {
        return (0, 1);
    }
    if rows < 13 {
        return (1, 1);
    }
    let align = format(ty).1.max(32);
    let mut parts = (512 / (n.div_ceil(32) * rows.div_ceil(32)))
        .min(k / align)
        .max(1);
    while !k.is_multiple_of(parts * align) {
        parts -= 1;
    }
    (2, parts)
}

/// Validate all three planes before allocating. Shape is logical row-major,
/// including the leading expert dimension, not the packed U32 shape.
pub(super) fn parts<'a>(
    source: &'a ShardedSafetensors,
    base: &str,
    shape: &[usize],
    ty: u32,
) -> Result<Vec<&'a [u8]>> {
    let (bits, group) = format(ty);
    if shape.len() < 2
        || shape.contains(&0)
        || !shape.last().is_some_and(|k| k.is_multiple_of(group))
    {
        return Err(MetalError::Model(format!(
            "{base}: invalid affine shape {shape:?}"
        )));
    }
    let mut result = Vec::with_capacity(3);
    for (suffix, dtype, divisor) in [
        ("weight", StDtype::U32, 32 / bits),
        ("scales", StDtype::Bf16, group),
        ("biases", StDtype::Bf16, group),
    ] {
        let name = format!("{base}.{suffix}");
        let mut expected = shape.to_vec();
        *expected
            .last_mut()
            .expect("affine shape has at least two validated dimensions") /= divisor;
        let (info, bytes) = source
            .bytes(&name)
            .ok_or_else(|| MetalError::Model(format!("missing {name}")))?;
        if info.dtype != dtype || info.shape != expected {
            return Err(MetalError::Model(format!(
                "{name}: expected {dtype:?} {expected:?}, got {:?} {:?}",
                info.dtype, info.shape
            )));
        }
        result.push(bytes);
    }
    Ok(result)
}

pub(super) fn load(
    d: &MetalDevice,
    source: &ShardedSafetensors,
    base: &str,
    shape: &[usize],
    ty: u32,
) -> Result<Weight> {
    let parts = parts(source, base, shape, ty)?;
    let size = parts.iter().map(|p| p.len()).sum();
    let buffer = d.upload_with(size, |out| {
        let mut offset = 0;
        for (part, suffix) in parts.iter().zip(["weight", "scales", "biases"]) {
            source
                .read_into(
                    &format!("{base}.{suffix}"),
                    &mut out[offset..offset + part.len()],
                )
                .map_err(|e| MetalError::Model(e.to_string()))?;
            offset += part.len();
        }
        Ok(())
    })?;
    Ok(Weight {
        buffer,
        ty,
        k: *shape
            .last()
            .expect("parts validated the affine shape before upload"),
        n: shape[..shape.len() - 1].iter().product(),
    })
}

/// Bounded tiled prefill and direct compressed-vector decode. The narrow
/// HC injection / recurrent gates use a row-invariant vector contraction,
/// as required by the upstream model's explicit singleton projection.
/// The LM head: project, except that three or four independent decode rows
/// on a vocabulary-wide head take q4a_mvx_prep + q4a_mvx_p4c2f (64 threads):
/// every row in one pass over the ~250 MB plane, where q4a_mvx_s2c2f walks
/// it once per row pair (k=2048 n=248320, 4 rows: 990 -> 835 us isolated;
/// four-row decode step 13.30 -> 13.11 ms).
/// Same per-row singleton arithmetic. `prep` = (activations, bias sums)
/// scratch the caller knows is dead: rows*k and rows*k/16 floats.
pub(super) fn project_head(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    y: &Buffer,
    rows: usize,
    prep: (&Buffer, &Buffer),
) {
    #[cfg(test)]
    let enabled = HEAD_PREP_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let enabled = true;
    if enabled
        && w.ty == A4G64
        && (3..=4).contains(&rows)
        && w.n >= 65536
        && w.n.is_multiple_of(4)
        && w.k.is_multiple_of(512)
        && fma_rows()
        && cmd.independent_rows()
        && cmd.tensor_accelerated()
        && prep.0.len() >= rows * w.k * 4
        && prep.1.len() >= rows * w.k / 16 * 4
    {
        cmd.dispatch(
            "q4a_mvx_prep",
            &[x, prep.0, prep.1],
            &[w.k as u32, rows as u32],
            [(w.k / 16 * rows).div_ceil(64), 1, 1],
            64,
        );
        // The prepared slice walk (q4a_mvx_q4c4): four columns per SIMD on
        // every row's prepared slices. Same arithmetic as q4a_mvx_p4c2f;
        // isolated, cold head, four rows 851 -> 678 us, three 684 -> 651.
        let slice = slice_rows(rows);
        cmd.dispatch(
            if slice {
                "q4a_mvx_q4c4"
            } else {
                "q4a_mvx_p4c2f"
            },
            &[&w.buffer, prep.0, prep.1, y],
            &[w.k as u32, w.n as u32, rows as u32, 4, 64, 1, 0],
            [w.n / if slice { 16 } else { 4 }, rows.div_ceil(4), 1],
            if slice { 128 } else { 64 },
        );
        return;
    }
    project(cmd, w, x, y, rows);
}

pub(super) fn project(cmd: &Commands<'_>, w: &Weight, x: &Buffer, y: &Buffer, rows: usize) {
    project_reusing(cmd, w, x, y, rows, &InputReuse::default());
}

/// Whether every span of this projection (as project would slice the pass)
/// takes a route that can read BF16 input rows in place: the staged split-K
/// tensor contraction (it reads BF16 anyway, from q4a_input's copy) or the
/// narrow four-output vector walk (q4a_mv4_narrow_bf). The election is the
/// one project_span_reusing makes; this only declines, never re-elects.
pub(super) fn bf16_input_routes(cmd: &Commands<'_>, w: &Weight, rows: usize) -> bool {
    if cmd.independent_rows() || w.ty != A4G64 || !cmd.tensor_accelerated() {
        return false;
    }
    #[cfg(test)]
    if !BF16_INPUT_FOR_TEST.with(|v| v.get()) {
        return false;
    }
    let whole = [(0, rows, rows)];
    let spans = cmd.projection_rows().unwrap_or(&whole);
    let workspace = cmd.projection_workspace().map(Buffer::len);
    coalesced_spans(w.k, w.n, w.ty, workspace, spans).all(|(_, count, logical)| {
        let (kind, parts) = contraction(w.k, w.n, w.ty, logical);
        if kind == 0 && w.n == 4 {
            return true;
        }
        let capacity = workspace.map_or(0, |bytes| (bytes / (2 * w.k + parts * w.n * 4) / 32) * 32);
        kind == 2 && parts > 1 && count >= 64 && capacity >= 32
    })
}

/// Two projections of the same x whose rows a routed-expert projection has
/// just staged into the projection workspace (q4a_input: K = w.k, all rows,
/// source offset 0). Each route that stages checks that key and reuses the
/// rows instead of converting x again; any other route (split partials,
/// other span layouts) clears it and behaves exactly as project().
pub(super) fn project_pair_prestaged(
    cmd: &Commands<'_>,
    pair: [(&Weight, &Buffer); 2],
    x: &Buffer,
    rows: usize,
) {
    let input = InputReuse {
        enabled: true,
        staged: std::cell::Cell::new(Some([pair[0].0.k as u32, rows as u32, 0])),
        bf16: false,
    };
    for (w, y) in pair {
        debug_assert_eq!(w.k, pair[0].0.k);
        project_reusing(cmd, w, x, y, rows, &input);
    }
}

/// Prompt HC up projection with the stream mix in its epilogue
/// (q4b_hc_up_mix): mixed = q4b_hc_mix_bf(norm, project(up, low)), bit for
/// bit, without the [rows, 4 x width] gate plane. Taken only when project()
/// would give every span the staged single-part tile contraction (whose
/// per-element arithmetic the fused tile keeps); otherwise nothing is
/// encoded and false is returned. 2048-row pass: up 19.5 + mix 21.4 ms ->
/// see qwen4_hc_up_mix_cost.
pub(super) fn project_up_mix(
    cmd: &Commands<'_>,
    w: &Weight,
    low: &Buffer,
    norm: &Buffer,
    mixed: &Buffer,
    rows: usize,
) -> bool {
    #[cfg(test)]
    if !UP_MIX_FOR_TEST.with(|v| v.get()) {
        return false;
    }
    if cmd.independent_rows()
        || w.ty != A4G64
        || !cmd.tensor_accelerated()
        || !padded_tiles()
        || !w.k.is_multiple_of(128)
        || w.k > 6144
        || w.n < 512
        || !w.n.is_multiple_of(32)
    {
        return false;
    }
    let Some(scratch) = cmd.projection_workspace() else {
        return false;
    };
    // The tile reads staged rows up to the next multiple of 64.
    let capacity = scratch.len() / (w.k * 2) / 64 * 64;
    let whole = [(0, rows, rows)];
    let spans = coalesced_spans(
        w.k,
        w.n,
        w.ty,
        Some(scratch.len()),
        cmd.projection_rows().unwrap_or(&whole),
    )
    .collect::<Vec<_>>();
    if capacity < 64
        || !spans.iter().all(|&(_, count, logical)| {
            count >= 64 && contraction(w.k, w.n, w.ty, logical) == (2, 1)
        })
    {
        return false;
    }
    for (start, count, _) in spans {
        for offset in (0..count).step_by(capacity) {
            let part = capacity.min(count - offset);
            let p = [
                w.k as u32,
                w.n as u32,
                part as u32,
                4,
                64,
                1,
                (start + offset) as u32,
            ];
            InputReuse::default().stage(cmd, low, scratch, &p);
            cmd.dispatch(
                "q4b_hc_up_mix",
                &[&w.buffer, scratch, norm, mixed],
                &p,
                [w.n / 32, part.div_ceil(64), 1],
                128,
            );
        }
    }
    true
}

/// project for BF16 input rows (row stride w.k, the F32 buffer's first half
/// suffices); bf16_input_routes must have admitted this projection.
pub(super) fn project_bf16(cmd: &Commands<'_>, w: &Weight, x: &Buffer, y: &Buffer, rows: usize) {
    debug_assert!(bf16_input_routes(cmd, w, rows));
    project_reusing(
        cmd,
        w,
        x,
        y,
        rows,
        &InputReuse {
            bf16: true,
            ..Default::default()
        },
    );
}

fn project_reusing(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    y: &Buffer,
    rows: usize,
    input: &InputReuse,
) {
    if !cmd.independent_rows()
        && let Some(spans) = cmd.projection_rows()
    {
        #[cfg(test)]
        if SEPARATE_SPANS_FOR_TEST.with(|v| v.get()) {
            for &(start, count, logical) in spans {
                project_span_reusing(cmd, w, x, y, (count, start, logical), input);
            }
            return;
        }
        let mut end = 0;
        for (start, count, logical_count) in coalesced_spans(
            w.k,
            w.n,
            w.ty,
            cmd.projection_workspace().map(Buffer::len),
            spans,
        ) {
            assert!(start == end && count > 0 && start + count <= rows);
            assert!(count <= MAX_ROWS && logical_count <= MAX_LOGICAL_ROWS);
            project_span_reusing(cmd, w, x, y, (count, start, logical_count), input);
            end += count;
        }
        assert_eq!(end, rows);
        return;
    }
    project_span_reusing(cmd, w, x, y, (rows, 0, rows), input);
}

/// Dense projections are row-local. Adjacent physical slices may share a
/// dispatch only when this weight's arithmetic contract is identical. Logical
/// lengths need not be equal: many lengths elect the same vector or split-K
/// contraction. Physical rows are bounded separately by capacity and the
/// actual split-K workspace. Do not re-elect arithmetic using the merged row
/// count: that would change vector/tile or partition order. This is per projection;
/// recurrent/attention/expert metadata and prefix compatibility are untouched.
fn coalesced_spans(
    k: usize,
    n: usize,
    ty: u32,
    workspace: Option<usize>,
    spans: &[(usize, usize, usize)],
) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    let mut next = 0;
    std::iter::from_fn(move || {
        let &(start, mut count, mut logical) = spans.get(next)?;
        assert!(count > 0 && count <= logical && logical <= MAX_LOGICAL_ROWS);
        let signature = contraction(k, n, ty, logical);
        let capacity = if signature.0 == 2 && signature.1 > 1 {
            workspace.map_or(MAX_ROWS, |bytes| {
                MAX_ROWS.min(bytes / (n * signature.1 * if ty == A4G64 { 4 } else { 2 }))
            })
        } else {
            MAX_ROWS
        };
        next += 1;
        while let Some(&(at, len, contract)) = spans.get(next) {
            assert!(len > 0 && len <= contract && contract <= MAX_LOGICAL_ROWS);
            let compatible = contract == logical || signature == contraction(k, n, ty, contract);
            #[cfg(test)]
            let compatible =
                compatible && (!SHAPE_ONLY_SPANS_FOR_TEST.with(|v| v.get()) || contract == logical);
            #[cfg(test)]
            let capacity = if SHAPE_ONLY_SPANS_FOR_TEST.with(|v| v.get()) {
                logical
            } else {
                capacity
            };
            if at != start + count || !compatible || count + len > capacity {
                break;
            }
            count += len;
            logical = logical.max(contract);
            next += 1;
        }
        Some((start, count, logical))
    })
}

#[cfg(test)]
pub(super) fn project_span(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    y: &Buffer,
    rows: usize,
    start: usize,
    logical_rows: usize,
) {
    project_span_reusing(
        cmd,
        w,
        x,
        y,
        (rows, start, logical_rows),
        &InputReuse::default(),
    );
}

fn project_span_reusing(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    y: &Buffer,
    span: (usize, usize, usize),
    input: &InputReuse,
) {
    let (rows, start, logical_rows) = span;
    let (bits, group) = format(w.ty);
    assert!(rows > 0 && x.len() >= (start + rows) * w.k * 4 && y.len() >= (start + rows) * w.n * 4);
    let (kind, parts) = contraction(
        w.k,
        w.n,
        w.ty,
        if cmd.independent_rows() {
            1
        } else {
            logical_rows
        },
    );
    let tile = kind == 2;
    let wide = kind == 1;
    // Narrow vector-contract planes (the DeltaNet gates, n=32) join at
    // prompt sizes: one SIMD per output and row re-read each input row 32
    // times (2048 rows: q4a_mvx_o1u4 128 -> q4a_mvx_s2c2f 83 us).
    if w.ty == A4G64
        && kind == 0
        && rows >= 2
        && w.k.is_multiple_of(512)
        && (w.n >= 512 || rows >= 64)
        && w.n.is_multiple_of(8)
        && cmd.tensor_accelerated()
    {
        // q4a_mv4_fast_rows{2,4}'s per-row arithmetic, one output column
        // per SIMD with 8-byte code loads (qwen4exp_decode.metal); or the
        // shared-code FMA walk, two columns and two rows per SIMD.
        if fma_rows() {
            let slice = slice_rows(rows);
            cmd.dispatch(
                if slice {
                    "q4a_mvx_v2c4"
                } else {
                    "q4a_mvx_s2c2f"
                },
                &[&w.buffer, x, y],
                &[w.k as u32, w.n as u32, rows as u32, 4, 64, 1, start as u32],
                [
                    w.n.div_ceil(if slice { 16 } else { 8 }),
                    rows.div_ceil(2),
                    1,
                ],
                128,
            );
            return;
        }
        let reuse = if rows >= 4 { 4 } else { 2 };
        cmd.dispatch(
            if reuse == 4 {
                "q4a_mvx_r4c1"
            } else {
                "q4a_mvx_r2c1"
            },
            &[&w.buffer, x, y],
            &[w.k as u32, w.n as u32, rows as u32, 4, 64, 1, start as u32],
            [w.n.div_ceil(4), rows.div_ceil(reuse), 1],
            128,
        );
        return;
    }
    let packed_wide = cmd.tensor_accelerated();
    #[cfg(test)]
    let packed_wide = packed_wide && PACKED_WIDE_FOR_TEST.with(|v| v.get());
    #[cfg(test)]
    let row_reuse = ROW_REUSE_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let row_reuse = true;
    let wide_rows = if wide && packed_wide && row_reuse {
        wide_row_group(rows, w.n)
    } else {
        1
    };
    // Test-binary-only arithmetic bisect. No runner setting or production
    // branch: isolate compiler specialization from the prefill graph.
    #[cfg(test)]
    let audit = *{
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        MODE.get_or_init(
            || match std::env::var("PADDOCK_FLASH_NEXT_MLX_MV_AUDIT").as_deref() {
                Ok("generic") => 1,
                Ok("entries") => 2,
                Err(_) => 0,
                _ => panic!("invalid test-only affine audit mode"),
            },
        )
    };
    #[cfg(not(test))]
    let audit = 0;
    if audit == 1 && !tile && !wide {
        cmd.dispatch(
            "q4a_mv",
            &[&w.buffer, x, y],
            &[
                w.k as u32,
                w.n as u32,
                rows as u32,
                bits as u32,
                group as u32,
                1,
                start as u32,
            ],
            [w.n.div_ceil(16), rows, 1],
            128,
        );
        return;
    }
    let narrow = audit != 2 && !tile && !wide && bits == 4 && w.n == 4;
    let half_group = !tile
        && !wide
        && audit != 2
        && bits == 4
        && w.k >= 8192
        && w.k.is_multiple_of(512)
        && w.n >= 8
        && w.n <= 512
        && w.n.is_multiple_of(8);
    #[cfg(test)]
    let staged_router = STAGED_ROUTER_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let staged_router = true;
    // Short tensor-contract spans (the prompt tail after a prefix-cache cut,
    // a few prompt rows beside decoding ones) take the staged tile kernels
    // too: same partials and K order as q4a_mm_split / q4a_mm4_packed, but
    // group-wide dequantization instead of one value at a time. 14 rows,
    // k=8192 n=256 split: 146 -> 28 us; k=2048 n=512: 52 -> 26 us.
    #[cfg(test)]
    let small_staged = SMALL_STAGED_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    let small_staged = true;
    let min_rows = if small_staged { 1 } else { 64 };
    let staged_split = tile
        && parts > 1
        && (bits == 4 || staged_router)
        && rows >= min_rows
        && cmd.tensor_accelerated();
    #[cfg(test)]
    let staged_split = staged_split && !PLAIN_SPLIT_FOR_TEST.with(|v| v.get());
    if staged_split && let Some(scratch) = cmd.projection_workspace() {
        // Reserve padded input and partials together. Bound physical slicing
        // by the actual arena, never by an assumed allocation. The logical
        // partition count stays fixed even at a short final physical slice.
        let capacity =
            (scratch.len() / (2 * w.k + parts * w.n * if w.ty == A4G64 { 4 } else { 2 }) / 32) * 32;
        if capacity >= 32 {
            for offset in (0..rows).step_by(capacity) {
                let count = capacity.min(rows - offset);
                let padded = count.next_multiple_of(32);
                let partial_offset = padded * w.k * 2;
                assert!(
                    partial_offset + count * w.n * parts * if w.ty == A4G64 { 4 } else { 2 }
                        <= scratch.len()
                );
                let p = [
                    w.k as u32,
                    w.n as u32,
                    count as u32,
                    bits as u32,
                    group as u32,
                    parts as u32,
                    (start + offset) as u32,
                ];
                input.stage(cmd, x, scratch, &p);
                // BF16 rows are read in place: same values, no copy.
                let (source, source_offset) = if input.bf16 {
                    assert!(x.len() >= (start + offset + padded) * w.k * 2);
                    (x, (start + offset) * w.k * 2)
                } else {
                    (scratch, 0)
                };
                let span = w.k / parts;
                // A4G64 (F32 partials): q4a_mm4_nax_s16's pipelined schedule
                // per K partition, same partials and join. HC down (k=8192
                // n=256, 2 parts): 333 -> ~170 us per 2048 rows.
                #[cfg(test)]
                let s16 = SPLIT_S16_FOR_TEST.with(|v| v.get());
                #[cfg(not(test))]
                let s16 = true;
                if s16 && bits == 4 && w.ty == A4G64 && span.is_multiple_of(64) {
                    cmd.dispatch_at(
                        "q4a_mm4_nax_s16_split",
                        &[&w.buffer, source, scratch],
                        &[0, source_offset, partial_offset],
                        &p,
                        [w.n.div_ceil(64), count.div_ceil(64), parts],
                        128,
                    );
                    cmd.dispatch_at(
                        "q4a_mm_join",
                        &[scratch, y],
                        &[partial_offset, 0],
                        &p,
                        [(count * w.n).div_ceil(256), 1, 1],
                        256,
                    );
                    continue;
                }
                let kernel = if bits == 8 {
                    assert!(span.is_multiple_of(64));
                    match (span.is_multiple_of(128), padded_tiles()) {
                        (true, true) => "q4a_mm8_split_device128_pad8",
                        (false, true) => "q4a_mm8_split_device64_pad8",
                        (true, false) => "q4a_mm8_split_device128",
                        (false, false) => "q4a_mm8_split_device64",
                    }
                } else if padded_tiles() && span.is_multiple_of(128) {
                    "q4a_mm4_split_device128_pad8"
                } else if padded_tiles() && span.is_multiple_of(64) {
                    "q4a_mm4_split_device64_pad8"
                } else if padded_tiles() {
                    "q4a_mm4_split_device32_pad8"
                } else if span.is_multiple_of(128) {
                    "q4a_mm4_split_device128_group32"
                } else if span.is_multiple_of(64) {
                    "q4a_mm4_split_device64_group32"
                } else {
                    "q4a_mm4_split_device32_group32"
                };
                cmd.dispatch_at(
                    kernel,
                    &[&w.buffer, source, scratch],
                    &[0, source_offset, partial_offset],
                    &p,
                    [w.n.div_ceil(32), count.div_ceil(32), parts],
                    128,
                );
                cmd.dispatch_at(
                    "q4a_mm_join",
                    &[scratch, y],
                    &[partial_offset, 0],
                    &p,
                    [(count * w.n).div_ceil(256), 1, 1],
                    256,
                );
            }
            return;
        }
    }
    assert!(
        !input.bf16 || narrow,
        "BF16 input reached a route that reads F32"
    );
    let geometry = cmd.qwen_geometry();
    let hc_down = bits == 4 && w.k == geometry.wide() && w.n == geometry.low;
    #[cfg(test)]
    let hc_down = hc_down && !PLAIN_SPLIT_FOR_TEST.with(|v| v.get());
    let staged_input = tile
        && parts == 1
        && cmd.tensor_accelerated()
        && rows >= min_rows
        && ((w.n >= 512 && w.k <= 6144) || hc_down)
        && w.k.is_multiple_of(64);
    #[cfg(test)]
    let staged_input = staged_input && !INLINE_INPUT_FOR_TEST.with(|v| v.get());
    if staged_input
        && let Some(scratch) = cmd.projection_workspace()
        && scratch.len() / (w.k * 2) >= 32
    {
        if bits == 4
            && tile_reuse()
            && slab_shape(w.k, w.n, rows)
            && project_slab_reusing(
                cmd,
                &w.buffer,
                x,
                scratch,
                y,
                &[
                    w.k as u32,
                    w.n as u32,
                    rows as u32,
                    4,
                    group as u32,
                    1,
                    start as u32,
                ],
                input,
            )
        {
            return;
        }
        let capacity = (scratch.len() / (w.k * 2) / 32) * 32;
        for offset in (0..rows).step_by(capacity) {
            let count = capacity.min(rows - offset);
            let p = [
                w.k as u32,
                w.n as u32,
                count as u32,
                bits as u32,
                group as u32,
                1,
                (start + offset) as u32,
            ];
            input.stage(cmd, x, scratch, &p);
            #[cfg(test)]
            let grouped = !PLAIN_DENSE_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let grouped = true;
            let wide = bits == 4
                && grouped
                && padded_tiles()
                && tile_reuse()
                && count >= 512
                && matches!((w.k, w.n), (2560, 6144 | 10240 | 12288) | (6144, 2560));
            let m64 = bits == 4
                && grouped
                && padded_tiles()
                && w.k.is_multiple_of(128)
                && !wide
                && dense_m64(w.ty, w.k, count, scratch.len());
            // Where the 64-row tile is elected, the pipelined 16-row-per-SIMD
            // NAX tile computes the same bits ~17% faster (M5 Max, k2048 n8192
            // m2048: 1440 -> 1196 us; qwen4_dense_schedules_against_mlx).
            #[cfg(test)]
            let s16 = m64 && NAX_S16_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let s16 = m64;
            if s16 {
                cmd.dispatch(
                    "q4a_mm4_nax_s16",
                    &[&w.buffer, scratch, y],
                    &p,
                    [w.n.div_ceil(64), count.div_ceil(64), 1],
                    128,
                );
                continue;
            }
            cmd.dispatch(
                match (bits, w.k.is_multiple_of(128), grouped) {
                    (4, true, true) if wide => "q4a_mm4_device128_wide",
                    (4, true, true) if m64 => "q4a_mm4_device128_m64",
                    (4, true, true) if padded_tiles() => "q4a_mm4_device128_pad8",
                    (4, false, true) if padded_tiles() => "q4a_mm4_device64_pad8",
                    (4, true, true) => "q4a_mm4_device128_group32",
                    (4, false, true) => "q4a_mm4_device64_group32",
                    (4, true, false) => "q4a_mm4_device128",
                    (4, false, false) => "q4a_mm4_device64",
                    (8, true, _) => "q4a_mm8_device128",
                    (8, false, _) => "q4a_mm8_device64",
                    _ => unreachable!(),
                },
                &[&w.buffer, scratch, y],
                &p,
                [
                    w.n.div_ceil(if wide { 64 } else { 32 }),
                    count.div_ceil(if m64 { 64 } else { 32 }),
                    1,
                ],
                128,
            );
        }
        return;
    }
    input.staged.set(None);
    if tile
        && parts > 1
        && let Some(scratch) = cmd.projection_workspace()
    {
        assert!(scratch.len() >= rows * w.n * parts * if w.ty == A4G64 { 4 } else { 2 });
        let p = [
            w.k as u32,
            w.n as u32,
            rows as u32,
            bits as u32,
            group as u32,
            parts as u32,
            start as u32,
        ];
        cmd.dispatch(
            "q4a_mm_split",
            &[&w.buffer, x, scratch],
            &p,
            [w.n.div_ceil(32), rows.div_ceil(32), parts],
            128,
        );
        cmd.dispatch(
            "q4a_mm_join",
            &[scratch, y],
            &p,
            [(rows * w.n).div_ceil(256), 1, 1],
            256,
        );
        return;
    }
    let mvx = !tile
        && !wide
        && !narrow
        && !half_group
        && bits == 4
        && w.k.is_multiple_of((32 / bits) * 64)
        && w.n >= 8
        && w.n.is_multiple_of(8);
    cmd.dispatch(
        if tile && parts == 1 {
            if bits == 4 {
                "q4a_mm4_packed"
            } else {
                "q4a_mm8_packed"
            }
        } else if tile {
            "q4a_mm"
        } else if wide {
            match (packed_wide, bits, wide_rows) {
                (true, 4, 4) => "q4a_wide4_rows4",
                (true, 8, 4) => "q4a_wide8_rows4",
                (true, 4, 2) => "q4a_wide4_rows2",
                (true, 8, 2) => "q4a_wide8_rows2",
                (true, 4, _) => "q4a_wide4_packed",
                (true, 8, _) => "q4a_wide8_packed",
                _ => "q4a_wide",
            }
        } else if narrow && input.bf16 {
            "q4a_mv4_narrow_bf"
        } else if narrow {
            "q4a_mv4_narrow"
        } else if half_group {
            "q4a_mv4_fast2"
        } else {
            let fast = w.k.is_multiple_of((32 / bits) * 64) && w.n >= 8 && w.n.is_multiple_of(8);
            match (bits, fast) {
                // q4a_mv4_fast's arithmetic, one output per SIMD and four
                // steps' loads in flight (qwen4exp_decode.metal)
                (4, true) => "q4a_mvx_o1u4",
                (4, false) => "q4a_mv4",
                (8, true) => "q4a_mv8_fast",
                (8, false) => "q4a_mv8",
                _ => unreachable!(),
            }
        },
        &[&w.buffer, x, y],
        &[
            w.k as u32,
            w.n as u32,
            rows as u32,
            bits as u32,
            group as u32,
            parts as u32,
            start as u32,
        ],
        [
            w.n.div_ceil(if tile {
                32
            } else if wide {
                8
            } else if narrow {
                4
            } else if half_group {
                8
            } else if mvx {
                4
            } else {
                16
            }),
            rows.div_ceil(if tile { 32 } else { wide_rows }),
            1,
        ],
        if wide || half_group { 64 } else { 128 },
    );
}

pub(super) fn gather(cmd: &Commands<'_>, w: &Weight, ids: &Buffer, y: &Buffer, rows: usize) {
    let (bits, group) = format(w.ty);
    assert!(ids.len() >= rows * 4 && y.len() >= rows * w.k * 4);
    cmd.dispatch(
        "q4a_gather",
        &[&w.buffer, ids, y],
        &[
            w.k as u32,
            w.n as u32,
            rows as u32,
            bits as u32,
            group as u32,
        ],
        [(rows * w.k).div_ceil(256), 1, 1],
        256,
    );
}

/// Expert entries stay GPU-resident. `input_per_entry` distinguishes the
/// repeated input rows of gate/up from the routed activation rows of down.
#[cfg(test)]
pub(super) fn experts(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    ids: &Buffer,
    y: &Buffer,
    entries: usize,
    input_per_entry: bool,
) {
    experts_ordered(cmd, w, x, ids, y, entries, input_per_entry, None);
}

/// Decode: routed down projections (unordered `experts_ordered`) and the
/// shared expert's down projection in one launch. Returns false (nothing
/// dispatched) unless both would run the singleton fast vector contract.
#[allow(clippy::too_many_arguments)]
pub(super) fn experts_with_shared(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    ids: &Buffer,
    y: &Buffer,
    entries: usize,
    shared: (&Weight, &Buffer, &Buffer),
    rows: usize,
) -> bool {
    let g = cmd.qwen_geometry();
    let (sw, sx, sy) = shared;
    let n = w.n / g.experts;
    let ty = if g.qwen4() { A4G64 } else { A4G32 };
    if w.ty != ty
        || sw.ty != ty
        || !w.n.is_multiple_of(g.experts)
        || (sw.k, sw.n) != (w.k, n)
        || !w.k.is_multiple_of(512)
        || n < 8
        || !n.is_multiple_of(8)
        || !cmd.independent_rows()
        || rows == 0
        || rows > 4
        || entries != rows * g.active
    {
        return false;
    }
    assert!(
        ids.len() >= entries * 4
            && y.len() >= entries * n * 4
            && x.len() >= entries * w.k * 4
            && sx.len() >= rows * w.k * 4
            && sy.len() >= rows * n * 4
    );
    cmd.dispatch(
        "q4a_expertx_shared_o2u1",
        &[&w.buffer, x, ids, y, &sw.buffer, sx, sy],
        &[
            w.k as u32,
            n as u32,
            entries as u32,
            1,
            g.experts as u32,
            rows as u32,
        ],
        [n.div_ceil(8), entries + rows, 1],
        128,
    );
    true
}

pub(super) fn experts_ordered(
    cmd: &Commands<'_>,
    w: &Weight,
    x: &Buffer,
    ids: &Buffer,
    y: &Buffer,
    entries: usize,
    input_per_entry: bool,
    order: Option<&Buffer>,
) {
    let g = cmd.qwen_geometry();
    assert!(matches!(w.ty, A4G32 | A4G64));
    assert!(w.n.is_multiple_of(g.experts));
    let n = w.n / g.experts;
    assert!(entries > 0 && entries <= MAX_ROWS * g.active && entries.is_multiple_of(g.active));
    assert!(ids.len() >= entries * 4 && y.len() >= entries * n * 4);
    assert!(
        x.len()
            >= (if input_per_entry {
                entries
            } else {
                entries / g.active
            }) * w.k
                * 4
    );
    let buffers = [&w.buffer, x, ids, y, order.unwrap_or(ids)];
    if let Some(order) = order {
        assert!(order.len() >= entries * 4);
    }
    // Same arithmetic, shared compressed loads. Keep sparse/decode and the
    // narrower down contraction on their established vector programs.
    let paired = order.is_some() && entries >= 640 && w.k == 2560 && n == 640;
    cmd.dispatch(
        if paired {
            "q4a_expert4_fast_pair"
        } else {
            match (
                w.k.is_multiple_of(512) && n >= 8 && n.is_multiple_of(8),
                order.is_some(),
            ) {
                (true, true) => "q4a_expert4_fast_ordered",
                (false, true) => "q4a_expert4_ordered",
                // q4a_expert4_fast's arithmetic on the q4a_mvx schedule
                (true, false) => "q4a_expertx_o2u1",
                (false, false) => "q4a_expert4",
            }
        },
        &buffers,
        &[
            w.k as u32,
            n as u32,
            entries as u32,
            u32::from(input_per_entry),
            g.experts as u32,
        ],
        if paired {
            [n.div_ceil(16) * 4, entries.div_ceil(8), 1]
        } else if order.is_some() {
            [n.div_ceil(16) * 8, entries.div_ceil(8), 1]
        } else if w.k.is_multiple_of(512) && n >= 8 && n.is_multiple_of(8) {
            [n.div_ceil(8), entries, 1]
        } else {
            [n.div_ceil(16), entries, 1]
        },
        128,
    );
}

#[cfg(test)]
mod span_tests {
    use super::{
        A4G32, A8G64, MAX_LOGICAL_ROWS, MAX_ROWS, WORKSPACE_BYTES, coalesced_spans, contraction,
    };

    #[test]
    fn dense_coalescing_preserves_contract_and_scratch_bound() {
        let spans = [
            (0, 1, 1),
            (1, 1, 1),
            (2, 1, 1024),
            (3, 255, 1024),
            (258, 256, 1024),
            (514, 512, 1024),
            (1026, 128, 1024),
            (1154, 127, 128),
            (1281, 1, 128),
            (1282, 1, 1),
        ];
        assert_eq!(
            coalesced_spans(10240, 320, A4G32, Some(WORKSPACE_BYTES), &spans).collect::<Vec<_>>(),
            [(0, 2, 1), (2, 1152, 1024), (1154, 128, 128), (1282, 1, 1),]
        );
        assert_eq!(coalesced_spans(10240, 320, A4G32, None, &[]).count(), 0);
        assert_eq!(
            coalesced_spans(10240, 320, A4G32, None, &[(0, 1, 4), (2, 1, 4)]).count(),
            2
        );
    }

    #[test]
    fn unequal_lengths_merge_only_with_the_same_weight_contraction() {
        let spans = [
            (0, 1, 1),
            (1, 17, 700),
            (18, 15, 750),
            (33, 31, 800),
            (64, 64, 1024),
            (128, 31, 900),
            (159, 1, 1),
        ];
        assert_eq!(
            coalesced_spans(10240, 320, A4G32, Some(WORKSPACE_BYTES), &spans).collect::<Vec<_>>(),
            [(0, 1, 1), (1, 63, 800), (64, 95, 1024), (159, 1, 1)]
        );
        assert_eq!(
            coalesced_spans(2560, 6144, A4G32, Some(WORKSPACE_BYTES), &spans).collect::<Vec<_>>(),
            [(0, 1, 1), (1, 158, 1024), (159, 1, 1)]
        );
        for (k, n, ty) in [
            (10240, 320, A4G32),
            (2560, 6144, A4G32),
            (2560, 512, A8G64),
            (10240, 4, A4G32),
            (320, 10240, A4G32),
        ] {
            for a in 1..=MAX_LOGICAL_ROWS {
                for b in 1..=MAX_LOGICAL_ROWS {
                    let rows = [(0, 1, a), (1, 1, b)];
                    let merged =
                        coalesced_spans(k, n, ty, Some(WORKSPACE_BYTES), &rows).collect::<Vec<_>>();
                    assert_eq!(merged.iter().map(|s| s.1).sum::<usize>(), 2);
                    for &(start, count, logical) in &merged {
                        assert!(count <= MAX_ROWS && logical <= MAX_ROWS);
                        let (kind, parts) = contraction(k, n, ty, logical);
                        if kind == 2 && parts > 1 {
                            assert!(count * n * parts * 2 <= WORKSPACE_BYTES);
                        }
                        for s in &rows[start..start + count] {
                            assert_eq!(contraction(k, n, ty, logical), contraction(k, n, ty, s.2));
                        }
                    }
                }
            }
        }
        let rows = [(0, 64, 64), (64, 64, 64)];
        assert_eq!(
            coalesced_spans(10240, 320, A4G32, Some(1 << 20), &rows).count(),
            2
        );
        assert_eq!(
            coalesced_spans(10240, 320, A4G32, Some(WORKSPACE_BYTES), &rows).collect::<Vec<_>>(),
            [(0, 128, 64)]
        );
    }
}
