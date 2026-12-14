//! Text QSA subgraph, not a Generator. Completed four-token indexer blocks
//! are immutable; the raw F32 carry has only four rows. Sparse attention
//! reads selected paged KV directly, never a context-sized dense mask.
use super::geometry::Geometry;
use super::residual::{EPS, WIDTH, load_weight};
use super::{affine, mlx};
use crate::{
    device::{Buffer, Commands, MetalDevice, MetalError, Result},
    weights::Weight,
};
use paddock_models::mapped::MappedGguf;

pub(super) const HEADS: usize = 24;
pub(super) const HD: usize = 256;
pub(super) const Q: usize = HEADS * HD;
pub(super) const KV: usize = 512;
pub(super) const BUDGET: usize = 512;
/// The rope buffer's per-slot header words and slot count (q4b_position:
/// Q4B_ROPE_SLOT / Q4B_ROPE_SLOTS). Batches are at most 64 slots.
const ROPE_SLOT: usize = 16;
const ROPE_SLOTS: usize = 64;
const SPLITS: usize = 4;

pub(super) struct Weights {
    #[cfg(test)]
    layer: usize,
    q: Weight,
    k: Weight,
    v: Weight,
    out: Weight,
    q_norm: Weight,
    k_norm: Weight,
    index_q: Weight,
    index_k: Option<Weight>,
    index_q_norm: Weight,
    index_k_norm: Weight,
}
impl Weights {
    pub(super) fn load_mlx(d: &MetalDevice, s: &mlx::Source, layer: usize) -> Result<Self> {
        if layer >= s.geometry.layers || layer % 4 != 3 {
            return Err(MetalError::Model("not a Flash Next QSA layer".into()));
        }
        let root = format!("{}.layers.{layer}.self_attn", mlx::ROOT);
        let w = |suffix: &str| s.weight(d, &format!("{root}.{suffix}"));
        let index = format!("{root}.indexer.index_qk_proj");
        Ok(Self {
            #[cfg(test)]
            layer,
            q: w("q_proj")?,
            k: w("k_proj")?,
            v: w("v_proj")?,
            out: w("o_proj")?,
            q_norm: w("q_norm.weight")?,
            k_norm: w("k_norm.weight")?,
            index_q: s.weight(d, &index)?,
            index_k: None,
            index_q_norm: w("indexer.q_layernorm.weight")?,
            index_k_norm: w("indexer.k_layernorm.weight")?,
        })
    }
    pub(super) fn load(d: &MetalDevice, map: &MappedGguf, layer: usize) -> Result<Self> {
        if layer >= 48 || layer % 4 != 3 {
            return Err(MetalError::Model("not a Flash Next QSA layer".into()));
        }
        let w = |suffix: &str, dims: &[usize], ty| {
            let name = format!("blk.{layer}.{suffix}");
            let (info, bytes) = map
                .tensor_bytes(&name)
                .map_err(|e| MetalError::Model(e.to_string()))?;
            if info.raw_type != ty
                || (ty == 0
                    && !bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|b| f32::from_le_bytes(*b).is_finite()))
            {
                return Err(MetalError::Model(format!("invalid Flash Next QSA {name}")));
            }
            load_weight(d, map, &name, dims, ty)
        };
        Ok(Self {
            #[cfg(test)]
            layer,
            q: w("attn_q.weight", &[WIDTH, Q * 2], 14)?,
            k: w("attn_k.weight", &[WIDTH, KV], 14)?,
            v: w("attn_v.weight", &[WIDTH, KV], 14)?,
            out: w("attn_output.weight", &[Q, WIDTH], 14)?,
            q_norm: w("attn_q_norm.weight", &[HD], 0)?,
            k_norm: w("attn_k_norm.weight", &[HD], 0)?,
            index_q: w("indexer.q_proj.weight", &[WIDTH, 512], 30)?,
            index_k: Some(w("indexer.k_proj.weight", &[WIDTH, 128], 30)?),
            index_q_norm: w("indexer.q_norm.weight", &[128], 0)?,
            index_k_norm: w("indexer.k_norm.weight", &[128], 0)?,
        })
    }
}
fn project(cmd: &Commands<'_>, w: &Weight, x: &Buffer, y: &Buffer, rows: usize) {
    if affine::is_affine(w.ty) {
        return affine::project(cmd, w, x, y, rows);
    }
    if w.ty == 14 {
        crate::projection::project(cmd, &[(w, y)], x, rows);
    } else {
        let (name, c, r) = if rows <= 8 {
            ("linear", 4, 1)
        } else {
            ("q4s_bf16_mm", 32, 32)
        };
        cmd.dispatch(
            name,
            &[&w.buffer, x, y],
            &[w.k as u32, w.n as u32, rows as u32, 30, 1f32.to_bits()],
            [w.n.div_ceil(c), rows.div_ceil(r), 1],
            128,
        );
    }
}

#[derive(Debug)]
pub(super) struct Plan {
    meta: Vec<u32>,
    lengths: Vec<usize>,
    blocks: usize,
    /// Explicit (t, h, w) of every row and of its pooled block's first row,
    /// two uint4 a row, for a pass holding picture-prompt rows.
    rope: Option<Vec<u32>>,
}
impl Plan {
    pub(super) fn new(
        rows: &[(usize, usize)],
        lengths: &[usize],
        capacity: usize,
        context: usize,
    ) -> Result<Self> {
        if rows.is_empty() || rows.len() > capacity {
            return Err(MetalError::Model("QSA empty/oversized batch".into()));
        }
        let mut p = Self {
            meta: vec![],
            lengths: lengths.to_vec(),
            blocks: 0,
            rope: None,
        };
        let mut seen = vec![false; lengths.len()];
        let mut first = 0;
        while first < rows.len() {
            let slot = rows[first].0;
            if slot >= lengths.len() || seen[slot] {
                return Err(MetalError::Model("QSA invalid/repeated slot span".into()));
            }
            seen[slot] = true;
            let end = rows[first..]
                .iter()
                .position(|r| r.0 != slot)
                .map_or(rows.len(), |i| first + i);
            for &(s, pos) in &rows[first..end] {
                if pos != p.lengths[s] || pos >= context {
                    return Err(MetalError::Model("QSA invalid position/context".into()));
                }
                p.lengths[s] += 1;
                p.blocks = p.blocks.max((pos + 1) / 4);
                p.meta
                    .extend([s as u32, pos as u32, first as u32, end as u32]);
            }
            first = end;
        }
        Ok(p)
    }
    /// Stage explicit rope positions: per row, its own (t, h, w) and its
    /// pooled index block's first row's (q4b_position). Only a pass holding
    /// rows before some slot's picture tail needs them.
    pub(super) fn set_rope(&mut self, rows: &[[[u32; 3]; 2]]) -> Result<()> {
        if rows.len() * 4 != self.meta.len() {
            return Err(MetalError::Model(
                "QSA rope rows differ from the pass".into(),
            ));
        }
        self.rope = Some(
            rows.iter()
                .flat_map(|[a, b]| [a[0], a[1], a[2], 0, b[0], b[1], b[2], 0])
                .collect(),
        );
        Ok(())
    }
    /// Every sequence in the batch has exactly one row (a decode pass).
    fn singles(&self) -> bool {
        self.meta.chunks_exact(4).all(|m| m[3] == m[2] + 1)
    }
}

/// Persistent QSA data only. KV is physically paged; pooled indexer keys
/// and the four-row carry are logically addressed per slot.
pub(super) struct Cache {
    pub(super) keys: Buffer,
    pub(super) values: Buffer,
    pub(super) pooled: Buffer,
    pub(super) ring: Buffer,
}
impl Cache {
    pub(super) fn bytes(slots: usize, pages: usize) -> usize {
        slots * pages * 16 * KV * 2 * 2 + slots * pages * 4 * 128 * 4 + slots * 512 * 4
    }
    pub(super) fn new(d: &MetalDevice, slots: usize, pages: usize) -> Result<Self> {
        Ok(Self {
            keys: d.alloc(slots * pages * 16 * KV * 2)?,
            values: d.alloc(slots * pages * 16 * KV * 2)?,
            pooled: d.alloc(slots * pages * 4 * 128 * 4)?,
            ring: d.alloc(slots * 512 * 4)?,
        })
    }
    // No stale KV can be read after a reset: lengths are zero and every
    // causally visible token is written before attention. Clear logical carry.
    pub(super) fn reset(&self, cmd: &Commands<'_>, slot: usize, pages: usize) {
        for (b, n) in [(&self.ring, 512), (&self.pooled, pages * 4 * 128)] {
            cmd.dispatch(
                "nemo_state_copy",
                &[b],
                &[n as u32, slot as u32, u32::MAX],
                [n.div_ceil(256), 1, 1],
                256,
            );
        }
    }
    #[cfg(test)]
    fn copy(&self, cmd: &Commands<'_>, pages: &Buffer, p: &[u32]) {
        cmd.dispatch(
            "q4s_copy",
            &[&self.keys, &self.values, &self.pooled, &self.ring, pages],
            p,
            [((p[7] as usize * KV).max(512)).div_ceil(256), 1, 1],
            256,
        );
    }
}
pub(super) struct Workspace {
    compact_capacity: usize,
    slots: usize,
    pages_per_slot: usize,
    blocks: usize,
    pub(super) pages: Buffer,
    meta: Buffer,
    qg: Buffer,
    k: Buffer,
    v: Buffer,
    pub(super) query: Buffer,
    pub(super) index_query: Buffer,
    pub(super) raw: Buffer,
    pub(super) scores: Buffer,
    pub(super) selected: Buffer,
    pub(super) counts: Buffer,
    pub(super) attn: Buffer,
    scratch: Buffer,
    parts: Buffer,
    /// Slot rope headers, then a pass's staged rows (q4b_position).
    rope: Buffer,
}
#[cfg(test)]
thread_local! {
    pub(super) static LOCAL_ATTENTION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static PADDED_ATTENTION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static GATHER_ATTENTION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static VALUE_PITCH_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static DIRECT_RUNS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static VALUE_AHEAD_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static DECODE_TILES_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static TAIL_TILES_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static M8_ATTENTION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// q4s_score_rows8 for prompt passes (eight rows share each key tile).
    pub(super) static SCORE_ROWS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static SCORE_DEC_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static DECODE_PROLOGUE_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static GROUPED_ATTENTION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static ROWS_ATTENTION_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}
impl Workspace {
    fn partition_units(capacity: usize, slots: usize, mlx: bool) -> usize {
        if mlx && capacity > slots * 8 {
            // One partition for every row; only <=8-row logical spans need
            // three more. Slot-local tails avoid prefix sums or a GPU->CPU
            // dependency and preserve the existing four-part decode order.
            capacity + slots * 8 * (SPLITS - 1)
        } else {
            capacity * SPLITS
        }
    }
    #[cfg(test)]
    pub(super) fn mlx_bytes(capacity: usize, slots: usize, pages: usize) -> usize {
        Self::mlx_bytes_for(Geometry::FLASH, capacity, slots, pages)
    }

    pub(super) fn mlx_bytes_for(g: Geometry, capacity: usize, slots: usize, pages: usize) -> usize {
        Self::bytes_for(g, capacity, slots, pages)
            - (capacity * SPLITS - Self::partition_units(capacity, slots, true))
                * (2 * 8192 + g.heads * 258)
                * 4
    }
    #[cfg(test)]
    pub(super) fn bytes(capacity: usize, slots: usize, pages: usize) -> usize {
        Self::bytes_for(Geometry::FLASH, capacity, slots, pages)
    }

    pub(super) fn bytes_for(g: Geometry, capacity: usize, slots: usize, pages: usize) -> usize {
        slots * pages * 4
            + Self::rope_words(capacity) * 4
            + capacity
                * 4
                * (4 + g.query() * 2
                    + KV * 2
                    + g.query()
                    + 512
                    + 128
                    + pages * 4
                    + BUDGET
                    + 1
                    + g.query()
                    + 2 * SPLITS * 8192
                    + g.heads * SPLITS * 258)
    }
    fn rope_words(capacity: usize) -> usize {
        ROPE_SLOTS * ROPE_SLOT + capacity * 8
    }
    pub(super) fn new(
        d: &MetalDevice,
        capacity: usize,
        slots: usize,
        pages: usize,
    ) -> Result<Self> {
        Self::new_inner(d, capacity, slots, pages, false)
    }
    pub(super) fn new_mlx(
        d: &MetalDevice,
        capacity: usize,
        slots: usize,
        pages: usize,
    ) -> Result<Self> {
        Self::new_inner(d, capacity, slots, pages, true)
    }
    fn new_inner(
        d: &MetalDevice,
        capacity: usize,
        slots: usize,
        pages: usize,
        mlx: bool,
    ) -> Result<Self> {
        let g = d.qwen_geometry();
        let blocks = pages * 4;
        let units = Self::partition_units(capacity, slots, mlx);
        // Diagnostic owners use this nonidentity mapping. The model replaces
        // it with its engine pool's block tables before each whole walk.
        let table: Vec<u32> = (0..slots * pages).rev().map(|i| i as u32).collect();
        Ok(Self {
            compact_capacity: if mlx && capacity > slots * 8 {
                capacity
            } else {
                0
            },
            slots,
            pages_per_slot: pages,
            blocks,
            pages: d.upload(
                &table
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            meta: d.alloc(capacity * 4 * 4)?,
            qg: d.alloc(capacity * g.query() * 2 * 4)?,
            k: d.alloc(capacity * KV * 4)?,
            v: d.alloc(capacity * KV * 4)?,
            query: d.alloc(capacity * g.query() * 4)?,
            index_query: d.alloc(capacity * 512 * 4)?,
            raw: d.alloc(capacity * 128 * 4)?,
            scores: d.alloc(capacity * blocks * 4)?,
            selected: d.alloc(capacity * BUDGET * 4)?,
            counts: d.alloc(capacity * 4)?,
            attn: d.alloc(capacity * g.query() * 4)?,
            scratch: d.alloc(units * 2 * 8192 * 4)?,
            parts: d.alloc(units * g.heads * 258 * 4)?,
            // Every slot starts as text: delta 0, tail 0.
            rope: d.upload(&vec![0u8; Self::rope_words(capacity) * 4])?,
        })
    }
    /// A slot's rope header: past `tail` its rows turn by KV position plus
    /// `delta`; `last` is the (t, h, w) of rows tail-3..tail-1 (q4b_position).
    /// Written at admission, never while a pass is in flight.
    pub(super) fn set_slot_rope(&self, slot: usize, delta: i32, tail: usize, last: [[u32; 3]; 3]) {
        assert!(slot < self.slots && slot < ROPE_SLOTS);
        let mut header = [0u32; ROPE_SLOT];
        header[0] = delta as u32;
        header[1] = tail as u32;
        for (i, r) in last.iter().enumerate() {
            header[2 + i * 3..5 + i * 3].copy_from_slice(r);
        }
        // SAFETY: the model's walks are synchronous and the decode pipe
        // refuses admission; no GPU work reads this slot's header now.
        unsafe { self.rope.write_u32_at(slot * ROPE_SLOT, &header) }
    }
    fn p(&self, rows: usize) -> [u32; 5] {
        [
            self.pages_per_slot as u32,
            self.blocks as u32,
            rows as u32,
            self.slots as u32,
            if rows <= 8 { 4 } else { 1 },
        ]
    }
    pub(super) fn stage(&self, plan: &Plan) {
        unsafe {
            self.meta.write_u32(&plan.meta);
            if let Some(rope) = &plan.rope {
                self.rope.write_u32_at(ROPE_SLOTS * ROPE_SLOT, rope);
            }
        }
    }
    /// Host-written per-pass control buffers (see deltanet::Workspace).
    pub(super) fn control_mut(&mut self) -> [&mut Buffer; 2] {
        [&mut self.pages, &mut self.meta]
    }
    /// With `commit`, the output projection may also commit the HC
    /// residual in its epilogue (affine::project_commit); true if it did.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        cmd: &Commands<'_>,
        w: &Weights,
        cache: &Cache,
        plan: &Plan,
        x: &Buffer,
        out: &Buffer,
        commit: Option<&affine::Commit<'_>>,
    ) -> bool {
        self.encode_inner(cmd, w, cache, plan, x, Some(out), commit)
    }

    /// Populate exactly the same persistent state without evaluating dead
    /// queries or attention outputs. Only the terminal MLX layer may use this,
    /// and only when no caller (including a draft head) consumes its hidden rows.
    pub(super) fn encode_cache(
        &self,
        cmd: &Commands<'_>,
        w: &Weights,
        cache: &Cache,
        plan: &Plan,
        x: &Buffer,
        bad: &Buffer,
    ) {
        assert!(affine::is_affine(w.q.ty));
        self.encode_inner(cmd, w, cache, plan, x, None, None);
        let n = plan.meta.len() / 4;
        cmd.dispatch(
            "q4b_cache_finite",
            &[
                &cache.keys,
                &cache.values,
                &self.raw,
                &cache.pooled,
                &self.meta,
                &self.pages,
                bad,
            ],
            &self.p(n),
            [(n * KV).div_ceil(256), 1, 1],
            256,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner(
        &self,
        cmd: &Commands<'_>,
        w: &Weights,
        cache: &Cache,
        plan: &Plan,
        x: &Buffer,
        out: Option<&Buffer>,
        commit: Option<&affine::Commit<'_>>,
    ) -> bool {
        let g = cmd.qwen_geometry();
        let n = plan.meta.len() / 4;
        let mlx = affine::is_affine(w.q.ty);
        let staged = u32::from(plan.rope.is_some());
        let mut p = self.p(n);
        if mlx {
            // Storage/dispatch stride stays fixed. Each MLX sequence elects
            // its own split count on GPU; neighbours cannot change rounding.
            p[4] = SPLITS as u32;
        }
        // Decode rows: every needed projection in one q4a_mvx_set launch
        // when each would take the per-row vector schedule anyway.
        let mut planes = Vec::with_capacity(5);
        if out.is_some() {
            planes.push((&w.q, &self.qg));
        }
        planes.extend([(&w.k, &self.k), (&w.v, &self.v)]);
        match &w.index_k {
            Some(index_k) => {
                if out.is_some() {
                    planes.push((&w.index_q, &self.index_query));
                }
                planes.push((index_k, &self.raw));
            }
            None => planes.push((&w.index_q, &self.scratch)),
        }
        let joined = mlx && affine::project_vector_set(cmd, &planes, x, n);
        if !joined {
            for &(w, y) in &planes {
                project(cmd, w, x, y, n);
            }
        }
        #[cfg(test)]
        let prologue = DECODE_PROLOGUE_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let prologue = true;
        let fused = prologue && mlx && w.index_k.is_none() && plan.singles() && out.is_some();
        if fused {
            // Decode: index split, the three norm/ropes, store, pool and ring
            // commit as roles of one launch (q4b_qsa_decode_prologue).
            cmd.dispatch(
                "q4b_qsa_decode_prologue",
                &[
                    &self.qg,
                    &w.q_norm.buffer,
                    &self.query,
                    &self.k,
                    &w.k_norm.buffer,
                    &self.scratch,
                    &w.index_q_norm.buffer,
                    &self.index_query,
                    &self.v,
                    &self.meta,
                    &self.pages,
                    &cache.keys,
                    &cache.values,
                    &cache.ring,
                    &w.index_k_norm.buffer,
                    &cache.pooled,
                    &self.rope,
                ],
                &[&p[..5], &[g.heads as u32, EPS.to_bits(), staged]].concat(),
                [g.heads + 8, n, 1],
                32,
            );
        } else {
            if w.index_k.is_none() {
                // The checkpoint fuses Q/K index rows. Splitting its compressed
                // weights would change shape-dependent prefill reductions.
                // Reuse dead attention scratch for the fused projection result.
                cmd.dispatch(
                    "q4b_index_split",
                    &[&self.scratch, &self.index_query, &self.raw],
                    &[n as u32],
                    [(n * 640).div_ceil(256), 1, 1],
                    256,
                );
            }
            for (needed, x, w, y, width, heads, stride) in [
                (
                    out.is_some(),
                    &self.qg,
                    &w.q_norm,
                    &self.query,
                    256,
                    g.heads as u32,
                    512,
                ),
                (true, &self.k, &w.k_norm, &self.k, 256, 2, 256),
                (
                    out.is_some(),
                    &self.index_query,
                    &w.index_q_norm,
                    &self.index_query,
                    128,
                    4,
                    128,
                ),
            ] {
                if !needed {
                    continue;
                }
                if mlx {
                    cmd.dispatch(
                        "q4b_norm_rope",
                        &[x, &w.buffer, &self.meta, y, &self.rope],
                        &[width, heads, stride, heads * stride, EPS.to_bits(), staged],
                        [heads as usize, n, 1],
                        32,
                    );
                } else {
                    cmd.dispatch(
                        "q4s_norm_rope",
                        &[x, &w.buffer, &self.meta, y],
                        &[width, heads, stride, heads * stride, EPS.to_bits()],
                        [heads as usize, n, 1],
                        32,
                    );
                }
            }
            cmd.dispatch(
                if mlx { "q4b_store" } else { "q4s_store" },
                &[
                    &self.k,
                    &self.v,
                    &self.meta,
                    &self.pages,
                    &cache.keys,
                    &cache.values,
                ],
                &p,
                [(n * KV).div_ceil(256), 1, 1],
                256,
            );
            if mlx {
                cmd.dispatch(
                    "q4b_pool",
                    &[
                        &self.raw,
                        &cache.ring,
                        &w.index_k_norm.buffer,
                        &self.meta,
                        &cache.pooled,
                        &self.rope,
                    ],
                    &[&p[..], &[staged]].concat(),
                    [n, 1, 1],
                    32,
                );
            } else {
                cmd.dispatch(
                    "q4s_pool",
                    &[
                        &self.raw,
                        &cache.ring,
                        &w.index_k_norm.buffer,
                        &self.meta,
                        &cache.pooled,
                    ],
                    &p,
                    [n, 1, 1],
                    32,
                );
            }
            cmd.dispatch(
                "q4s_ring_commit",
                &[&self.raw, &cache.ring, &self.meta],
                &p,
                [(n * 128).div_ceil(256), 1, 1],
                256,
            );
        }
        let Some(out) = out else { return false };
        if plan.blocks > 512 {
            #[cfg(test)]
            let shared_rows = SCORE_ROWS_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let shared_rows = true;
            // Prompt rows: eight consecutive rows share each key tile (same
            // scores). Decode rows are usually different sequences.
            let rows8 = shared_rows && n >= 16 && cmd.tensor_accelerated();
            // Other rows: one FMA chain per lane, the same scores in one load
            // round (q4s_score_dec).
            #[cfg(test)]
            let single = SCORE_DEC_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let single = true;
            cmd.dispatch(
                if rows8 {
                    "q4s_score_rows8"
                } else if single {
                    "q4s_score_dec"
                } else {
                    "q4s_score"
                },
                &[&self.index_query, &cache.pooled, &self.meta, &self.scores],
                &p,
                [
                    plan.blocks.div_ceil(32),
                    if rows8 { n.div_ceil(8) } else { n },
                    1,
                ],
                128,
            );
        }
        cmd.dispatch(
            "q4s_select",
            &[&self.scores, &self.meta, &self.selected, &self.counts],
            &p,
            [n, 1, 1],
            256,
        );
        let mut attention_params = [
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            0,
            0,
            self.compact_capacity as u32,
        ];
        let logical_rows = if mlx { cmd.projection_rows() } else { None };
        if let Some(logical_rows) = logical_rows {
            // The mask is bounded host scheduling metadata, not GPU state.
            // Preserve serial QSA partitioning when a logical prefill chunk
            // is sliced down to a few physical rows by the shared scheduler.
            let mut mask = [0u32; 2];
            for &(start, _, count) in logical_rows {
                let slot = plan.meta[start * 4] as usize;
                if count <= 8 {
                    mask[slot / 32] |= 1 << (slot % 32);
                }
            }
            attention_params[5..7].copy_from_slice(&mask);
        } else if self.compact_capacity != 0 {
            for row in plan.meta.chunks_exact(4) {
                if row[3] - row[2] <= 8 {
                    attention_params[5 + row[0] as usize / 32] |= 1 << (row[0] % 32);
                }
            }
        }
        // Local BF16 staging is lossless for this BF16 cache. Keep F32
        // queries/probabilities/partials and the existing logical split mask.
        // Padding the two on-chip tensor pitches avoids the power-of-two
        // transposed layout. Arithmetic and logical partitioning are unchanged.
        let local_attention =
            mlx && self.compact_capacity != 0 && cmd.tensor_accelerated() && n <= 64;
        #[cfg(test)]
        let local_attention = local_attention && LOCAL_ATTENTION_FOR_TEST.with(|v| v.get());
        let padded_attention = mlx && self.compact_capacity != 0 && cmd.tensor_accelerated();
        #[cfg(test)]
        let padded_attention = padded_attention
            && PADDED_ATTENTION_FOR_TEST.with(|v| v.get())
            && LOCAL_ATTENTION_FOR_TEST.with(|v| v.get());
        // Share sparse/page addressing across each SIMD group and reuse it
        // for K/V. Wider loads retain the exact same padded BF16 tensors.
        let gather_attention = padded_attention;
        #[cfg(test)]
        let gather_attention = gather_attention && GATHER_ATTENTION_FOR_TEST.with(|v| v.get());
        let value_pitch = gather_attention;
        #[cfg(test)]
        let value_pitch = value_pitch && VALUE_PITCH_FOR_TEST.with(|v| v.get());
        #[cfg(test)]
        let direct = value_pitch && DIRECT_RUNS_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let direct = value_pitch;
        // The measured opportunity is dense prompt attention. Do not add
        // the run election to singleton decode or wholly sparse long tails.
        // A mixed call still checks physical contiguity separately per row.
        let direct = direct && n > 8 && plan.meta.chunks_exact(4).any(|m| m[1] < 2048);
        // Diagnostic only: synthetic GPU gains did not survive repeated
        // agent serving against a fresh native control. Keep production on
        // its existing route until real-workload decode costs qualify it.
        #[cfg(test)]
        let ahead = value_pitch
            && !direct
            && (n >= 128 || (n <= 8 && plan.meta.chunks_exact(4).all(|m| m[1] >= 512)))
            && VALUE_AHEAD_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let ahead = false;
        // Fill more GPU groups for small Qwen4 batches by partitioning only
        // output channels. Every slice retains the same key tiles, softmax,
        // logical split mask and join; mixed admission cannot change logits.
        let channel_slices = if g.qwen4() && value_pitch && n <= 8 {
            if n <= 4 { 4 } else { 2 }
        } else {
            1
        };
        // Long small-batch decode: scores, softmax and values as separate
        // launches (encode_decode_tiles), bit-identical partials. Isolated
        // at 2051 visible tokens: 1 row 102 -> 38 us, 4 rows 132 -> 67 us,
        // 8 rows 161 -> 100 us. Below ~512 tokens the one-kernel channel
        // slices are faster (19.5 vs 22.4 us at 128).
        let tiles = plan
            .meta
            .chunks_exact(4)
            .map(|m| {
                let visible = m[1] as usize + 1;
                ((visible / 4).min(512) * 4 + visible % 4).div_ceil(32)
            })
            .max()
            .unwrap_or(0);
        #[cfg(test)]
        let decode_tiles = DECODE_TILES_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let decode_tiles = true;
        // Short sparse prompt tails (9..=160 rows, e.g. the assistant-header
        // pass after a prefix-cache cut, one per prompt of a concurrent
        // burst) take the same launches: the rows route runs one SIMD group
        // per (row, KV head) over every tile. 14 rows at ~4000 tokens:
        // 1174 -> ~145 us per layer; 64 rows 1294 -> 514, 128 rows
        // 1318 -> 939; even at 192 (qwen4_attention_channels_cost).
        #[cfg(test)]
        let tail_tiles = TAIL_TILES_FOR_TEST.with(|v| v.get());
        #[cfg(not(test))]
        let tail_tiles = true;
        let tail_tiles =
            tail_tiles && g.qwen4() && value_pitch && !direct && (9..=160).contains(&n);
        let decode_tiles = decode_tiles
            && (channel_slices > 1 || tail_tiles)
            && tiles >= 16
            && attention_params[4] == 4
            && self.scratch.len() >= n * DECODE_SHEET_FLOATS * 4;
        if decode_tiles {
            encode_decode_tiles(
                cmd,
                [
                    &self.query,
                    &cache.keys,
                    &cache.values,
                    &self.meta,
                    &self.pages,
                    &self.selected,
                    &self.counts,
                    &self.scratch,
                    &self.parts,
                ],
                &attention_params,
                n,
                tiles,
                -32,
            );
        } else {
            // Qwen4 has 8 query heads per KV head: M=8 TensorOps instead of
            // 16 padded rows, bit-identical partials (qsa_tests). The Flash
            // geometry (12 heads) keeps the 16-row kernels.
            #[cfg(test)]
            let m8 = g.qwen4() && M8_ATTENTION_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let m8 = g.qwen4();
            // Dense prompt rows: two consecutive tokens of a sequence share
            // each K/V tile in one M=16 contraction (q4p_attention_group2),
            // halving the cache traffic that bounds the single-row route.
            // Bit-identical partials (qsa_tests); 1024 rows at 1024..2047:
            // 3.40 -> 2.64 ms. Queries are packed per KV head into the
            // scratch binding, dead here (the direct route never reads it).
            #[cfg(test)]
            let grouped = GROUPED_ATTENTION_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let grouped = true;
            let grouped = grouped
                && direct
                && m8
                && channel_slices == 1
                && self.scratch.len() >= n.next_multiple_of(8) * g.query() * 4;
            // Sparse prompt rows: one SIMD group per (row, KV head), K/V
            // read straight into cooperative operands, no threadgroup staging.
            // Bit-identical partials (qsa_tests); 1024 rows x 2051 sparse
            // tokens: 8.1 -> 5.2 ms.
            #[cfg(test)]
            let rows = ROWS_ATTENTION_FOR_TEST.with(|v| v.get());
            #[cfg(not(test))]
            let rows = true;
            let rows_route =
                rows && !grouped && channel_slices == 1 && !direct && value_pitch && !ahead && m8;
            if grouped {
                cmd.dispatch(
                    "q4p_pack_query",
                    &[&self.query, &self.scratch],
                    &[n as u32],
                    [(n.next_multiple_of(8) * g.query()).div_ceil(256), 1, 1],
                    256,
                );
                cmd.dispatch(
                    "q4p_attention_group2",
                    &[
                        &self.query,
                        &cache.keys,
                        &cache.values,
                        &self.meta,
                        &self.pages,
                        &self.selected,
                        &self.counts,
                        &self.scratch,
                        &self.parts,
                    ],
                    &attention_params,
                    [2, n.div_ceil(2), 2 * p[4] as usize],
                    128,
                );
            } else {
                cmd.dispatch(
                    if channel_slices == 4 && m8 {
                        "q4b_attention_channels64_m8"
                    } else if channel_slices == 4 {
                        "q4b_attention_channels64"
                    } else if channel_slices == 2 && m8 {
                        "q4b_attention_channels128_m8"
                    } else if channel_slices == 2 {
                        "q4b_attention_channels128"
                    } else if direct && m8 {
                        "q4b_attention_direct_runs_m8"
                    } else if direct {
                        "q4b_attention_direct_runs"
                    } else if rows_route {
                        "q4b_attention_rows_m8"
                    } else if value_pitch && !ahead && m8 {
                        "q4b_attention_local_m8"
                    } else if ahead {
                        "q4b_attention_value_ahead8"
                    } else if value_pitch {
                        "q4b_attention_local_vpad1"
                    } else if gather_attention {
                        "q4b_attention_local_gather"
                    } else if padded_attention {
                        "q4b_attention_local_pad"
                    } else if local_attention {
                        "q4b_attention_local"
                    } else if self.compact_capacity != 0 {
                        assert!(mlx, "compact workspace is MLX-only");
                        "q4b_attention_compact"
                    } else if logical_rows.is_some() {
                        "q4b_attention_contract"
                    } else if mlx {
                        "q4b_attention"
                    } else {
                        "q4s_attention"
                    },
                    &[
                        &self.query,
                        &cache.keys,
                        &cache.values,
                        &self.meta,
                        &self.pages,
                        &self.selected,
                        &self.counts,
                        &self.scratch,
                        &self.parts,
                    ],
                    &attention_params,
                    if rows_route {
                        // One SIMD group per (row, KV head), four per group.
                        [n.div_ceil(2), 1, p[4] as usize]
                    } else {
                        [2 * channel_slices, n, p[4] as usize]
                    },
                    128,
                );
            }
        }
        if self.compact_capacity != 0 {
            cmd.dispatch(
                "q4b_join_gate_compact",
                &[&self.parts, &self.qg, &self.attn, &self.meta],
                &attention_params,
                [n * g.heads, 1, 1],
                32,
            );
        } else {
            cmd.dispatch(
                if mlx {
                    "q4b_join_gate"
                } else {
                    "q4s_join_gate"
                },
                &[&self.parts, &self.qg, &self.attn],
                &p,
                [n * g.heads, 1, 1],
                32,
            );
        }
        let committed = mlx
            && commit.is_some_and(|c| affine::project_commit(cmd, &w.out, &self.attn, out, n, c));
        if !committed {
            project(cmd, &w.out, &self.attn, out, n);
        }
        committed
    }
}

/// Sheet words per decode row for `encode_decode_tiles`: probabilities and
/// corrections for two KV heads and up to 65 32-token tiles, then the tiles'
/// physical token indices.
pub(super) const DECODE_SHEET_FLOATS: usize = 2 * 65 * (512 + 16) + 65 * 32;

/// Decode attention as scores / softmax / values launches with the exact
/// arithmetic and partials of q4b_attention_local_vpad1 (and its channel
/// slices). `buffers` are the attention kernel's nine bindings; the sheet is
/// the scratch binding, dead at this point. `tiles` bounds the 32-token
/// tiles of the longest row; `width` is the value slice (32, 64 or 128).
pub(super) fn encode_decode_tiles(
    cmd: &Commands<'_>,
    buffers: [&Buffer; 9],
    params: &[u32; 8],
    rows: usize,
    tiles: usize,
    width: isize,
) {
    let [
        query,
        keys,
        values,
        meta,
        pages,
        selected,
        counts,
        sheet,
        parts,
    ] = buffers;
    assert!(
        (1..=65).contains(&tiles)
            && matches!(width.abs(), 32 | 64 | 128)
            && params[2] as usize == rows
            && params[4] == 4
            && sheet.len() >= rows * DECODE_SHEET_FLOATS * 4
    );
    cmd.dispatch(
        "q4b_decode_scores",
        &[query, keys, meta, pages, selected, counts, sheet],
        params,
        [2, rows, tiles],
        128,
    );
    cmd.dispatch(
        "q4b_decode_softmax",
        &[sheet, meta, counts, parts],
        params,
        [2, rows, 4],
        128,
    );
    cmd.dispatch(
        match width {
            32 => "q4b_decode_values32",
            64 => "q4b_decode_values64",
            128 => "q4b_decode_values128",
            -32 => "q4b_decode_rows32",
            -64 => "q4b_decode_rows64",
            _ => "q4b_decode_rows128",
        },
        &[values, meta, pages, selected, counts, sheet, parts],
        params,
        [2 * 256 / width.unsigned_abs(), rows, 4],
        128,
    );
}

/// Test wrapper around the same shared workspace encoder as the full model.
#[cfg(test)]
pub(super) struct State {
    layer: usize,
    capacity: usize,
    context: usize,
    pub(super) lengths: Vec<usize>,
    poisoned: bool,
    pub(super) cache: Cache,
    pub(super) scratch: Workspace,
}
#[cfg(test)]
impl State {
    #[cfg(test)]
    pub(super) fn bytes(capacity: usize, slots: usize, context: usize) -> Result<usize> {
        if !(1..=128).contains(&capacity)
            || !(1..=64).contains(&slots)
            || !(1..=262144).contains(&context)
        {
            return Err(MetalError::Model("QSA invalid rows/slots/context".into()));
        }
        let pages = context.div_ceil(16);
        Ok(Cache::bytes(slots, pages) + Workspace::bytes(capacity, slots, pages))
    }
    pub(super) fn new(
        d: &MetalDevice,
        w: &Weights,
        capacity: usize,
        slots: usize,
        context: usize,
    ) -> Result<Self> {
        Self::bytes(capacity, slots, context)?;
        let pages = context.div_ceil(16);
        let mut s = Self {
            layer: w.layer,
            capacity,
            context,
            lengths: vec![0; slots],
            poisoned: false,
            cache: Cache::new(d, slots, pages)?,
            scratch: Workspace::new(d, capacity, slots, pages)?,
        };
        for slot in 0..slots {
            s.reset(d, slot)?;
        }
        Ok(s)
    }
    fn healthy(&self) -> Result<()> {
        if self.poisoned {
            Err(MetalError::Model(
                "QSA state poisoned; reload required".into(),
            ))
        } else {
            Ok(())
        }
    }
    pub(super) fn reset(&mut self, d: &MetalDevice, slot: usize) -> Result<()> {
        self.copy_impl(d, slot, slot, true)
    }
    pub(super) fn copy_slot(
        &mut self,
        d: &MetalDevice,
        source: usize,
        target: usize,
    ) -> Result<()> {
        self.copy_impl(d, source, target, false)
    }
    fn copy_impl(
        &mut self,
        d: &MetalDevice,
        source: usize,
        target: usize,
        reset: bool,
    ) -> Result<()> {
        self.healthy()?;
        if source >= self.lengths.len()
            || target >= self.lengths.len()
            || (!reset && source == target)
        {
            return Err(MetalError::Model("QSA invalid reset/copy slot".into()));
        }
        let len = if reset {
            self.scratch.pages_per_slot * 16
        } else {
            self.lengths[source]
        };
        let mut p = self.scratch.p(0).to_vec();
        p.extend([source as u32, target as u32, len as u32, reset as u32]);
        self.poisoned = true;
        let cmd = d.begin()?;
        self.cache.copy(&cmd, &self.scratch.pages, &p);
        cmd.submit()?.wait()?;
        self.lengths[target] = if reset { 0 } else { self.lengths[source] };
        self.poisoned = false;
        Ok(())
    }
    pub(super) fn run(
        &mut self,
        d: &MetalDevice,
        w: &Weights,
        rows: &[(usize, usize)],
        x: &Buffer,
        out: &Buffer,
    ) -> Result<()> {
        self.healthy()?;
        let plan = Plan::new(rows, &self.lengths, self.capacity, self.context)?;
        if self.layer != w.layer
            || x.len() < rows.len() * d.qwen_geometry().width * 4
            || out.len() < rows.len() * d.qwen_geometry().width * 4
        {
            return Err(MetalError::Model("QSA invalid layer/input/output".into()));
        }
        self.scratch.stage(&plan);
        self.poisoned = true;
        let cmd = d.begin()?;
        self.scratch
            .encode(&cmd, w, &self.cache, &plan, x, out, None);
        cmd.submit()?.wait()?;
        // This is GPU validation status, never host scoring/selection.
        if unsafe { self.scratch.counts.read_u32(rows.len()) }
            .iter()
            .any(|&n| n > 512)
        {
            return Err(MetalError::Model(
                "QSA nonfinite indexer score; state poisoned".into(),
            ));
        }
        self.lengths = plan.lengths;
        self.poisoned = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whole_plan_rejects_bad_later_rows_and_partial_slot_reentry() {
        let lengths = [0, 2047, 0, 0];
        let p = Plan::new(&[(1, 2047), (1, 2048), (2, 0)], &lengths, 8, 4096).unwrap();
        assert_eq!(p.lengths, [0, 2049, 1, 0]);
        assert_eq!(p.blocks, 512);
        assert_eq!(p.meta, [1, 2047, 0, 2, 1, 2048, 0, 2, 2, 0, 2, 3]);
        for rows in [
            vec![],
            vec![(4, 0)],
            vec![(0, 0), (1, 2048)],
            vec![(0, 0), (1, 2047), (0, 1)],
            vec![(0, 0), (0, usize::MAX)],
        ] {
            assert!(Plan::new(&rows, &lengths, 128, 4096).is_err());
        }
        assert!(Plan::new(&[(0, 0), (0, 1)], &lengths, 1, 4096).is_err());
        assert!(Plan::new(&[(1, 2047)], &lengths, 1, 2047).is_err());
        for (r, s, c) in [
            (0, 1, 1),
            (129, 1, 1),
            (1, 0, 1),
            (1, 65, 1),
            (1, 1, 0),
            (1, 1, 262145),
        ] {
            assert!(State::bytes(r, s, c).is_err());
        }
    }
}
