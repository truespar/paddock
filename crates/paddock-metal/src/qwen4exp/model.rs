//! Whole-model ownership. Lengths and scheduler progress are committed only
//! after one complete GPU walk and its accumulated validation status succeed.
use super::geometry::Geometry;
use super::{FlashNextPlan, deltanet, moe, ple, qsa, residual};
use crate::{
    device::{Buffer, MetalDevice, MetalError, Result},
    weights::Weight,
};
use paddock_engine::kv_pool::{BLOCK_TOKENS, BlockTable, KvPool};
use paddock_models::mapped::MappedGguf;
#[cfg(test)]
use residual::WIDE;
use residual::{Ahead, HyperConnection, WIDTH};
use std::{collections::VecDeque, path::Path};

mod forward;
mod mlx_load;
mod multimodal;
mod pipe;
mod prefix;
mod prompt;
#[cfg(test)]
mod qwen4_tests;
mod serving;
#[cfg(test)]
mod tests;

const VOCAB: usize = 248320;
const CHUNK: usize = 128;
const MLX_CHUNK: usize = 1024;
enum Mixer {
    Delta(deltanet::Weights, deltanet::Cache),
    Qsa(qsa::Weights, qsa::Cache),
}
struct Layer {
    hc: HyperConnection,
    mixer: Mixer,
    ffn: moe::Weights,
}
struct Scratch {
    ids: Buffer,
    output_rows: Buffer,
    bad: Buffer,
    x: Buffer,
    h: Buffer,
    delta: Buffer,
    selected_h: Buffer,
    logits: Buffer,
    // Device sampling: one (mode, inv_t, u, next row) plan per output row and
    // the picked ids. See q4x_sample_rows.
    plans: Buffer,
    sampled: Buffer,
    // The decode pipe's slot-indexed token carry (q4x_sample_rows writes,
    // q4x_pipe_ids reads). Never host-written while a tick is in flight.
    pipe_ids: Buffer,
    // The decode pipe's second control set, same sizes and order as
    // `control_mut`. Swapped in on alternate pipelined ticks.
    spare: Vec<Buffer>,
    // Flips on every swap_control; a pipelined tick records it so its picks
    // are read back from whichever set it ran with.
    parity: bool,
    hc: residual::Workspace,
    moe: moe::Workspace,
    dn: deltanet::Workspace,
    qsa: qsa::Workspace,
    ple: ple::State,
}
#[derive(Default)]
struct Slot {
    table: BlockTable,
    length: usize,
    reused: usize,
    plan: prompt::Plan,
    /// The slot's picture prompt (rope layout, pictures until walked).
    mm: Option<multimodal::SlotMm>,
}
struct Pending {
    slot: usize,
    tokens: Vec<u32>,
    /// The prefix cache's identity of `tokens`: the tokens themselves, or a
    /// picture row's content key where the token is `<|image_pad|>`.
    keys: Vec<u32>,
    offset: usize,
}

/// Native IQ3-labelled GGUF and affine MLX text graphs. Explicit-only experimental
/// implementation, not an automatic-device or performance qualification.
/// F32 recurrent/indexer state; GGUF F16 / MLX BF16 paged KV. Pictures on
/// the MLX checkpoint with its own tower (multimodal.rs); no MTP.
pub struct FlashNext {
    device: MetalDevice,
    embedding: Weight,
    head: Weight,
    output_hc: HyperConnection,
    ple_weights: ple::Weights,
    ple_table: ple::Table,
    layers: Vec<Layer>,
    scratch: Scratch,
    affine_scratch: Option<Buffer>,
    slots: Vec<Slot>,
    pool: KvPool,
    prefix: prefix::PrefixCache,
    markers: Option<prompt::Markers>,
    pending: VecDeque<Pending>,
    context: usize,
    chunk: usize,
    // Maximum physical rows shared across requests; `chunk` still defines
    // each request's arithmetic and cache-compatible prompt boundaries.
    capacity: usize,
    pages: usize,
    weight_bytes: u64,
    cache_bytes: u64,
    poisoned: bool,
    // Pipelined decode in progress (see pipe.rs). Every other entry point
    // refuses until it drains.
    pipe: Option<pipe::Pipe>,
    /// The vision tower, prompts waiting on it and encoded pictures.
    pictures: multimodal::Pictures,
    pub last_gpu_seconds: f64,
}

impl FlashNext {
    pub fn load(path: &Path, context: usize, batch: usize, budget: Option<u64>) -> Result<Self> {
        objc2::rc::autoreleasepool(|_| Self::load_inner(path, context, batch, budget))
    }
    fn load_inner(path: &Path, context: usize, batch: usize, budget: Option<u64>) -> Result<Self> {
        if path.is_dir() {
            return Self::load_mlx(path, context, batch, budget);
        }
        let (cache_bytes, scratch_bytes) = Self::memory(context, batch)?;
        let map = MappedGguf::open(path).map_err(|e| MetalError::Model(e.to_string()))?;
        let plan = FlashNextPlan::validate_map(&map)?;
        let weight_bytes = plan.backbone_bytes + plan.ple_bytes;
        let required = weight_bytes + cache_bytes + scratch_bytes;
        let device = MetalDevice::new(budget)?;
        if required > device.budget_bytes() {
            return Err(MetalError::Memory(format!(
                "Flash Next compressed weights + PLE + all layer caches + shared scratch need {required} bytes; grant {}",
                device.budget_bytes()
            )));
        }
        let pages = context.div_ceil(BLOCK_TOKENS);
        let embedding =
            residual::load_weight(&device, &map, "token_embd.weight", &[WIDTH, VOCAB], 14)?;
        let head = residual::load_weight(&device, &map, "output.weight", &[WIDTH, VOCAB], 14)?;
        let output_hc = HyperConnection::load(&device, &map, "output_hc", false)?;
        let ple_weights = ple::Weights::load(&device, &map)?;
        let ple_table = ple::Table::Resident(ple::load_table(&device, &map)?);
        let mut layers = Vec::with_capacity(48);
        for li in 0..48 {
            let hc = HyperConnection::load(&device, &map, &format!("blk.{li}.hc_attn"), true)?;
            let mixer = if li % 4 == 3 {
                Mixer::Qsa(
                    qsa::Weights::load(&device, &map, li)?,
                    qsa::Cache::new(&device, batch, pages)?,
                )
            } else {
                Mixer::Delta(
                    deltanet::Weights::load(&device, &map, li)?,
                    deltanet::Cache::new(&device, batch)?,
                )
            };
            layers.push(Layer {
                hc,
                mixer,
                ffn: moe::Weights::load(&device, &map, li)?,
            });
            if li % 8 == 7 {
                tracing::info!(layers = li + 1, "loading native Metal Flash Next");
            }
        }
        let scratch = Scratch::new(&device, context, batch, CHUNK)?;
        if device.allocated_bytes() != required {
            return Err(MetalError::Memory(format!(
                "Flash Next allocation ledger differs: {} vs planned {required}",
                device.allocated_bytes()
            )));
        }
        tracing::warn!(
            weight_bytes,
            cache_bytes,
            scratch_bytes,
            context,
            prefill_rows = CHUNK,
            batch,
            "EXPERIMENTAL Flash Next Metal full text graph; no vision/speculation or automatic-device qualification; exact-boundary prefix reuse not implemented"
        );
        Ok(Self {
            device,
            embedding,
            head,
            output_hc,
            ple_weights,
            ple_table,
            layers,
            scratch,
            affine_scratch: None,
            slots: (0..batch).map(|_| Slot::default()).collect(),
            pool: KvPool::with_blocks((pages * batch) as u32),
            prefix: prefix::PrefixCache::default(),
            markers: None,
            pending: VecDeque::new(),
            context,
            chunk: CHUNK,
            capacity: CHUNK,
            pages,
            weight_bytes,
            cache_bytes,
            poisoned: false,
            pipe: None,
            pictures: Default::default(),
            last_gpu_seconds: 0.,
        })
    }
    /// Exact native-buffer reservation. All products are bounded before
    /// allocation; OS/compiler/mmap residency is not called free GPU capacity.
    fn memory(context: usize, batch: usize) -> Result<(u64, u64)> {
        Self::memory_rows(context, batch, CHUNK)
    }
    fn memory_rows(context: usize, batch: usize, rows: usize) -> Result<(u64, u64)> {
        Self::memory_rows_for(Geometry::FLASH, context, batch, rows)
    }

    pub(super) fn memory_rows_for(
        g: Geometry,
        context: usize,
        batch: usize,
        rows: usize,
    ) -> Result<(u64, u64)> {
        if !(1..=g.max_context).contains(&context)
            || !(1..=64).contains(&batch)
            || !(1..=super::affine::MAX_ROWS).contains(&rows)
        {
            return Err(MetalError::Model(format!(
                "Qwen hybrid bounds: context 1..={}, batch 1..=64, physical prefill rows 1..=2048",
                g.max_context
            )));
        }
        let pages = context.div_ceil(BLOCK_TOKENS);
        let pc = ple::State::cache_bytes_for(g, batch);
        let cache = (g.layers * 3 / 4) * deltanet::Cache::bytes_for(g, batch)
            + (g.layers / 4) * qsa::Cache::bytes(batch, pages)
            + pc;
        let scratch = deltanet::Workspace::bytes_for(g, rows, batch)
            + qsa::Workspace::bytes_for(g, rows, batch, pages)
            + ple::State::bytes_for(g, rows, batch, context)?
            - pc
            + residual::Workspace::bytes_for(g, rows)?
            + moe::Workspace::bytes_for(g, rows)?
            + Scratch::own_bytes_for(g, batch, rows)
            + Scratch::spare_bytes_for(batch, rows, pages);
        Ok((cache as u64, scratch as u64))
    }
    #[cfg(test)]
    fn mlx_memory_rows(context: usize, batch: usize, rows: usize) -> Result<(u64, u64)> {
        Self::mlx_memory_rows_for(Geometry::FLASH, context, batch, rows)
    }

    pub(super) fn mlx_memory_rows_for(
        g: Geometry,
        context: usize,
        batch: usize,
        rows: usize,
    ) -> Result<(u64, u64)> {
        let (cache, scratch) = Self::memory_rows_for(g, context, batch, rows)?;
        let pages = context.div_ceil(BLOCK_TOKENS);
        let saved = deltanet::Workspace::bytes_for(g, rows, batch)
            - deltanet::Workspace::mlx_bytes_for(g, rows, batch)
            + qsa::Workspace::bytes_for(g, rows, batch, pages)
            - qsa::Workspace::mlx_bytes_for(g, rows, batch, pages);
        Ok((cache, scratch - saved as u64))
    }
    fn healthy(&self) -> Result<()> {
        if self.pipe_active() {
            Err(MetalError::Model(
                "Flash Next decode pipe in flight; drain it first".into(),
            ))
        } else if self.poisoned {
            Err(MetalError::Device(
                "Flash Next state poisoned; reload the model".into(),
            ))
        } else {
            Ok(())
        }
    }
    // Host release never claims to repair a failed GPU walk. On the next use
    // of a healthy empty slot, all recurrent/logical histories are reset on
    // the same command buffer before that slot's first token is processed.
    fn release(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.table.clear(&mut self.pool);
            s.length = 0;
            s.reused = 0;
            s.plan = prompt::Plan::default();
            s.mm = None;
        }
    }
    fn prepare(&mut self, slot: usize, tokens: &[u32]) -> Result<usize> {
        self.prepare_keyed(slot, tokens, tokens, None)
    }
    /// `keys` is what the prefix cache matches (`tokens`, but a picture
    /// row's content key in place of its `<|image_pad|>`); `mm` the picture
    /// prompt's layout. The slot's rope header is set before any walk.
    fn prepare_keyed(
        &mut self,
        slot: usize,
        tokens: &[u32],
        keys: &[u32],
        mm: Option<multimodal::SlotMm>,
    ) -> Result<usize> {
        self.healthy()?;
        if slot >= self.slots.len()
            || tokens.is_empty()
            || tokens.len() > self.context
            || keys.len() != tokens.len()
            || tokens.iter().any(|&t| t as usize >= VOCAB)
            || self.pending.iter().any(|p| p.slot == slot)
        {
            return Err(MetalError::Model(
                "invalid Flash Next prefill slot/tokens/context or duplicate admission".into(),
            ));
        }
        self.release(slot);
        self.slots[slot].plan = self.prompt_plan(tokens);
        self.slots[slot].mm = mm;
        self.set_slot_rope(slot);
        let reused = self.restore_prefix(slot, keys)?;
        self.slots[slot].reused = reused;
        Ok(reused)
    }
    fn prefill(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut pos = self.prepare(slot, tokens)?;
        let mut logits = Vec::new();
        // The checkpoint's GPU reference uses decode arithmetic for the
        // final prompt token. Preserve that boundary even for short prompts.
        while pos < tokens.len() {
            let mut n = if self.is_mlx() {
                if self.groups_prompt_chunks() {
                    let cap = if self.prefix.enabled() {
                        self.capacity.min(self.slots[slot].plan.until_cut(pos))
                    } else {
                        self.capacity
                    };
                    self.slots[slot].plan.pass_rows(pos, cap)
                } else {
                    self.slots[slot].plan.at(pos).1
                }
            } else {
                self.chunk.min(tokens.len() - pos)
            };
            if self.prefix.enabled() {
                n = n.min(self.slots[slot].plan.until_cut(pos));
            }
            let rows = tokens[pos..pos + n]
                .iter()
                .enumerate()
                .map(|(i, &t)| (slot, t, (pos + i) as u32))
                .collect::<Vec<_>>();
            let outputs = if pos + n == tokens.len() {
                vec![n - 1]
            } else {
                Vec::new()
            };
            #[cfg(test)]
            let t0 = std::time::Instant::now();
            logits = if self.is_mlx() {
                self.execute_planned(&rows, &outputs)?
            } else {
                self.execute(&rows, &outputs)?
            };
            #[cfg(test)]
            let t1 = std::time::Instant::now();
            self.capture_prefix(slot, tokens)?;
            #[cfg(test)]
            if std::env::var("QWEN4_PASS_TRACE").is_ok() {
                eprintln!(
                    "QWEN4_PASS pos={pos} n={n} execute_ms={:.2} capture_ms={:.2}",
                    (t1 - t0).as_secs_f64() * 1e3,
                    t1.elapsed().as_secs_f64() * 1e3
                );
            }
            pos += n;
        }
        Ok(logits)
    }
}
impl Scratch {
    /// The pipe's spare control set: DeltaNet meta/bounds/spans/chunks, QSA
    /// pages/meta, PLE meta/spans, then plans/sampled/output_rows.
    pub(super) fn spare_bytes_for(batch: usize, rows: usize, pages: usize) -> usize {
        rows * (8 + 8 + 16 + 16)
            + (rows / 16).max(1) * 16
            + batch * (16 + 16 + 16 + 4 + 4 + pages * 4)
    }
    const SPARE_SAMPLED: usize = 9;
    fn control_mut(&mut self) -> [&mut Buffer; 11] {
        let [a, b, c, d] = self.dn.control_mut();
        let [e, f] = self.qsa.control_mut();
        let [g, h] = self.ple.control_mut();
        [
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            h,
            &mut self.plans,
            &mut self.sampled,
            &mut self.output_rows,
        ]
    }
    /// Exchange the live control set with the spare. Only the decode pipe
    /// calls this, and only when the spare's previous tick has completed.
    pub(super) fn swap_control(&mut self) {
        let mut spare = std::mem::take(&mut self.spare);
        for (live, other) in self.control_mut().into_iter().zip(&mut spare) {
            std::mem::swap(live, other);
        }
        self.spare = spare;
        self.parity = !self.parity;
    }
    /// The picks of a pipelined tick that ran with control-set `parity`.
    pub(super) fn sampled_of(&self, parity: bool) -> &Buffer {
        if parity == self.parity {
            &self.sampled
        } else {
            &self.spare[Self::SPARE_SAMPLED]
        }
    }
    pub(super) fn own_bytes_for(g: Geometry, batch: usize, rows: usize) -> usize {
        4 * (rows + batch + 1 + rows * (g.width * 2 + g.wide()) + batch * (g.wide() + VOCAB + 6))
    }
    fn new(d: &MetalDevice, context: usize, batch: usize, rows: usize) -> Result<Self> {
        Self::new_inner(d, context, batch, rows, false)
    }
    fn new_mlx(d: &MetalDevice, context: usize, batch: usize, rows: usize) -> Result<Self> {
        Self::new_inner(d, context, batch, rows, true)
    }
    fn new_inner(
        d: &MetalDevice,
        context: usize,
        batch: usize,
        rows: usize,
        mlx: bool,
    ) -> Result<Self> {
        let g = d.qwen_geometry();
        let b = |n| d.alloc(n * 4);
        let mut scratch = Self {
            ids: b(rows)?,
            output_rows: b(batch)?,
            bad: b(1)?,
            x: b(rows * g.width)?,
            h: b(rows * g.wide())?,
            delta: b(rows * g.width)?,
            selected_h: b(batch * g.wide())?,
            logits: b(batch * VOCAB)?,
            plans: b(batch * 4)?,
            sampled: b(batch)?,
            pipe_ids: b(batch)?,
            parity: false,
            hc: residual::Workspace::new(d, rows)?,
            moe: moe::Workspace::new(d, rows)?,
            dn: if mlx {
                deltanet::Workspace::new_mlx(d, rows, batch)?
            } else {
                deltanet::Workspace::new(d, rows, batch)?
            },
            qsa: if mlx {
                qsa::Workspace::new_mlx(d, rows, batch, context.div_ceil(BLOCK_TOKENS))?
            } else {
                qsa::Workspace::new(d, rows, batch, context.div_ceil(BLOCK_TOKENS))?
            },
            ple: ple::State::new(d, rows, batch, context)?,
            spare: Vec::new(),
        };
        let spare = scratch
            .control_mut()
            .iter()
            .map(|b| d.alloc(b.len()))
            .collect::<Result<Vec<_>>>()?;
        debug_assert_eq!(
            spare.iter().map(Buffer::len).sum::<usize>(),
            Self::spare_bytes_for(batch, rows, context.div_ceil(BLOCK_TOKENS))
        );
        scratch.spare = spare;
        Ok(scratch)
    }
}
