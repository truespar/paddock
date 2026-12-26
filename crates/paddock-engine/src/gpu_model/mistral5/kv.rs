//! The lane's per-slot state: the 8 MQA layers' paged fp8 K / V rows and
//! indexer keys (the engine's `KvPool` 16-token blocks, refcounted - a block
//! the prefix cache holds is shared by every slot that resumes over it -
//! behind one block table per slot), and the 32 GDP layers' carried states -
//! the f32 DeltaProduct state `[24][64][128]` and the conv's last three
//! inputs `[3][16896]` bf16.
//!
//! A GDP state cannot rewind: every row of a slot must continue the slot
//! exactly where it stands (`lens`), and a reset zeroes it. The one way back
//! is a speculative verify run's stash: the run lands every row's state and
//! conv window there, and a rejected tail restores the accepted row's (spec.rs).
//!
//! With the MTP head loaded its MQA layer is a ninth K / V + indexer layer
//! on the same block table (its rows sit at the trunk's positions).

use cudarc::driver::CudaSlice;
use paddock_models::mistral5 as m5;

use crate::gpu::{GpuError, GpuExecutor};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::kv_pool::{BLOCK_TOKENS, BlockId, BlockTable, KvPool};

/// Tokens a KV block holds (the kernels' PD_M5_BLK, the pool's block).
pub(crate) const BLOCK: usize = BLOCK_TOKENS;
/// Bytes of one token's K / V row (K e4m3 256 | V e4m3 256 | 4 f32 scales).
pub(crate) const KV_ROW: usize = 528;
/// Bytes of one token's indexer key (e4m3 128) and its scale.
pub(crate) const IDX_ROW: usize = m5::IDX_DIM;
/// One DeltaProduct state, f32 elements.
pub(crate) const GDP_STATE: usize = m5::GDP_HEADS * m5::GDP_DV * m5::GDP_DK;

pub(crate) struct Kv {
    pub slots: usize,
    /// MQA layers held: the trunk's 8, + the MTP head's
    pub mqa_layers: usize,
    pub blocks_per_slot: usize,
    pub n_blocks: usize,
    /// per MQA layer: `[n_blocks][16][528]`
    pub kv: Vec<CudaSlice<u8>>,
    /// per MQA layer: `[n_blocks][16][128]` codes + `[n_blocks][16]` scales
    pub idx_codes: Vec<CudaSlice<u8>>,
    pub idx_scales: Vec<CudaSlice<f32>>,
    /// per GDP layer: `[slots][GDP_STATE]` f32 and `[slots][3][16896]` bf16
    pub gdp: Vec<CudaSlice<f32>>,
    pub conv: Vec<CudaSlice<half::bf16>>,
    /// `[slots][blocks_per_slot]` (unassigned entries 0 - never read: a row
    /// only reads positions it or its predecessors wrote)
    pub bt: CudaSlice<u32>,
    /// the refcounted block pool and each slot's table over it
    pub pool: KvPool,
    pub tables: Vec<BlockTable>,
    /// entries of each slot's table already on the device
    pub bt_dev: Vec<usize>,
    /// tokens each slot holds
    pub lens: Vec<usize>,
    /// per GDP layer: the verify stash, `[stash_rows][GDP_STATE]` f32 and
    /// `[stash_rows][3][16896]` bf16 (empty until spec decoding is armed)
    pub gdp_stash: Vec<CudaSlice<f32>>,
    pub conv_stash: Vec<CudaSlice<half::bf16>>,
    pub stash_rows: usize,
}

/// Device bytes one pool block costs across `mqa_layers` MQA layers.
pub(crate) fn block_bytes(mqa_layers: usize) -> u64 {
    (mqa_layers * BLOCK * (KV_ROW + IDX_ROW + 4)) as u64
}

/// Device bytes `rows` verify stash rows cost across the 32 GDP layers.
pub(crate) fn stash_bytes(rows: usize) -> u64 {
    (32 * rows * (GDP_STATE * 4 + 3 * m5::GDP_CHANNELS * 2)) as u64
}

/// Device bytes one prefix checkpoint costs (the 32 GDP states + windows).
pub(crate) fn ckpt_bytes() -> u64 {
    slot_bytes()
}

/// Device bytes one slot's carried GDP state costs across the 32 layers.
pub(crate) fn slot_bytes() -> u64 {
    (32 * (GDP_STATE * 4 + 3 * m5::GDP_CHANNELS * 2)) as u64
}

impl Kv {
    pub(crate) fn alloc(
        exec: &GpuExecutor,
        slots: usize,
        max_ctx: usize,
        n_blocks: usize,
        mqa_layers: usize,
    ) -> Result<Self, GpuModelError> {
        let blocks_per_slot = max_ctx.div_ceil(BLOCK);
        let mut kv = Vec::with_capacity(mqa_layers);
        let mut idx_codes = Vec::with_capacity(mqa_layers);
        let mut idx_scales = Vec::with_capacity(mqa_layers);
        for _ in 0..mqa_layers {
            kv.push(exec.alloc_u8(n_blocks * BLOCK * KV_ROW)?);
            idx_codes.push(exec.alloc_u8(n_blocks * BLOCK * IDX_ROW)?);
            idx_scales.push(exec.alloc(n_blocks * BLOCK)?);
        }
        let mut gdp = Vec::with_capacity(32);
        let mut conv = Vec::with_capacity(32);
        for _ in 0..32 {
            gdp.push(exec.alloc(slots * GDP_STATE)?);
            conv.push(exec.stream_alloc_bf16(slots * 3 * m5::GDP_CHANNELS)?);
        }
        let mut this = Self {
            slots,
            mqa_layers,
            blocks_per_slot,
            n_blocks,
            kv,
            idx_codes,
            idx_scales,
            gdp,
            conv,
            bt: exec.alloc_u32(slots * blocks_per_slot)?,
            pool: KvPool::with_blocks(n_blocks as u32),
            tables: (0..slots).map(|_| BlockTable::new()).collect(),
            bt_dev: vec![0; slots],
            lens: vec![0; slots],
            gdp_stash: Vec::new(),
            conv_stash: Vec::new(),
            stash_rows: 0,
        };
        for s in 0..slots {
            this.zero_slot(exec, s)?;
        }
        Ok(this)
    }

    /// Release `slot`'s blocks (shared ones stay with their other holders)
    /// and zero its carried states.
    pub(crate) fn reset_slot(&mut self, exec: &GpuExecutor, slot: usize) -> Result<(), GpuError> {
        self.tables[slot].clear(&mut self.pool);
        self.bt_dev[slot] = 0;
        self.lens[slot] = 0;
        self.zero_slot(exec, slot)
    }

    /// Adopt `shared` (a cached prefix's blocks) as `slot`'s first blocks -
    /// the slot must be empty; a row it writes lands past them.
    pub(crate) fn share(
        &mut self,
        exec: &GpuExecutor,
        slot: usize,
        shared: &[BlockId],
    ) -> Result<(), GpuModelError> {
        debug_assert!(self.tables[slot].blocks().is_empty());
        self.tables[slot].share_prefix(shared, &mut self.pool);
        self.upload_row(exec, slot)
    }

    /// The device rows of `slot`'s table past the uploaded ones.
    fn upload_row(&mut self, exec: &GpuExecutor, slot: usize) -> Result<(), GpuModelError> {
        let blocks = self.tables[slot].blocks();
        let from = self.bt_dev[slot].min(blocks.len());
        if blocks.len() > from {
            exec.m5_htod_at(
                &blocks[from..],
                &mut self.bt,
                slot * self.blocks_per_slot + from,
            )
            .map_err(GpuModelError::from)?;
        }
        self.bt_dev[slot] = blocks.len();
        Ok(())
    }

    /// Whether `slot` holds any block.
    pub(crate) fn holds(&self, slot: usize) -> bool {
        !self.tables[slot].blocks().is_empty()
    }

    fn zero_slot(&mut self, exec: &GpuExecutor, slot: usize) -> Result<(), GpuError> {
        for l in 0..32 {
            exec.m5_zero(&mut self.gdp[l], slot * GDP_STATE, GDP_STATE)?;
            exec.m5_zero(
                &mut self.conv[l],
                slot * 3 * m5::GDP_CHANNELS,
                3 * m5::GDP_CHANNELS,
            )?;
        }
        Ok(())
    }

    /// Blocks so `slot` can hold `upto` tokens; the table's new entries go
    /// to the device. `PoolExhausted` when the pool is dry (the caller may
    /// evict from the prefix cache and retry).
    pub(crate) fn ensure(
        &mut self,
        exec: &GpuExecutor,
        slot: usize,
        upto: usize,
    ) -> Result<(), GpuModelError> {
        if upto == 0 {
            return Ok(());
        }
        if upto.div_ceil(BLOCK) > self.blocks_per_slot {
            return Err(GpuModelError::Config(format!(
                "mistral5: {upto} tokens past the context ({} blocks)",
                self.blocks_per_slot
            )));
        }
        self.tables[slot]
            .ensure(upto - 1, &mut self.pool)
            .map_err(|_| GpuModelError::PoolExhausted)?;
        self.upload_row(exec, slot)
    }

    /// Copy `slot`'s GDP states and conv windows into checkpoint `idx` of
    /// `ck` (`[n][GDP_STATE]` / `[n][3][16896]` a layer), or back (`to_ckpt`
    /// false).
    pub(crate) fn ckpt_copy(
        &mut self,
        exec: &GpuExecutor,
        slot: usize,
        ck: &mut (Vec<CudaSlice<f32>>, Vec<CudaSlice<half::bf16>>),
        idx: usize,
        to_ckpt: bool,
    ) -> Result<(), GpuError> {
        let cw = 3 * m5::GDP_CHANNELS;
        for l in 0..32 {
            if to_ckpt {
                exec.copy_region(
                    &self.gdp[l],
                    slot * GDP_STATE,
                    &mut ck.0[l],
                    idx * GDP_STATE,
                    GDP_STATE,
                )?;
                exec.copy_region(&self.conv[l], slot * cw, &mut ck.1[l], idx * cw, cw)?;
            } else {
                exec.copy_region(
                    &ck.0[l],
                    idx * GDP_STATE,
                    &mut self.gdp[l],
                    slot * GDP_STATE,
                    GDP_STATE,
                )?;
                exec.copy_region(&ck.1[l], idx * cw, &mut self.conv[l], slot * cw, cw)?;
            }
        }
        Ok(())
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.n_blocks as u64 * block_bytes(self.mqa_layers)
            + self.slots as u64 * slot_bytes()
            + stash_bytes(self.stash_rows)
    }

    /// The verify stash for `rows` rows across the 32 GDP layers.
    pub(crate) fn alloc_stash(
        &mut self,
        exec: &GpuExecutor,
        rows: usize,
    ) -> Result<(), GpuModelError> {
        self.gdp_stash.clear();
        self.conv_stash.clear();
        for _ in 0..32 {
            self.gdp_stash.push(exec.alloc(rows * GDP_STATE)?);
            self.conv_stash
                .push(exec.stream_alloc_bf16(rows * 3 * m5::GDP_CHANNELS)?);
        }
        self.stash_rows = rows;
        Ok(())
    }

    /// Bring `slot`'s GDP states and conv windows back to the ones stash row
    /// `row` holds (the state after an accepted verify row).
    pub(crate) fn restore(
        &mut self,
        exec: &GpuExecutor,
        slot: usize,
        row: usize,
    ) -> Result<(), GpuError> {
        let cw = 3 * m5::GDP_CHANNELS;
        for l in 0..32 {
            exec.copy_region(
                &self.gdp_stash[l],
                row * GDP_STATE,
                &mut self.gdp[l],
                slot * GDP_STATE,
                GDP_STATE,
            )?;
            exec.copy_region(
                &self.conv_stash[l],
                row * cw,
                &mut self.conv[l],
                slot * cw,
                cw,
            )?;
        }
        Ok(())
    }
}
