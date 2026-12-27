//! The paged prefix cache's side of gpt-oss: a prompt resumes on the longest
//! cached prefix that carries a sliding-window checkpoint, and a prompt that has
//! been read files its pages and a window checkpoint every `swa_window` rows.

use super::*;

impl GpuGptOss {
    /// P5c: build the batched-copy descriptors linking a slot's SWA ring blocks
    /// for the window `[pos-swa_window, pos)` to checkpoint slot `idx` in
    /// `d_swa_ckpt`. `snapshot` picks the direction (true: ring->ckpt). `pos` must
    /// be a block multiple ≥ swa_window. Ckpt layout: [swa_layer][K,V][win block]
    /// in logical (ascending) order. The SWA ring maps logical block `jb` of slot
    /// `s` to physical `s*swa_ring + jb%swa_ring` (the G3 WindowRing formula).
    fn swa_ckpt_descs(&self, slot: usize, idx: u32, pos: usize, snapshot: bool) -> Vec<u64> {
        let exec = &self.exec;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let kv_bytes = self.kv_dtype.bytes();
        let blk_bytes = (16 * kv_dim * kv_bytes) as u64;
        let bs = self.batch.as_ref().expect("batch enabled");
        let swa_ring = bs.swa_ring_blocks;
        let win_blocks = self.swa_window / 16;
        let first_jb = pos / 16 - win_blocks; // pos is block-aligned, pos>=swa_window
        let (cp, _g) = bs
            .d_swa_ckpt
            .as_ref()
            .expect("paged prefix cache built")
            .device_ptr(&exec.stream);
        let ckpt_base = cp + idx as u64 * bs.swa_ckpt_bytes as u64;
        let mut descs: Vec<u64> = Vec::new();
        let mut sl = 0usize; // sequential SWA-layer index
        for li in 0..self.n_layers {
            if !self.layers[li].is_swa {
                continue;
            }
            for (kv_flag, cache) in [&bs.k_cache[li], &bs.v_cache[li]].into_iter().enumerate() {
                let (base, _g2) = cache.device_ptr(&exec.stream);
                for b in 0..win_blocks {
                    let jb = first_jb + b;
                    let phys = slot * swa_ring + jb % swa_ring;
                    let ring_addr = base + phys as u64 * blk_bytes;
                    let ckpt_addr =
                        ckpt_base + ((sl * 2 + kv_flag) * win_blocks + b) as u64 * blk_bytes;
                    let (src, dst) = if snapshot {
                        (ring_addr, ckpt_addr)
                    } else {
                        (ckpt_addr, ring_addr)
                    };
                    descs.extend([src, dst, blk_bytes]);
                }
            }
            sl += 1;
        }
        descs
    }

    /// P5c: snapshot slot's trailing SWA window KV into checkpoint `idx` (after a
    /// prefill so the ring holds `[pos-swa_window, pos)`), or restore it into the
    /// resuming slot's ring (before the suffix prefill). `pos` block-aligned, ≥ swa_window.
    fn swa_window_copy(
        &mut self,
        slot: usize,
        idx: u32,
        pos: usize,
        snapshot: bool,
    ) -> Result<(), GpuModelError> {
        if self
            .batch
            .as_ref()
            .and_then(|b| b.d_swa_ckpt.as_ref())
            .is_none()
        {
            return Ok(());
        }
        let descs = self.swa_ckpt_descs(slot, idx, pos, snapshot);
        let n = descs.len() / 3;
        let exec = self.exec.clone();
        let d = exec
            .stream
            .clone_htod(&descs)
            .map_err(|e| GpuError::Driver(e.to_string()))?;
        exec.batched_copy(&d, n)?;
        Ok(())
    }

    /// P5c: resume `slot` on the longest cached prefix of `tokens` that carries an
    /// SWA checkpoint. Zero-copy adopts the full-attn prefix blocks
    /// (`share_prefix`) and restores the trailing SWA window into the ring, so the
    /// caller prefills only `tokens[pos..]` (attending the shared prefix exactly).
    /// Returns the resume position `pos` (0 = no reuse). Pool mode only.
    pub(super) fn paged_prefix_resume(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<usize, GpuModelError> {
        let swa_window = self.swa_window;
        let m = {
            let bs = self.batch.as_mut().ok_or(GpuModelError::BatchDisabled)?;
            match bs.paged_prefix.as_mut() {
                Some(pr) => pr.match_full(tokens),
                None => return Ok(0),
            }
        };
        if paddock_models::dev_var_os!("PADDOCK_POOL_STATS").is_some() {
            tracing::info!(
                "p5c: resume-try slot {slot} tokens {} matched_blocks {} ckpt {:?}",
                tokens.len(),
                m.blocks.len(),
                m.ckpt
            );
        }
        let Some((pos, cidx)) = m.ckpt else {
            return Ok(0);
        };
        // need the full SWA window present in the checkpoint, and a token left to run
        if pos < swa_window || pos < MIN_CACHE_PREFIX || pos >= tokens.len() {
            return Ok(0);
        }
        let nb = pos / 16;
        {
            let bs = self.batch.as_mut().expect("batch enabled");
            let bps = bs.blocks_per_slot;
            let pool = bs.pool.as_mut().expect("prefix requires the pool");
            bs.tables[slot].clear(pool); // release the slot's previous sequence
            bs.tables[slot].share_prefix(&m.blocks[..nb], pool); // adopt, zero copy
            // mirror the shared prefix into the host table so the suffix's first
            // ensure_pool_rows upload publishes it to d_bt[0].
            let base = slot * bps;
            for j in 0..nb {
                bs.block_table_host[base + j] = bs.tables[slot].blocks()[j];
            }
        }
        if paddock_models::dev_var_os!("PADDOCK_P5C_NO_SWA").is_none() {
            self.swa_window_copy(slot, cidx, pos, false)?; // restore SWA ring window
        }
        if paddock_models::dev_var_os!("PADDOCK_POOL_STATS").is_some() {
            tracing::warn!(
                "p5c: slot {slot} resumed at pos {pos} (reused {pos}/{} tokens)",
                tokens.len()
            );
        }
        self.paged_reused_blocks += nb as u64;
        Ok(pos)
    }

    /// P5c: cache `slot`'s completed prompt - insert its full-attn blocks into the
    /// radix (retained in the pool) and snapshot the trailing SWA window at the
    /// last block boundary, so a later shared-prefix request can resume exactly.
    /// Pool mode only; no-op when the paged prefix cache is off.
    pub(super) fn paged_prefix_store(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(), GpuModelError> {
        if self
            .batch
            .as_ref()
            .and_then(|b| b.paged_prefix.as_ref())
            .is_none()
        {
            return Ok(());
        }
        let swa_window = self.swa_window;
        let last = (tokens.len() / 16) * 16; // last full block boundary
        // insert the full-attn blocks (retained in the pool) so they can be shared.
        {
            let bs = self.batch.as_mut().expect("batch enabled");
            let blocks = bs.tables[slot].blocks().to_vec();
            let pool = bs.pool.as_mut().expect("prefix requires the pool");
            bs.paged_prefix
                .as_mut()
                .expect("paged prefix checked above")
                .insert_for(slot, tokens, &blocks, pool);
        }
        // Checkpoint the SWA window at a cadence of `swa_window`-token boundaries
        // (not just the end) so a later request that shares only part of this
        // prompt still finds a checkpoint inside the shared region to resume at.
        // Each checkpoint stores [pos-swa_window, pos) SWA KV - still in the ring
        // right after this prefill (ring holds ≥ row_cap+window positions).
        // The SWA ring only retains the last `swa_ring*16` positions at store
        // time, so a checkpoint whose window falls before that has been evicted
        // and would snapshot stale KV. Only checkpoint boundaries whose full
        // window is still resident (no-op for prompts ≤ ring capacity; for very
        // long prompts it limits reuse to the recent prefix - a documented
        // follow-up would snapshot per-tick as boundaries are crossed).
        let ring_positions = self.batch.as_ref().expect("batch enabled").swa_ring_blocks * 16;
        let min_pos = (tokens.len() + swa_window).saturating_sub(ring_positions);
        // A resumed prompt has the window before the row it resumed at, and no
        // earlier one: there the ring still holds the slot's prompt before it.
        let min_pos = min_pos.max(self.last_reused[slot]);
        let cadence = swa_window.max(16);
        let mut pos = swa_window.max(min_pos.div_ceil(cadence) * cadence); // ≥ window, cadence-aligned
        let mut n_ckpt = 0;
        while pos <= last {
            let idx = {
                let bs = self.batch.as_mut().expect("batch enabled");
                bs.paged_prefix
                    .as_mut()
                    .expect("paged prefix checked above")
                    .attach_state(tokens, pos)
            };
            if let Some(cidx) = idx {
                self.swa_window_copy(slot, cidx, pos, true)?; // snapshot ring -> ckpt
                n_ckpt += 1;
            }
            pos += cadence;
        }
        if paddock_models::dev_var_os!("PADDOCK_POOL_STATS").is_some() {
            tracing::info!(
                "p5c: store slot {slot} tokens {} checkpoints {n_ckpt}",
                tokens.len()
            );
        }
        Ok(())
    }
}
