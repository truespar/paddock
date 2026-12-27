//! Decoder steps: one batched pass over any rows of any slots - a new
//! sequence's six prompt tokens, a live sequence's next token - each row at
//! its own position, reading its own slot's self-attention cache (appended
//! in the same pass, so a prompt's rows are causal among themselves) and its
//! chunk's cross K / V rows in the arena.

use cudarc::driver::CudaSlice;
use half::f16;

use super::*;
use crate::gpu::{CaAttn, CaGvOut};

/// One row of a step.
#[derive(Clone, Copy, Debug)]
pub struct DecodeRow {
    pub slot: u32,
    pub token: u32,
    pub pos: u32,
    /// the slot's chunk's encoder rows (cross keys)
    pub cross_rows: u32,
}

/// Every row's greedy pick and its log-probability.
#[derive(Clone, Debug, Default)]
pub struct DecodeOut {
    pub ids: Vec<u32>,
    pub logprobs: Vec<f32>,
}

pub(crate) struct DecodeWs {
    pub slots: usize,
    pub max_rows: usize,
    /// per layer: K `[slots][MAX_DEC_POS][hk][hd]` then V
    pub cache: Vec<CudaSlice<f16>>,
    pub voff: usize,
    /// cross K / V, `cross_slot_halves` a slot
    pub arena: CudaSlice<f16>,
    pub ids: CudaSlice<u32>,
    pub pos: CudaSlice<u32>,
    pub slot: CudaSlice<u32>,
    pub clen: CudaSlice<u32>,
    pub x: CudaSlice<f32>,
    pub xn: CudaSlice<f16>,
    pub qkv: CudaSlice<f16>,
    pub q: CudaSlice<f16>,
    pub att: CudaSlice<f16>,
    pub h: CudaSlice<f16>,
    pub scratch: CudaSlice<f32>,
    pub logits: CudaSlice<f32>,
    pub pick: CudaSlice<u32>,
    pub lp: CudaSlice<f32>,
}

impl GpuCohereAsr {
    /// Allocate the decode state for `slots` sequences and steps of up to
    /// `max_rows` rows.
    pub fn prepare_decode(&mut self, slots: usize, max_rows: usize) -> Result<(), GpuModelError> {
        if self
            .dws
            .as_ref()
            .is_some_and(|w| w.slots >= slots && w.max_rows >= max_rows)
        {
            return Ok(());
        }
        self.dws = None;
        let ex = &self.exec;
        let dg = &self.cfg.decoder;
        let (d, hd, hq, hk) = (dg.d, dg.head_dim, dg.heads, dg.kv_heads);
        let voff = slots * MAX_DEC_POS * hk * hd;
        let mut cache = Vec::with_capacity(dg.layers);
        for _ in 0..dg.layers {
            cache.push(ex.alloc_f16(2 * voff)?);
        }
        let ws = DecodeWs {
            slots,
            max_rows,
            cache,
            voff,
            arena: ex.alloc_f16(slots * self.cross_slot_halves())?,
            ids: ex.alloc_u32(max_rows)?,
            pos: ex.alloc_u32(max_rows)?,
            slot: ex.alloc_u32(max_rows)?,
            clen: ex.alloc_u32(max_rows)?,
            x: ex.alloc(max_rows * d)?,
            xn: ex.alloc_f16(max_rows * d)?,
            qkv: ex.alloc_f16(max_rows * (hq + 2 * hk) * hd)?,
            q: ex.alloc_f16(max_rows * d)?,
            att: ex.alloc_f16(max_rows * d)?,
            h: ex.alloc_f16(max_rows * dg.ff)?,
            scratch: ex.alloc(max_rows * d.max(dg.vocab))?,
            logits: ex.alloc(max_rows * dg.vocab)?,
            pick: ex.alloc_u32(max_rows)?,
            lp: ex.alloc(max_rows)?,
        };
        self.dws = Some(ws);
        Ok(())
    }

    /// A chunk of the last encoder pass into `slot`'s cross K / V.
    pub fn admit_cross(&mut self, chunk: usize, slot: usize) -> Result<usize, GpuModelError> {
        let mut dws = self.dws.take().ok_or_else(|| bad("no decode state"))?;
        let r = if slot < dws.slots {
            self.cross_into(chunk, &mut dws.arena, slot)
        } else {
            Err(bad("slot outside the decode state"))
        };
        self.dws = Some(dws);
        r
    }

    /// One batched decoder step over `rows`.
    pub fn step(&mut self, rows: &[DecodeRow]) -> Result<DecodeOut, GpuModelError> {
        let mut ws = self.dws.take().ok_or_else(|| bad("no decode state"))?;
        let r = self.step_in(&mut ws, rows);
        self.dws = Some(ws);
        r
    }

    fn step_in(&self, ws: &mut DecodeWs, rows: &[DecodeRow]) -> Result<DecodeOut, GpuModelError> {
        let n = rows.len();
        if n == 0 {
            return Ok(DecodeOut::default());
        }
        if n > ws.max_rows {
            return Err(bad("step past the decode state's rows"));
        }
        if rows.iter().any(|r| {
            r.slot as usize >= ws.slots
                || r.pos as usize >= MAX_DEC_POS
                || r.cross_rows == 0
                || r.cross_rows as usize > MAX_CHUNK_ROWS
        }) {
            return Err(bad("a step row outside its slot, position or chunk"));
        }
        let ex = &self.exec;
        let dg = &self.cfg.decoder;
        let (d, hd, hq, hk, eps) = (dg.d, dg.head_dim, dg.heads, dg.kv_heads, dg.eps);
        let ids: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let pos: Vec<u32> = rows.iter().map(|r| r.pos).collect();
        let slot: Vec<u32> = rows.iter().map(|r| r.slot).collect();
        let clen: Vec<u32> = rows.iter().map(|r| r.cross_rows).collect();
        ex.upload_u32(&ids, &mut ws.ids)?;
        ex.upload_u32(&pos, &mut ws.pos)?;
        ex.upload_u32(&slot, &mut ws.slot)?;
        ex.upload_u32(&clen, &mut ws.clen)?;
        ex.ca_embed(&ws.ids, &self.embed, &mut ws.x, n)?;
        let qkv_w = (hq + 2 * hk) * hd;
        let layers = self.dec.len();
        let cross = CaAttn {
            rows: n,
            hq,
            hk: hq,
            hd,
            max_pos: MAX_CHUNK_ROWS,
            kv_stride: layers * 2 * d,
            slot_stride: self.cross_slot_halves(),
            eps,
        };
        let selfa = CaAttn {
            rows: n,
            hq,
            hk,
            hd,
            max_pos: MAX_DEC_POS,
            kv_stride: 0,
            slot_stride: 0,
            eps,
        };
        // every width takes slot 1171, whose rows do not depend on what else
        // rides the step (a pack without it falls back to the rings, whose
        // tile and GEMV-band elections move with the width)
        let gv = ex.has_ca_gemv();
        for (li, l) in self.dec.iter().enumerate() {
            // self-attention (k / v appended to the slot's cache first)
            ex.ca_rms_h((&ws.x, 0), &l.n_self, &mut ws.xn, n, d, eps)?;
            lin_h(ex, gv, &l.qkv, &ws.xn, &mut ws.qkv, n)?;
            ex.ca_qk_rope(
                &mut ws.qkv,
                (&l.qn, &l.kn),
                &ws.pos,
                (&self.dec_rope.cos, &self.dec_rope.sin),
                Some((&ws.slot, &mut ws.cache[li], ws.voff, MAX_DEC_POS)),
                (n, hq, hk, hd),
                eps,
            )?;
            ex.ca_dec_attn(
                (&ws.qkv, qkv_w),
                (&ws.cache[li], ws.voff),
                &ws.slot,
                &ws.pos,
                None,
                &mut ws.att,
                selfa,
            )?;
            lin_res(
                ex,
                gv,
                &l.o,
                &ws.att,
                &mut ws.x,
                &self.zero_bias,
                &mut ws.scratch,
                n,
            )?;
            // cross-attention
            ex.ca_rms_h((&ws.x, 0), &l.n_cross, &mut ws.xn, n, d, eps)?;
            lin_h(ex, gv, &l.cq, &ws.xn, &mut ws.q, n)?;
            ex.ca_dec_attn(
                (&ws.q, d),
                (&ws.arena, li * 2 * d),
                &ws.slot,
                &ws.clen,
                Some(&l.cqn),
                &mut ws.att,
                cross,
            )?;
            lin_res(
                ex,
                gv,
                &l.co,
                &ws.att,
                &mut ws.x,
                &self.zero_bias,
                &mut ws.scratch,
                n,
            )?;
            // SwiGLU MLP
            ex.ca_rms_h((&ws.x, 0), &l.n_ffn, &mut ws.xn, n, d, eps)?;
            if gv {
                ex.ca_gemv(&l.gu, &ws.xn, CaGvOut::SwiGlu(&mut ws.h), None, n)?;
            } else {
                ex.ca_gemm_glu(&l.gu, &ws.xn, &mut ws.h, &self.zero_bias, n, false)?;
            }
            lin_res(
                ex,
                gv,
                &l.dn,
                &ws.h,
                &mut ws.x,
                &self.zero_bias,
                &mut ws.scratch,
                n,
            )?;
        }
        ex.ca_rms_h((&ws.x, 0), &self.dec_norm, &mut ws.xn, n, d, eps)?;
        if gv {
            ex.ca_gemv(&self.embed, &ws.xn, CaGvOut::F32(&mut ws.logits), None, n)?;
        } else {
            ex.matvec_batch_f16(&self.embed, &ws.xn, &mut ws.logits, n)?;
        }
        ex.ca_pick(&ws.logits, &mut ws.pick, &mut ws.lp, n, dg.vocab)?;
        Ok(DecodeOut {
            ids: ex.to_host_u32_len(&ws.pick, n)?,
            logprobs: ex.to_host_len(&ws.lp, n)?,
        })
    }

    /// The last step's logits of one row, for the gates.
    pub fn step_logits(&self, row: usize) -> Result<Vec<f32>, GpuModelError> {
        let ws = self.dws.as_ref().ok_or_else(|| bad("no decode state"))?;
        let v = self.cfg.decoder.vocab;
        let all = self.exec.to_host_len(&ws.logits, (row + 1) * v)?;
        Ok(all[row * v..].to_vec())
    }

    /// Greedy transcripts of the last pass's chunks, one slot each: the
    /// prompts' rows in one step, then one row per live sequence a step until
    /// each emits `<|endoftext|>` or reaches the checkpoint's `max_length`.
    /// The plain loop the gates drive; serving batches across passes.
    pub fn greedy(&mut self, prompts: &[Vec<u32>]) -> Result<Vec<Vec<u32>>, GpuModelError> {
        let chunks = self.ws.as_ref().map_or(0, |w| w.chunks.len());
        if prompts.len() != chunks || chunks == 0 {
            return Err(bad("one prompt per chunk of the last pass"));
        }
        let plen = prompts.iter().map(Vec::len).max().unwrap_or(0);
        self.prepare_decode(chunks, chunks * plen.max(1))?;
        let mut cross = Vec::with_capacity(chunks);
        for i in 0..chunks {
            cross.push(self.admit_cross(i, i)? as u32);
        }
        let max_len = self.cfg.max_length.min(MAX_DEC_POS);
        let eos = self.cfg.eos;
        let mut seqs: Vec<Vec<u32>> = prompts.to_vec();
        let mut live: Vec<bool> = vec![true; chunks];
        // the prompts, every row at once
        let mut rows = Vec::new();
        let mut last = Vec::new();
        for (s, p) in prompts.iter().enumerate() {
            for (i, &t) in p.iter().enumerate() {
                rows.push(DecodeRow {
                    slot: s as u32,
                    token: t,
                    pos: i as u32,
                    cross_rows: cross[s],
                });
            }
            last.push(rows.len() - 1);
        }
        let out = self.step(&rows)?;
        let mut next: Vec<u32> = last.iter().map(|&i| out.ids[i]).collect();
        loop {
            let mut rows = Vec::new();
            let mut who = Vec::new();
            for s in 0..chunks {
                if !live[s] {
                    continue;
                }
                seqs[s].push(next[s]);
                if next[s] == eos || seqs[s].len() >= max_len {
                    live[s] = false;
                    continue;
                }
                rows.push(DecodeRow {
                    slot: s as u32,
                    token: next[s],
                    pos: (seqs[s].len() - 1) as u32,
                    cross_rows: cross[s],
                });
                who.push(s);
            }
            if rows.is_empty() {
                break;
            }
            let out = self.step(&rows)?;
            for (k, &s) in who.iter().enumerate() {
                next[s] = out.ids[k];
            }
        }
        Ok(seqs)
    }
}

/// A no-bias linear into f16 rows.
fn lin_h(
    ex: &GpuExecutor,
    gv: bool,
    w: &HalfTensor,
    x: &CudaSlice<f16>,
    y: &mut CudaSlice<f16>,
    n: usize,
) -> Result<(), GpuModelError> {
    if gv {
        ex.ca_gemv(w, x, CaGvOut::H16(y), None, n)?;
    } else {
        ex.matvec_batch_f16_h(w, x, y, n)?;
    }
    Ok(())
}

/// A linear onto the f32 residual, its bias added.
#[allow(clippy::too_many_arguments)]
fn lin_res(
    ex: &GpuExecutor,
    gv: bool,
    w: &HalfTensor,
    x: &CudaSlice<f16>,
    res: &mut CudaSlice<f32>,
    bias: &CudaSlice<f32>,
    scratch: &mut CudaSlice<f32>,
    n: usize,
) -> Result<(), GpuModelError> {
    if gv {
        ex.ca_gemv(w, x, CaGvOut::Res(res), Some(bias), n)?;
    } else {
        ex.matvec_batch_f16_bias_res(w, x, res, bias, scratch, n)?;
    }
    Ok(())
}
