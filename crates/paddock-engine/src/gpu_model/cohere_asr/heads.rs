//! The alignment heads over one chunk of the last pass, in the F32 class:
//! the word timestamp (CTC) head's log-probabilities at a text's classes,
//! and the word boundary head's (start, end) logits per 10 ms frame.

use cudarc::driver::CudaSlice;

use super::*;
use crate::gpu::{DiarEpi, DiarWeights};

/// The heads' planes, sized for one chunk.
pub(crate) struct HeadsWs {
    ctc: CudaSlice<f32>,
    cls: CudaSlice<u32>,
    lp: CudaSlice<f32>,
    enc: CudaSlice<f32>,
    h: CudaSlice<f32>,
    col: CudaSlice<f32>,
    y: CudaSlice<f32>,
    stats: CudaSlice<u64>,
    out: CudaSlice<f32>,
}

/// Most distinct classes one chunk's text can ask for (its labels + blank).
const MAX_CLASSES: usize = 16384;

impl GpuCohereAsr {
    fn take_heads_ws(&mut self) -> Result<HeadsWs, GpuModelError> {
        match self.hws.take() {
            Some(w) => Ok(w),
            None => self.heads_ws(),
        }
    }

    fn heads_ws(&self) -> Result<HeadsWs, GpuModelError> {
        let ex = &self.exec;
        let hh = self.cfg.heads.hidden;
        let frames = MAX_CHUNK_ROWS * self.cfg.encoder.sub_factor;
        Ok(HeadsWs {
            ctc: ex.alloc(MAX_CHUNK_ROWS * self.heads.ctc_rows)?,
            cls: ex.alloc_u32(MAX_CLASSES)?,
            lp: ex.alloc(MAX_CHUNK_ROWS * MAX_CLASSES)?,
            enc: ex.alloc(MAX_CHUNK_ROWS * hh)?,
            h: ex.alloc(frames * hh)?,
            col: ex.alloc(frames * self.cfg.heads.kernel * hh)?,
            y: ex.alloc(frames * hh)?,
            stats: ex.alloc_u64(2)?,
            out: ex.alloc(frames * 2)?,
        })
    }

    /// Chunk `chunk` of the last pass, which must have kept the heads' inputs.
    fn head_chunk(&self, chunk: usize) -> Result<EncodedChunk, GpuModelError> {
        let ws = self.ws.as_ref().ok_or_else(|| bad("no pass"))?;
        if !ws.heads {
            return Err(bad("the last pass kept no alignment-head inputs"));
        }
        ws.chunks
            .get(chunk)
            .copied()
            .ok_or_else(|| bad("chunk outside the pass"))
    }

    /// The CTC head's logits over `rows` rows of `x` from row `row0`
    /// (`[rows][ctc_rows]`, the padded classes past `ctc_vocab` bias-only
    /// zeros) into `hw.ctc`.
    fn ctc_logits_rows(
        &self,
        hw: &mut HeadsWs,
        x: &CudaSlice<f32>,
        row0: usize,
        rows: usize,
    ) -> Result<(), GpuModelError> {
        let d = self.cfg.encoder.d;
        self.exec.diar_gemm(
            (x, row0 * d),
            DiarWeights::Bf16(&self.heads.ctc),
            Some(&self.heads.ctc_b),
            &mut hw.ctc,
            (d, self.heads.ctc_rows, rows),
            DiarEpi::Store,
            None,
        )?;
        Ok(())
    }

    fn ctc_logits_into(
        &self,
        hw: &mut HeadsWs,
        chunk: usize,
    ) -> Result<EncodedChunk, GpuModelError> {
        let ch = self.head_chunk(chunk)?;
        let ws = self.ws.as_ref().ok_or_else(|| bad("no pass"))?;
        self.ctc_logits_rows(hw, &ws.h_ts, ch.row0, ch.rows)?;
        Ok(ch)
    }

    fn check_classes(&self, classes: &[u32]) -> Result<(), GpuModelError> {
        if classes.is_empty() || classes.len() > MAX_CLASSES {
            return Err(bad("class count outside the heads' planes"));
        }
        if classes
            .iter()
            .any(|&c| c as usize >= self.cfg.heads.ctc_vocab)
        {
            return Err(bad("a class outside the CTC vocabulary"));
        }
        Ok(())
    }

    /// The log-softmax of `rows` rows of `hw.ctc` at `classes`.
    fn ctc_gather(
        &self,
        hw: &mut HeadsWs,
        rows: usize,
        classes: &[u32],
    ) -> Result<Vec<f32>, GpuModelError> {
        self.exec.upload_u32(classes, &mut hw.cls)?;
        self.exec.ca_ctc_lp(
            &hw.ctc,
            self.heads.ctc_rows,
            self.cfg.heads.ctc_vocab,
            &hw.cls,
            classes.len(),
            &mut hw.lp,
            rows,
        )?;
        Ok(self.exec.to_host_len(&hw.lp, rows * classes.len())?)
    }

    /// The word timestamp head's log-softmax at `classes` (CTC class ids),
    /// `[rows][classes.len()]` for chunk `chunk` of the last pass.
    pub fn ctc_logprobs(
        &mut self,
        chunk: usize,
        classes: &[u32],
    ) -> Result<Vec<f32>, GpuModelError> {
        let mut hw = self.take_heads_ws()?;
        let r = self.check_classes(classes).and_then(|()| {
            let ch = self.ctc_logits_into(&mut hw, chunk)?;
            self.ctc_gather(&mut hw, ch.rows, classes)
        });
        self.hws = Some(hw);
        r
    }

    /// Room to keep the word timestamp head's input of `slots` chunks past
    /// their pass: a chunk's decode outlives the pass, and the text it times
    /// arrives at the decode's end.
    pub fn prepare_keep(&mut self, slots: usize) -> Result<(), GpuModelError> {
        let n = slots * MAX_CHUNK_ROWS * self.cfg.encoder.d;
        if self.kept.as_ref().is_some_and(|k| k.len() >= n) {
            return Ok(());
        }
        self.kept = None;
        self.kept = Some(self.exec.alloc(n)?);
        Ok(())
    }

    /// Chunk `chunk` of the last pass's word timestamp head input into `slot`.
    pub fn keep_ts(&mut self, chunk: usize, slot: usize) -> Result<(), GpuModelError> {
        let ch = self.head_chunk(chunk)?;
        let d = self.cfg.encoder.d;
        let ws = self.ws.as_ref().ok_or_else(|| bad("no pass"))?;
        let kept = self.kept.as_mut().ok_or_else(|| bad("no keep room"))?;
        if (slot + 1) * MAX_CHUNK_ROWS * d > kept.len() {
            return Err(bad("slot outside the keep room"));
        }
        self.exec.copy_region(
            &ws.h_ts,
            ch.row0 * d,
            kept,
            slot * MAX_CHUNK_ROWS * d,
            ch.rows * d,
        )?;
        Ok(())
    }

    /// [`Self::ctc_logprobs`] over a chunk of `rows` rows kept in `slot`.
    pub fn ctc_logprobs_kept(
        &mut self,
        slot: usize,
        rows: usize,
        classes: &[u32],
    ) -> Result<Vec<f32>, GpuModelError> {
        let mut hw = self.take_heads_ws()?;
        let r = self.check_classes(classes).and_then(|()| {
            let kept = self.kept.as_ref().ok_or_else(|| bad("no keep room"))?;
            if rows > MAX_CHUNK_ROWS
                || (slot + 1) * MAX_CHUNK_ROWS * self.cfg.encoder.d > kept.len()
            {
                return Err(bad("slot outside the keep room"));
            }
            self.ctc_logits_rows(&mut hw, kept, slot * MAX_CHUNK_ROWS, rows)?;
            self.ctc_gather(&mut hw, rows, classes)
        });
        self.hws = Some(hw);
        r
    }

    /// The CTC head's raw logits `[rows][ctc_vocab]`, for the gates.
    pub fn ctc_logits(&mut self, chunk: usize) -> Result<Vec<f32>, GpuModelError> {
        let mut hw = self.take_heads_ws()?;
        let r = self.ctc_logits_into(&mut hw, chunk).and_then(|ch| {
            let (w, v) = (self.heads.ctc_rows, self.cfg.heads.ctc_vocab);
            let all = self.exec.to_host_len(&hw.ctc, ch.rows * w)?;
            Ok(all
                .chunks_exact(w)
                .flat_map(|r| r[..v].iter().copied())
                .collect())
        });
        self.hws = Some(hw);
        r
    }

    /// The word boundary head's (start, end) logits for each valid 10 ms
    /// frame of chunk `chunk` of the last pass, `[frames][2]`.
    pub fn boundary_logits(&mut self, chunk: usize) -> Result<Vec<f32>, GpuModelError> {
        let mut hw = self.take_heads_ws()?;
        let r = self.boundary_in(&mut hw, chunk);
        self.hws = Some(hw);
        r
    }

    fn boundary_in(&self, hw: &mut HeadsWs, chunk: usize) -> Result<Vec<f32>, GpuModelError> {
        let ch = self.head_chunk(chunk)?;
        let ws = self.ws.as_ref().ok_or_else(|| bad("no pass"))?;
        let ex = &self.exec;
        let (d, hh, k) = (
            self.cfg.encoder.d,
            self.cfg.heads.hidden,
            self.cfg.heads.kernel,
        );
        let hd = &self.heads;
        // the encoder projection of block bd's rows
        ex.diar_gemm(
            (&ws.h_bd, ch.row0 * d),
            DiarWeights::Bf16(&hd.enc_proj),
            Some(&hd.enc_proj_b),
            &mut hw.enc,
            (d, hh, ch.rows),
            DiarEpi::Store,
            None,
        )?;
        let f = ch.frames;
        let mel = self.cfg.encoder.mel;
        // projector: expanded rows + sub-frame embeddings + the mel conv
        ex.ca_bnd(
            0,
            None,
            Some(&hw.enc),
            Some(&hd.sub),
            Some((&ws.feats, ch.mel_row0 * mel)),
            Some((&hd.mel_w, &hd.mel_b)),
            &mut hw.h,
            None,
            (f, hh, k, 1),
        )?;
        for b in &hd.blocks {
            ex.ca_bnd(
                1,
                Some((&hw.h, 0)),
                None,
                None,
                None,
                Some((&b.gn_w, &b.gn_b)),
                &mut hw.col,
                Some(&mut hw.stats),
                (f, hh, k, b.dil),
            )?;
            ex.diar_gemm(
                (&hw.col, 0),
                DiarWeights::Bf16(&b.conv),
                Some(&b.conv_b),
                &mut hw.y,
                (k * hh, hh, f),
                DiarEpi::Store,
                None,
            )?;
            ex.ca_bnd(
                2,
                None,
                None,
                None,
                None,
                None,
                &mut hw.y,
                None,
                (f, hh, k, b.dil),
            )?;
            ex.diar_gemm(
                (&hw.y, 0),
                DiarWeights::Bf16(&b.pw),
                Some(&b.pw_b),
                &mut hw.h,
                (hh, hh, f),
                DiarEpi::Resid,
                None,
            )?;
        }
        ex.ca_bnd(
            3,
            Some((&hw.h, 0)),
            None,
            None,
            None,
            Some((&hd.cls_w, &hd.cls_b)),
            &mut hw.out,
            None,
            (f, hh, k, 1),
        )?;
        Ok(ex.to_host_len(&hw.out, f * 2)?)
    }
}
