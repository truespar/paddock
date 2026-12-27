//! Encoder passes: whole chunks (each at most 35 s, already dithered and cut
//! by the host) packed back to back.
//!
//! A pass: each chunk's log-mel (the diarization frontend at the chunk's own
//! sample range, valid frames only - the centered STFT's last frame is
//! padding) and its per-bin normalization; the subsampler chunk by chunk
//! (its planes are 64 x the encoder's width at the first stage); then the
//! blocks over every row of the pass at once, the attention and the depthwise
//! conv bounded by each chunk's rows. Rows of different chunks never mix, and
//! no GEMM elects its K order by the pass's row count (the f32 landings take
//! the ring-only slot 894: the elected one K-splits a short pass), so a
//! chunk's planes do not depend on what it was packed with.

use cudarc::driver::CudaSlice;
use half::f16;

use super::*;
use crate::gpu::{CaW8Out, ENC_ATTN_QTILE, ENC_ATTN_TILE_SHIFT, GpuExecutor};

/// What a pass is asked for, per chunk (sample counts of the dithered PCM).
pub struct PassPlan<'a> {
    pub chunks: Vec<&'a [f32]>,
    /// keep the alignment heads' inputs (block outputs) for these chunks
    pub heads: bool,
}

/// Where one chunk landed in the pass.
#[derive(Clone, Copy, Debug)]
pub struct EncodedChunk {
    pub mel_row0: usize,
    /// valid mel frames (samples / hop)
    pub frames: usize,
    pub row0: usize,
    pub rows: usize,
}

/// The planes one pass reads and writes, sized for `max_rows` encoder rows
/// and `max_frames` mel frames.
pub(crate) struct PassWs {
    pub max_rows: usize,
    pub pcm: CudaSlice<f32>,
    pub mel: CudaSlice<f32>,
    pub feats: CudaSlice<f32>,
    pub segs: CudaSlice<u32>,
    pub s1: CudaSlice<f16>,
    pub s2: CudaSlice<f16>,
    pub s3: CudaSlice<f16>,
    pub x: CudaSlice<f32>,
    pub xn: CudaSlice<f16>,
    pub big: CudaSlice<f16>,
    pub att: CudaSlice<f16>,
    pub glu: CudaSlice<f16>,
    pub scratch: CudaSlice<f32>,
    pub proj: CudaSlice<f16>,
    pub h_ts: CudaSlice<f32>,
    pub h_bd: CudaSlice<f32>,
    pub pos: CudaSlice<u32>,
    pub cu: CudaSlice<u32>,
    pub tiles: CudaSlice<u32>,
    /// the FP8 class's e4m3 linear inputs: `[rows][d]` and `[rows][ff]`
    pub qa: CudaSlice<u8>,
    pub qb: CudaSlice<u8>,
    /// the last pass's chunks
    pub chunks: Vec<EncodedChunk>,
    pub heads: bool,
}

impl GpuCohereAsr {
    /// Allocate the pass planes for passes of up to `max_rows` encoder rows
    /// (whole chunks; one chunk is at most `MAX_CHUNK_ROWS`).
    pub fn prepare_pass(&mut self, max_rows: usize) -> Result<(), GpuModelError> {
        let max_rows = max_rows.max(MAX_CHUNK_ROWS);
        if self.ws.as_ref().is_some_and(|w| w.max_rows >= max_rows) {
            return Ok(());
        }
        self.ws = None;
        let ex = &self.exec;
        let e = &self.cfg.encoder;
        let (d, c) = (e.d, e.sub_channels);
        // one chunk's subsampler planes: 35 s = 3500 frames -> 1750 x 64
        let chunk_frames = MAX_CHUNK_ROWS * e.sub_factor;
        let max_frames = max_rows * e.sub_factor;
        let tiles = max_rows / ENC_ATTN_QTILE + max_rows / 64 + 64;
        let fp8 = self.class == EncoderClass::Fp8;
        let ws = PassWs {
            max_rows,
            pcm: ex.alloc(chunk_frames * self.cfg.front.hop + self.cfg.front.n_fft)?,
            mel: ex.alloc(max_frames * e.mel)?,
            feats: ex.alloc(max_frames * e.mel)?,
            segs: ex.alloc_u32(4 * (max_rows + 8))?,
            s1: ex.alloc_f16((chunk_frames / 2 + 1) * (e.mel / 2) * c)?,
            s2: ex.alloc_f16((chunk_frames / 4 + 1) * (e.mel / 4) * c)?,
            s3: ex.alloc_f16((chunk_frames / 4 + 1) * (e.mel / 4) * c)?,
            x: ex.alloc(max_rows * d)?,
            xn: ex.alloc_f16(max_rows * d.max(c * e.mel / 8))?,
            big: ex.alloc_f16(max_rows * (3 * d).max(e.ff))?,
            att: ex.alloc_f16(max_rows * d)?,
            glu: ex.alloc_f16(max_rows * d)?,
            scratch: ex.alloc(max_rows * d.max(self.cfg.decoder.d))?,
            proj: ex.alloc_f16(max_rows * self.cfg.decoder.d)?,
            h_ts: ex.alloc(max_rows * d)?,
            h_bd: ex.alloc(max_rows * d)?,
            pos: ex.alloc_u32(max_rows)?,
            cu: ex.alloc_u32(max_rows + 1)?,
            tiles: ex.alloc_u32(tiles)?,
            qa: ex.alloc_u8(if fp8 { max_rows * d } else { 16 })?,
            qb: ex.alloc_u8(if fp8 { max_rows * e.ff } else { 16 })?,
            chunks: Vec::new(),
            heads: false,
        };
        self.ws = Some(ws);
        Ok(())
    }

    /// One encoder pass over `plan`'s chunks: leaves the projected rows
    /// (`[rows][decoder d]` f16) and, with `heads`, the two block outputs the
    /// alignment heads read, in the pass planes. Returns where each chunk
    /// landed.
    pub fn encode_pass(&mut self, plan: &PassPlan<'_>) -> Result<Vec<EncodedChunk>, GpuModelError> {
        let hop = self.cfg.front.hop;
        let mut chunks = Vec::with_capacity(plan.chunks.len());
        let (mut mel_rows, mut rows) = (0usize, 0usize);
        for pcm in &plan.chunks {
            let frames = pcm.len() / hop;
            let r = self.cfg.encoder_rows(pcm.len());
            if frames == 0 || r == 0 || r > MAX_CHUNK_ROWS {
                return Err(bad(format!(
                    "a chunk of {} samples is outside one encoder window",
                    pcm.len()
                )));
            }
            chunks.push(EncodedChunk {
                mel_row0: mel_rows,
                frames,
                row0: rows,
                rows: r,
            });
            mel_rows += frames;
            rows += r;
        }
        self.prepare_pass(rows)?;
        let ex = self.exec.clone();
        let mut ws = self.ws.take().ok_or_else(|| bad("no pass planes"))?;
        let res = self.encode_into(&ex, &mut ws, plan, &chunks, mel_rows, rows);
        ws.chunks = chunks.clone();
        ws.heads = plan.heads;
        self.ws = Some(ws);
        res.map(|()| chunks)
    }

    fn encode_into(
        &mut self,
        ex: &GpuExecutor,
        ws: &mut PassWs,
        plan: &PassPlan<'_>,
        chunks: &[EncodedChunk],
        mel_rows: usize,
        rows: usize,
    ) -> Result<(), GpuModelError> {
        let e = &self.cfg.encoder;
        let (d, c, mel) = (e.d, e.sub_channels, e.mel);
        // ---- log-mel, chunk by chunk, into the packed rows
        for (ch, pcm) in chunks.iter().zip(&plan.chunks) {
            ex.upload_f32(pcm, &mut ws.pcm)?;
            ex.ca_frontend(
                &ws.pcm,
                (
                    &self.front.window,
                    &self.front.fb,
                    &self.front.spans,
                    &self.front.twiddle,
                ),
                (&mut ws.mel, ch.mel_row0 * self.cfg.encoder.mel),
                pcm.len(),
                ch.frames,
            )?;
        }
        let segs: Vec<u32> = chunks
            .iter()
            .flat_map(|c| [c.mel_row0 as u32, c.frames as u32, c.frames as u32])
            .collect();
        ex.upload_u32(&segs, &mut ws.segs)?;
        ex.ca_mel_norm(&ws.mel, &mut ws.feats, &ws.segs, chunks.len(), mel_rows)?;

        // ---- subsampler, chunk by chunk, onto the residual rows
        ex.zero_region(&mut ws.x, 0, rows * d)?;
        let fq = mel / e.sub_factor;
        for ch in chunks {
            let t1 = (ch.frames - 1) / 2 + 1;
            let t2 = (t1 - 1) / 2 + 1;
            let t3 = (t2 - 1) / 2 + 1;
            debug_assert_eq!(t3, ch.rows);
            ex.upload_u32(
                &[ch.mel_row0 as u32, ch.frames as u32, 0, t1 as u32],
                &mut ws.segs,
            )?;
            ex.ca_sub_stem(
                &ws.feats,
                &self.sub.stem_w,
                &self.sub.stem_b,
                &mut ws.s1,
                &ws.segs,
                1,
                t1,
                c,
            )?;
            // stage 2: depthwise over [t1][64][C] -> [t2][32][C], pointwise + SiLU
            ex.upload_u32(&[0, t1 as u32, 0, t2 as u32], &mut ws.segs)?;
            ex.ca_sub_dw(
                &ws.s1,
                &self.sub.dw[0].0,
                &self.sub.dw[0].1,
                &mut ws.s2,
                &ws.segs,
                1,
                t2,
                c,
                mel / 2,
            )?;
            ex.matvec_batch_f16_h_silu(
                &self.sub.pw[0].0,
                &ws.s2,
                &mut ws.s3,
                Some(&self.sub.pw[0].1),
                t2 * (mel / 4),
            )?;
            // stage 3: [t2][32][C] -> [t3][16][C]
            ex.upload_u32(&[0, t2 as u32, 0, t3 as u32], &mut ws.segs)?;
            ex.ca_sub_dw(
                &ws.s3,
                &self.sub.dw[1].0,
                &self.sub.dw[1].1,
                &mut ws.s2,
                &ws.segs,
                1,
                t3,
                c,
                mel / 4,
            )?;
            ex.matvec_batch_f16_h_silu(
                &self.sub.pw[1].0,
                &ws.s2,
                &mut ws.xn,
                Some(&self.sub.pw[1].1),
                t3 * fq,
            )?;
            // the flattening linear: [t3][fq * C] rows onto the residual
            res_gemm(
                ex,
                &self.sub.out,
                &ws.xn,
                (&mut ws.x, ch.row0),
                &self.sub.out_b,
                &mut ws.scratch,
                t3,
            )?;
        }

        if self.trace_after.contains(&usize::MAX) {
            let x = ex.to_host_len(&ws.x, rows * d)?;
            self.traced.push((usize::MAX, x));
        }
        // ---- the pass's row geometry: positions, chunk offsets, attention tiles
        let mut pos = Vec::with_capacity(rows);
        let mut cu = Vec::with_capacity(chunks.len() + 1);
        let mut tiles = Vec::new();
        for (i, ch) in chunks.iter().enumerate() {
            cu.push(ch.row0 as u32);
            pos.extend(0..ch.rows as u32);
            for t in 0..ch.rows.div_ceil(ENC_ATTN_QTILE) {
                tiles.push(((i as u32) << ENC_ATTN_TILE_SHIFT) | t as u32);
            }
        }
        cu.push(rows as u32);
        ex.upload_u32(&pos, &mut ws.pos)?;
        ex.upload_u32(&cu, &mut ws.cu)?;
        ex.upload_u32(&tiles, &mut ws.tiles)?;

        // ---- the blocks
        let eps = e.eps;
        let n = chunks.len();
        for (li, l) in self.layers.iter().enumerate() {
            match &l.lin {
                EncLins::F16 {
                    ff1_gu,
                    ff1_dn,
                    qkv,
                    o,
                    pw1,
                    ff2_gu,
                    ff2_dn,
                } => {
                    // FFN 1 (the 0.5 rides the down projection)
                    ex.ca_rms_h((&ws.x, 0), &l.n_ff1, &mut ws.xn, rows, d, eps)?;
                    ex.ca_gemm_glu(ff1_gu, &ws.xn, &mut ws.big, &l.ff1_gu_b, rows, false)?;
                    res_gemm(
                        ex,
                        ff1_dn,
                        &ws.big,
                        (&mut ws.x, 0),
                        &l.ff1_dn_b,
                        &mut ws.scratch,
                        rows,
                    )?;
                    // self-attention
                    ex.ca_rms_h((&ws.x, 0), &l.n_att, &mut ws.xn, rows, d, eps)?;
                    ex.matvec_batch_f16_h(qkv, &ws.xn, &mut ws.big, rows)?;
                    self.attention(ex, ws, l, rows, tiles.len())?;
                    res_gemm(
                        ex,
                        o,
                        &ws.att,
                        (&mut ws.x, 0),
                        &l.o_b,
                        &mut ws.scratch,
                        rows,
                    )?;
                    // conv module
                    ex.ca_rms_h((&ws.x, 0), &l.n_conv, &mut ws.xn, rows, d, eps)?;
                    ex.ca_gemm_glu(pw1, &ws.xn, &mut ws.glu, &l.pw1_b, rows, true)?;
                    self.conv_tail(ex, ws, l, rows, n)?;
                    // FFN 2
                    ex.ca_rms_h((&ws.x, 0), &l.n_ff2, &mut ws.xn, rows, d, eps)?;
                    ex.ca_gemm_glu(ff2_gu, &ws.xn, &mut ws.big, &l.ff2_gu_b, rows, false)?;
                    res_gemm(
                        ex,
                        ff2_dn,
                        &ws.big,
                        (&mut ws.x, 0),
                        &l.ff2_dn_b,
                        &mut ws.scratch,
                        rows,
                    )?;
                }
                EncLins::Fp8 {
                    ff1_gu,
                    ff1_dn,
                    qkv,
                    o,
                    pw1,
                    ff2_gu,
                    ff2_dn,
                } => {
                    // every linear's input lands in e4m3 at that linear's
                    // static scale straight from what produced it
                    let ffn = |ws: &mut PassWs,
                               norm: &CudaSlice<f32>,
                               gu: &Fp8Lin,
                               gub,
                               dn: &Fp8Lin,
                               dnb| {
                        ex.ca_rms_q(&ws.x, norm, &mut ws.qa, (rows, d), eps, gu.sx)?;
                        ex.ca_w8a8_gemm(
                            &gu.w,
                            &gu.sw,
                            &ws.qa,
                            CaW8Out::SwiGluQ(&mut ws.qb, dn.sx),
                            Some(gub),
                            gu.sx,
                            (gu.inp, gu.out, rows),
                        )?;
                        ex.ca_w8a8_gemm(
                            &dn.w,
                            &dn.sw,
                            &ws.qb,
                            CaW8Out::Res(&mut ws.x),
                            Some(dnb),
                            dn.sx,
                            (dn.inp, dn.out, rows),
                        )
                    };
                    ffn(ws, &l.n_ff1, ff1_gu, &l.ff1_gu_b, ff1_dn, &l.ff1_dn_b)?;
                    // self-attention
                    ex.ca_rms_q(&ws.x, &l.n_att, &mut ws.qa, (rows, d), eps, qkv.sx)?;
                    ex.ca_w8a8_gemm(
                        &qkv.w,
                        &qkv.sw,
                        &ws.qa,
                        CaW8Out::H16(&mut ws.big),
                        None,
                        qkv.sx,
                        (qkv.inp, qkv.out, rows),
                    )?;
                    self.attention(ex, ws, l, rows, tiles.len())?;
                    ex.tr_quant_e4m3_h(&ws.att, &mut ws.qa, rows * d, 1.0 / o.sx)?;
                    ex.ca_w8a8_gemm(
                        &o.w,
                        &o.sw,
                        &ws.qa,
                        CaW8Out::Res(&mut ws.x),
                        Some(&l.o_b),
                        o.sx,
                        (o.inp, o.out, rows),
                    )?;
                    // conv module (pointwise_conv2 stays 16-bit)
                    ex.ca_rms_q(&ws.x, &l.n_conv, &mut ws.qa, (rows, d), eps, pw1.sx)?;
                    ex.ca_w8a8_gemm(
                        &pw1.w,
                        &pw1.sw,
                        &ws.qa,
                        CaW8Out::Glu(&mut ws.glu),
                        Some(&l.pw1_b),
                        pw1.sx,
                        (pw1.inp, pw1.out, rows),
                    )?;
                    self.conv_tail(ex, ws, l, rows, n)?;
                    ffn(ws, &l.n_ff2, ff2_gu, &l.ff2_gu_b, ff2_dn, &l.ff2_dn_b)?;
                }
            }
            if self.trace_after.contains(&li) {
                let x = ex.to_host_len(&ws.x, rows * d)?;
                self.traced.push((li, x));
            }
            if plan.heads {
                if li == self.cfg.heads.timestamp_layer {
                    ex.copy_region(&ws.x, 0, &mut ws.h_ts, 0, rows * d)?;
                }
                if li == self.cfg.heads.boundary_layer {
                    ex.copy_region(&ws.x, 0, &mut ws.h_bd, 0, rows * d)?;
                }
            }
        }
        // final norm, then the projector to the decoder's width
        ex.ca_rms_h((&ws.x, 0), &self.final_norm, &mut ws.xn, rows, d, eps)?;
        ex.matvec_batch_f16_h(&self.proj, &ws.xn, &mut ws.proj, rows)?;
        Ok(())
    }

    /// q/k norm + rope on `ws.big`'s q|k|v rows, then the chunk-masked
    /// attention into `ws.att`.
    fn attention(
        &self,
        ex: &GpuExecutor,
        ws: &mut PassWs,
        l: &EncLayer,
        rows: usize,
        tiles: usize,
    ) -> Result<(), GpuModelError> {
        let e = &self.cfg.encoder;
        ex.ca_qk_rope(
            &mut ws.big,
            (&l.qn, &l.kn),
            &ws.pos,
            (&self.enc_rope.cos, &self.enc_rope.sin),
            None,
            (rows, e.heads, e.heads, e.head_dim),
            e.eps,
        )?;
        ex.enc_attn_h(
            &ws.big,
            &ws.cu,
            &ws.tiles,
            tiles,
            None,
            None,
            &mut ws.att,
            rows,
            e.heads,
            e.head_dim,
            0,
        )?;
        Ok(())
    }

    /// The conv module past its GLU (`ws.glu`): the depthwise conv with the
    /// folded BatchNorm and SiLU, then pointwise_conv2 onto the residual.
    fn conv_tail(
        &self,
        ex: &GpuExecutor,
        ws: &mut PassWs,
        l: &EncLayer,
        rows: usize,
        n: usize,
    ) -> Result<(), GpuModelError> {
        let e = &self.cfg.encoder;
        ex.ca_dwconv(
            &ws.glu,
            &l.dw_w,
            &l.dw_b,
            &mut ws.att,
            &ws.cu,
            n,
            (rows, e.d, e.conv_kernel),
        )?;
        res_gemm(
            ex,
            &l.pw2,
            &ws.att,
            (&mut ws.x, 0),
            &l.pw2_b,
            &mut ws.scratch,
            rows,
        )?;
        Ok(())
    }

    /// A chunk of the last pass's cross K / V rows into a slot of the arena
    /// (`[slot][MAX_CHUNK_ROWS][L][2][d]` f16), the keys RMSNorm'd.
    pub fn cross_into(
        &mut self,
        chunk: usize,
        arena: &mut CudaSlice<f16>,
        slot: usize,
    ) -> Result<usize, GpuModelError> {
        let ws = self.ws.as_ref().ok_or_else(|| bad("no pass"))?;
        let ch = *ws
            .chunks
            .get(chunk)
            .ok_or_else(|| bad("chunk outside the pass"))?;
        let dg = &self.cfg.decoder;
        let base = slot * self.cross_slot_halves();
        self.exec.ca_gemm_h_at(
            &self.cross_kv,
            (&ws.proj, ch.row0 * dg.d),
            (arena, base),
            ch.rows,
        )?;
        self.exec.ca_kv_norm(
            (arena, base),
            &self.cross_kn,
            ch.rows,
            self.dec.len(),
            dg.heads,
            dg.head_dim,
            dg.eps,
        )?;
        Ok(ch.rows)
    }

    /// A plane of the last pass to the host, for the gates: "x" the residual
    /// (the last block's output before the final norm), "h_ts" / "h_bd" the
    /// alignment heads' inputs, "enc" the final-normed rows (f16), "proj",
    /// "feats" the normalized mel.
    pub fn pass_plane(&self, name: &str, chunk: usize) -> Result<Vec<f32>, GpuModelError> {
        let ws = self.ws.as_ref().ok_or_else(|| bad("no pass"))?;
        let ch = *ws
            .chunks
            .get(chunk)
            .ok_or_else(|| bad("chunk outside the pass"))?;
        let d = self.cfg.encoder.d;
        let f32_rows = |b: &CudaSlice<f32>,
                        r0: usize,
                        n: usize,
                        w: usize|
         -> Result<Vec<f32>, GpuModelError> {
            let all = self.exec.to_host_len(b, (r0 + n) * w)?;
            Ok(all[r0 * w..].to_vec())
        };
        let f16_rows = |b: &CudaSlice<f16>,
                        r0: usize,
                        n: usize,
                        w: usize|
         -> Result<Vec<f32>, GpuModelError> {
            let all = self.exec.to_host_f16_len(b, (r0 + n) * w)?;
            Ok(all[r0 * w..].iter().map(|x| x.to_f32()).collect())
        };
        match name {
            "x" => f32_rows(&ws.x, ch.row0, ch.rows, d),
            "h_ts" => f32_rows(&ws.h_ts, ch.row0, ch.rows, d),
            "h_bd" => f32_rows(&ws.h_bd, ch.row0, ch.rows, d),
            "enc" => f16_rows(&ws.xn, ch.row0, ch.rows, d),
            "proj" => f16_rows(&ws.proj, ch.row0, ch.rows, self.cfg.decoder.d),
            "feats" => f32_rows(&ws.feats, ch.mel_row0, ch.frames, self.cfg.encoder.mel),
            "mel" => f32_rows(&ws.mel, ch.mel_row0, ch.frames, self.cfg.encoder.mel),
            _ => Err(bad(format!("no pass plane {name}"))),
        }
    }
}

/// `y[row0..] += W x + bias` onto the f32 residual, `rows` rows: the
/// ring-only GEMM (slot 894) where the pack carries it - its rows never move
/// with the row count of the call - else the elected landing (slot 835),
/// which K-splits a short pass.
fn res_gemm(
    ex: &GpuExecutor,
    w: &HalfTensor,
    x: &CudaSlice<f16>,
    y: (&mut CudaSlice<f32>, usize),
    bias: &CudaSlice<f32>,
    scratch: &mut CudaSlice<f32>,
    rows: usize,
) -> Result<(), GpuModelError> {
    if ex.has_f16_gemm_ring() {
        ex.f16_gemm_ring_rows(w, x, 0, y.0, y.1, rows, Some(bias))?;
    } else {
        let off = y.1 * w.dims[1];
        ex.ca_gemm_bias_res_at(w, (x, 0), (y.0, off), bias, scratch, rows)?;
    }
    Ok(())
}
