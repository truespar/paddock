//! Cohere Transcribe 2's kernels (asr/cohere_asr.cuh, slots 1156-1168) and
//! the f16-ring GEMM entries at element offsets the lane needs (a chunk's rows
//! inside a pass, a slot's rows inside the cross K/V arena). The model side is
//! `gpu_model/cohere_asr`.

use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::f16;

use super::error::check;
use super::{GpuError, GpuExecutor, HalfTensor};

fn need(ok: bool, what: &str) -> Result<(), GpuError> {
    if ok {
        Ok(())
    } else {
        Err(GpuError::Unsupported(format!("cohere_asr: {what}")))
    }
}

/// A device plane and an element offset into it.
pub type CaIn<'a, T> = (&'a CudaSlice<T>, usize);

/// Where the FP8 GEMM (slot 1169) lands: f16 rows (q|k|v), onto the f32
/// residual (o / down, bias added), the gated SwiGLU quantized to e4m3 at the
/// down projection's input scale, or the GLU as f16 rows.
pub enum CaW8Out<'a> {
    H16(&'a mut CudaSlice<f16>),
    Res(&'a mut CudaSlice<f32>),
    SwiGluQ(&'a mut CudaSlice<u8>, f32),
    Glu(&'a mut CudaSlice<f16>),
}

/// Where the decode GEMV (slot 1171) lands: f16 rows, onto the f32
/// residual (bias added), the gated SwiGLU as f16 rows, or f32 rows.
pub enum CaGvOut<'a> {
    H16(&'a mut CudaSlice<f16>),
    Res(&'a mut CudaSlice<f32>),
    SwiGlu(&'a mut CudaSlice<f16>),
    F32(&'a mut CudaSlice<f32>),
}

/// The decode-attention call's shape (slot 1165).
#[derive(Clone, Copy, Debug)]
pub struct CaAttn {
    pub rows: usize,
    pub hq: usize,
    pub hk: usize,
    pub hd: usize,
    /// the self cache's positions per slot (self only)
    pub max_pos: usize,
    /// cross only: halves between consecutive key rows, and between slots
    pub kv_stride: usize,
    pub slot_stride: usize,
    pub eps: f32,
}

impl GpuExecutor {
    /// The whole lane's slots, plus the f16 ring entries and the stored-weight
    /// GEMM it rides.
    pub fn has_cohere_asr(&self) -> bool {
        let k = &self.kernels;
        k.ca_mel_norm.is_some()
            && k.ca_sub_stem.is_some()
            && k.ca_sub_dw.is_some()
            && k.ca_rms_h.is_some()
            && k.ca_qk_rope.is_some()
            && k.ca_dwconv.is_some()
            && k.ca_gemm_glu.is_some()
            && k.ca_kv_norm.is_some()
            && k.ca_embed.is_some()
            && k.ca_dec_attn.is_some()
            && k.ca_pick.is_some()
            && k.ca_ctc_lp.is_some()
            && k.ca_bnd.is_some()
            && k.f16_gemm_h.is_some()
            && k.f16_gemm_h_silu.is_some()
            && k.f16_gemm_bias_res.is_some()
            && k.enc_attn_h.is_some()
            && k.diar_frontend.is_some()
            && k.diar_gemm.is_some()
    }

    /// The diarization frontend (slot 718) over one chunk: `pcm` holds the
    /// chunk's `samples` from its first, `frames` log-mel rows land in `out`
    /// from an element offset.
    pub fn ca_frontend(
        &self,
        pcm: &CudaSlice<f32>,
        planes: (
            &CudaSlice<f32>,
            &CudaSlice<f32>,
            &CudaSlice<u32>,
            &CudaSlice<f32>,
        ),
        out: (&mut CudaSlice<f32>, usize),
        samples: usize,
        frames: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .diar_frontend
            .ok_or(GpuError::MissingOp("diar_frontend"))?;
        need(
            pcm.len() >= samples
                && planes.0.len() >= 512
                && planes.1.len() >= 128 * 257
                && planes.2.len() >= 256
                && planes.3.len() >= 512
                && out.0.len() >= out.1 + frames * 128
                && frames <= samples / 160
                && samples <= u32::MAX as usize,
            "frontend buffers under the geometry",
        )?;
        let (pp, _g1) = pcm.device_ptr(&self.stream);
        let (wp, _g2) = planes.0.device_ptr(&self.stream);
        let (fp, _g3) = planes.1.device_ptr(&self.stream);
        let (sp, _g4) = planes.2.device_ptr(&self.stream);
        let (tp, _g5) = planes.3.device_ptr(&self.stream);
        let (op, _g6) = out.0.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 718); bounds checked above - the chunk
        // is the whole recording here (offset 0, start 0)
        check(unsafe {
            f(
                pp as *const _,
                wp as *const _,
                fp as *const _,
                sp as *const _,
                tp as *const _,
                (op + 4 * out.1 as u64) as *mut _,
                0,
                samples as u32,
                0,
                frames as u32,
                frames as u32,
                self.stream_ptr(),
            )
        })
    }

    /// `y += W a + bias` onto an f32 residual (slot 835), a and y at element
    /// offsets; `scratch` is the pack's unfused fallback plane.
    pub fn ca_gemm_bias_res_at(
        &self,
        w: &HalfTensor,
        a: CaIn<'_, f16>,
        y: (&mut CudaSlice<f32>, usize),
        bias: &CudaSlice<f32>,
        scratch: &mut CudaSlice<f32>,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f16_gemm_bias_res
            .ok_or(GpuError::MissingOp("f16_gemm_bias_res"))?;
        let (in_dim, out_dim) = (w.dims[0], w.dims[1]);
        need(
            w.buf.len() >= in_dim * out_dim
                && a.0.len() >= a.1 + batch * in_dim
                && y.0.len() >= y.1 + batch * out_dim
                && scratch.len() >= batch * out_dim
                && bias.len() >= out_dim,
            "bias-residual GEMM buffers under the geometry",
        )?;
        super::basic_ops::gemm_census("B-gemm-f16-bias-res", in_dim, out_dim, batch);
        let (wp, _g1) = w.buf.device_ptr(&self.stream);
        let (ap, _g2) = a.0.device_ptr(&self.stream);
        let (bp, _g3) = bias.device_ptr(&self.stream);
        let (yp, _g4) = y.0.device_ptr_mut(&self.stream);
        let (sp, _g5) = scratch.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 835); bounds checked above
        check(unsafe {
            f(
                wp as *const _,
                (ap + 2 * a.1 as u64) as *const _,
                (yp + 4 * y.1 as u64) as *mut _,
                bp as *const _,
                sp as *mut _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Per-bin normalization of each chunk's log-mel over its valid frames
    /// (slot 1156); `segs` = `[n][3]` (row0, valid, frames).
    pub fn ca_mel_norm(
        &self,
        mel: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        segs: &CudaSlice<u32>,
        n: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_mel_norm
            .ok_or(GpuError::MissingOp("ca_mel_norm"))?;
        need(
            mel.len() >= rows * 128 && out.len() >= rows * 128 && segs.len() >= 3 * n,
            "mel norm buffers under the geometry",
        )?;
        let (mp, _g1) = mel.device_ptr(&self.stream);
        let (op, _g2) = out.device_ptr_mut(&self.stream);
        let (sp, _g3) = segs.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1156); bounds checked above, the
        // segments are the caller's rows within `rows`
        check(unsafe {
            f(
                mp as *const _,
                op as *mut _,
                sp as *const _,
                n as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The subsampler's first conv into f16 `[rows][64][C]` (slot 1157).
    #[allow(clippy::too_many_arguments)]
    pub fn ca_sub_stem(
        &self,
        mel: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out: &mut CudaSlice<f16>,
        segs: &CudaSlice<u32>,
        n: usize,
        rows: usize,
        channels: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_sub_stem
            .ok_or(GpuError::MissingOp("ca_sub_stem"))?;
        need(
            w.len() >= channels * 9
                && b.len() >= channels
                && out.len() >= rows * 64 * channels
                && segs.len() >= 4 * n,
            "sub stem buffers under the geometry",
        )?;
        let (mp, _g1) = mel.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (bp, _g3) = b.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let (sp, _g5) = segs.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1157); bounds checked above
        check(unsafe {
            f(
                mp as *const _,
                wp as *const _,
                bp as *const _,
                op as *mut _,
                sp as *const _,
                n as u32,
                rows as u32,
                channels as u32,
                self.stream_ptr(),
            )
        })
    }

    /// A depthwise 3x3 / stride 2 conv + bias over f16 `[t][fin][C]` into
    /// `[rows][fin / 2][C]` (slot 1158).
    #[allow(clippy::too_many_arguments)]
    pub fn ca_sub_dw(
        &self,
        x: &CudaSlice<f16>,
        w: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out: &mut CudaSlice<f16>,
        segs: &CudaSlice<u32>,
        n: usize,
        rows: usize,
        channels: usize,
        fin: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_sub_dw
            .ok_or(GpuError::MissingOp("ca_sub_dw"))?;
        need(
            w.len() >= channels * 9
                && b.len() >= channels
                && out.len() >= rows * (fin / 2) * channels
                && segs.len() >= 4 * n,
            "sub dw buffers under the geometry",
        )?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (bp, _g3) = b.device_ptr(&self.stream);
        let (op, _g4) = out.device_ptr_mut(&self.stream);
        let (sp, _g5) = segs.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1158); bounds checked above
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                bp as *const _,
                op as *mut _,
                sp as *const _,
                n as u32,
                rows as u32,
                channels as u32,
                fin as u32,
                self.stream_ptr(),
            )
        })
    }

    /// RMSNorm of `rows` f32 rows (from an element offset) into f16 (slot 1159).
    pub fn ca_rms_h(
        &self,
        x: CaIn<'_, f32>,
        w: &CudaSlice<f32>,
        y: &mut CudaSlice<f16>,
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_rms_h
            .ok_or(GpuError::MissingOp("ca_rms_h"))?;
        need(
            x.0.len() >= x.1 + rows * d && w.len() >= d && y.len() >= rows * d,
            "rms buffers under the geometry",
        )?;
        let (xp, _g1) = x.0.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1159); bounds checked above
        check(unsafe {
            f(
                (xp + 4 * x.1 as u64) as *const _,
                wp as *const _,
                yp as *mut _,
                rows as u32,
                d as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Per-head q / k RMSNorm + rope in place on a fused landing (slot 1160);
    /// `cache` = (slot per row, the cache - K `[slots][max_pos][hk][hd]` then
    /// V -, the V plane's element offset, max positions) appends the k / v
    /// heads to the decoder's self-attention cache.
    #[allow(clippy::too_many_arguments)]
    pub fn ca_qk_rope(
        &self,
        qkv: &mut CudaSlice<f16>,
        norms: (&CudaSlice<f32>, &CudaSlice<f32>),
        pos: &CudaSlice<u32>,
        rope: (&CudaSlice<f32>, &CudaSlice<f32>),
        cache: Option<(&CudaSlice<u32>, &mut CudaSlice<f16>, usize, usize)>,
        (rows, hq, hk, hd): (usize, usize, usize, usize),
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_qk_rope
            .ok_or(GpuError::MissingOp("ca_qk_rope"))?;
        need(
            qkv.len() >= rows * (hq + 2 * hk) * hd
                && norms.0.len() >= hd
                && norms.1.len() >= hd
                && pos.len() >= rows
                && cache.as_ref().is_none_or(|(s, c, voff, mp)| {
                    s.len() >= rows && *voff >= *mp * hk * hd && c.len() >= 2 * *voff
                }),
            "qk rope buffers under the geometry",
        )?;
        let (qp, _g1) = qkv.device_ptr_mut(&self.stream);
        let (wq, _g2) = norms.0.device_ptr(&self.stream);
        let (wk, _g3) = norms.1.device_ptr(&self.stream);
        let (pp, _g4) = pos.device_ptr(&self.stream);
        let (cp, _g5) = rope.0.device_ptr(&self.stream);
        let (sp, _g6) = rope.1.device_ptr(&self.stream);
        let (slot, kc, voff, max_pos) = match cache {
            Some((s, c, voff, mp)) => {
                let (s, gs) = s.device_ptr(&self.stream);
                let (k, gk) = c.device_ptr_mut(&self.stream);
                (Some((s, gs)), Some((k, gk)), voff, mp)
            }
            None => (None, None, 0, 0),
        };
        // SAFETY: ABI contract (slot 1160); bounds checked above, the cache
        // trio only together, positions inside the rope table and the cache
        check(unsafe {
            f(
                qp as *mut _,
                wq as *const _,
                wk as *const _,
                pp as *const _,
                slot.as_ref().map_or(0, |(p, _)| *p) as *const _,
                cp as *const _,
                sp as *const _,
                kc.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                kc.as_ref().map_or(0, |(p, _)| *p + 2 * voff as u64) as *mut _,
                max_pos as u32,
                rows as u32,
                hq as u32,
                hk as u32,
                hd as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// The conv module's depthwise conv (BN folded) + SiLU within each chunk
    /// of the pass (slot 1161); `cu` = `[n + 1]` chunk row offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn ca_dwconv(
        &self,
        x: &CudaSlice<f16>,
        w: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        y: &mut CudaSlice<f16>,
        cu: &CudaSlice<u32>,
        n: usize,
        (rows, d, k): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_dwconv
            .ok_or(GpuError::MissingOp("ca_dwconv"))?;
        need(
            x.len() >= rows * d
                && y.len() >= rows * d
                && w.len() >= d * k
                && b.len() >= d
                && cu.len() > n,
            "dwconv buffers under the geometry",
        )?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (bp, _g3) = b.device_ptr(&self.stream);
        let (yp, _g4) = y.device_ptr_mut(&self.stream);
        let (cp, _g5) = cu.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1161); bounds checked above
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                bp as *const _,
                yp as *mut _,
                cp as *const _,
                n as u32,
                rows as u32,
                d as u32,
                k as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The f16 ring with a gated landing (slot 1162): `glu` false SwiGLU with
    /// both biases, true GLU; `w` `[in, 2F]` re-laid in 16-row blocks, `y`
    /// `[batch, F]`.
    pub fn ca_gemm_glu(
        &self,
        w: &HalfTensor,
        x: &CudaSlice<f16>,
        y: &mut CudaSlice<f16>,
        bias: &CudaSlice<f32>,
        batch: usize,
        glu: bool,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_gemm_glu
            .ok_or(GpuError::MissingOp("ca_gemm_glu"))?;
        let (in_dim, out_dim) = (w.dims[0], w.dims[1]);
        need(
            in_dim.is_multiple_of(8)
                && out_dim.is_multiple_of(16)
                && w.buf.len() >= in_dim * out_dim
                && x.len() >= batch * in_dim
                && y.len() >= batch * out_dim / 2
                && bias.len() >= out_dim,
            "gated GEMM buffers under the geometry",
        )?;
        super::basic_ops::gemm_census("B-gemm-ca-glu", in_dim, out_dim, batch);
        let (wp, _g1) = w.buf.device_ptr(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        let (bp, _g4) = bias.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1162); bounds checked above
        check(unsafe {
            f(
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                bp as *const _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                u32::from(glu),
                self.stream_ptr(),
            )
        })
    }

    /// `y16 = W x` (slot 618) with x and y at element offsets.
    pub fn ca_gemm_h_at(
        &self,
        w: &HalfTensor,
        x: CaIn<'_, f16>,
        y: (&mut CudaSlice<f16>, usize),
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .f16_gemm_h
            .ok_or(GpuError::MissingOp("f16_gemm_h"))?;
        let (in_dim, out_dim) = (w.dims[0], w.dims[1]);
        need(
            in_dim.is_multiple_of(8)
                && w.buf.len() >= in_dim * out_dim
                && x.0.len() >= x.1 + batch * in_dim
                && y.0.len() >= y.1 + batch * out_dim,
            "f16 GEMM buffers under the geometry",
        )?;
        super::basic_ops::gemm_census("B-gemm-f16-h", in_dim, out_dim, batch);
        let (wp, _g1) = w.buf.device_ptr(&self.stream);
        let (xp, _g2) = x.0.device_ptr(&self.stream);
        let (yp, _g3) = y.0.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 618); bounds checked above
        check(unsafe {
            f(
                wp as *const _,
                (xp + 2 * x.1 as u64) as *const _,
                (yp + 2 * y.1 as u64) as *mut _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                self.stream_ptr(),
            )
        })
    }

    /// RMSNorm of the K heads in `rows` cross K/V rows `[t][L][2][heads * hd]`
    /// from an element offset (slot 1163); `wn` `[L][hd]`.
    #[allow(clippy::too_many_arguments)]
    pub fn ca_kv_norm(
        &self,
        kv: (&mut CudaSlice<f16>, usize),
        wn: &CudaSlice<f32>,
        rows: usize,
        layers: usize,
        heads: usize,
        hd: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_kv_norm
            .ok_or(GpuError::MissingOp("ca_kv_norm"))?;
        need(
            kv.0.len() >= kv.1 + rows * layers * 2 * heads * hd && wn.len() >= layers * hd,
            "kv norm buffers under the geometry",
        )?;
        let (kp, _g1) = kv.0.device_ptr_mut(&self.stream);
        let (wp, _g2) = wn.device_ptr(&self.stream);
        // SAFETY: ABI contract (slot 1163); bounds checked above
        check(unsafe {
            f(
                (kp + 2 * kv.1 as u64) as *mut _,
                wp as *const _,
                rows as u32,
                layers as u32,
                heads as u32,
                hd as u32,
                eps,
                self.stream_ptr(),
            )
        })
    }

    /// Token rows of the f16 table into f32 (slot 1164).
    pub fn ca_embed(
        &self,
        ids: &CudaSlice<u32>,
        table: &HalfTensor,
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_embed
            .ok_or(GpuError::MissingOp("ca_embed"))?;
        // the tied plane is [d, vocab]: dims[0] the width
        let d = table.dims[0];
        need(
            ids.len() >= rows && out.len() >= rows * d,
            "embed buffers under the geometry",
        )?;
        let (ip, _g1) = ids.device_ptr(&self.stream);
        let (tp, _g2) = table.buf.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1164); ids are the caller's in-vocab tokens
        check(unsafe {
            f(
                ip as *const _,
                tp as *const _,
                op as *mut _,
                rows as u32,
                d as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Decode attention (slot 1165). `q` = (rows, halves between rows); self:
    /// `kv` = (the cache - K `[slots][max_pos][hk][hd]` then V, the V plane's
    /// element offset) and `len` each row's position; cross: `kv` = (the
    /// arena, layer l's K plane offset in slot 0's first row - V sits `hq *
    /// hd` halves after each K), `len` each row's key count and `qn` the
    /// layer's q norm.
    #[allow(clippy::too_many_arguments)]
    pub fn ca_dec_attn(
        &self,
        q: (&CudaSlice<f16>, usize),
        kv: (&CudaSlice<f16>, usize),
        slot: &CudaSlice<u32>,
        len: &CudaSlice<u32>,
        qn: Option<&CudaSlice<f32>>,
        out: &mut CudaSlice<f16>,
        g: CaAttn,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_dec_attn
            .ok_or(GpuError::MissingOp("ca_dec_attn"))?;
        let cross = g.kv_stride != 0;
        need(
            q.0.len() >= (g.rows.max(1) - 1) * q.1 + g.hq * g.hd
                && slot.len() >= g.rows
                && len.len() >= g.rows
                && out.len() >= g.rows * g.hq * g.hd
                && qn.is_some() == cross
                && qn.is_none_or(|w| w.len() >= g.hd),
            "decode attention buffers under the geometry",
        )?;
        let (qp, _g1) = q.0.device_ptr(&self.stream);
        let (kp, _g2) = kv.0.device_ptr(&self.stream);
        let (sp, _g3) = slot.device_ptr(&self.stream);
        let (lp, _g4) = len.device_ptr(&self.stream);
        let np = qn.map(|w| w.device_ptr(&self.stream));
        let (op, _g5) = out.device_ptr_mut(&self.stream);
        // self: k and v caches are two planes laid back to back by the caller
        // (kv.1 = the v cache's element offset); cross: V rides each K row
        let (kc, vc) = if cross {
            (kp + 2 * kv.1 as u64, kp + 2 * kv.1 as u64)
        } else {
            (kp, kp + 2 * kv.1 as u64)
        };
        // SAFETY: ABI contract (slot 1165); the caller keeps every slot,
        // position and key count inside its planes
        check(unsafe {
            f(
                qp as *const _,
                q.1 as u32,
                kc as *const _,
                vc as *const _,
                sp as *const _,
                lp as *const _,
                np.as_ref().map_or(0, |(p, _)| *p) as *const _,
                op as *mut _,
                g.rows as u32,
                g.hq as u32,
                g.hk as u32,
                g.hd as u32,
                g.max_pos as u32,
                g.kv_stride as u64,
                g.slot_stride as u64,
                g.eps,
                self.stream_ptr(),
            )
        })
    }

    /// Greedy pick + log-probability per row (slot 1166).
    pub fn ca_pick(
        &self,
        logits: &CudaSlice<f32>,
        ids: &mut CudaSlice<u32>,
        lp: &mut CudaSlice<f32>,
        rows: usize,
        v: usize,
    ) -> Result<(), GpuError> {
        let f = self.kernels.ca_pick.ok_or(GpuError::MissingOp("ca_pick"))?;
        need(
            logits.len() >= rows * v && ids.len() >= rows && lp.len() >= rows,
            "pick buffers under the geometry",
        )?;
        let (xp, _g1) = logits.device_ptr(&self.stream);
        let (ip, _g2) = ids.device_ptr_mut(&self.stream);
        let (pp, _g3) = lp.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1166); bounds checked above
        check(unsafe {
            f(
                xp as *const _,
                ip as *mut _,
                pp as *mut _,
                rows as u32,
                v as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The CTC head's log-softmax at `cls` (slot 1167).
    #[allow(clippy::too_many_arguments)]
    pub fn ca_ctc_lp(
        &self,
        logits: &CudaSlice<f32>,
        stride: usize,
        v: usize,
        cls: &CudaSlice<u32>,
        n_cls: usize,
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_ctc_lp
            .ok_or(GpuError::MissingOp("ca_ctc_lp"))?;
        need(
            v <= stride
                && logits.len() >= rows * stride
                && cls.len() >= n_cls
                && out.len() >= rows * n_cls,
            "ctc buffers under the geometry",
        )?;
        let (xp, _g1) = logits.device_ptr(&self.stream);
        let (cp, _g2) = cls.device_ptr(&self.stream);
        let (op, _g3) = out.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1167); class ids are below v (caller)
        check(unsafe {
            f(
                xp as *const _,
                stride as u32,
                v as u32,
                cp as *const _,
                n_cls as u32,
                op as *mut _,
                rows as u32,
                self.stream_ptr(),
            )
        })
    }

    /// The word boundary head's glue over one chunk (slot 1168), by mode:
    /// 0 projector (`enc` rows, `sub`, `mel`, `w`/`b` the mel conv), 1
    /// GroupNorm + im2col (`x`, `w`/`b` the affine, `stats` room for two f64),
    /// 2 the exact
    /// GELU of `out` in place, 3 classifier (`x`, `w`/`b`).
    #[allow(clippy::too_many_arguments)]
    pub fn ca_bnd(
        &self,
        mode: u32,
        x: Option<CaIn<'_, f32>>,
        enc: Option<&CudaSlice<f32>>,
        sub: Option<&CudaSlice<f32>>,
        mel: Option<CaIn<'_, f32>>,
        wb: Option<(&CudaSlice<f32>, &CudaSlice<f32>)>,
        out: &mut CudaSlice<f32>,
        stats: Option<&mut CudaSlice<u64>>,
        (frames, h, k, dil): (usize, usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self.kernels.ca_bnd.ok_or(GpuError::MissingOp("ca_bnd"))?;
        let out_len = match mode {
            1 => frames * k * h,
            3 => frames * 2,
            _ => frames * h,
        };
        need(
            out.len() >= out_len
                && x.is_none_or(|(b, o)| b.len() >= o + frames * h)
                && mel.is_none_or(|(b, o)| b.len() >= o + frames * 128),
            "boundary head buffers under the geometry",
        )?;
        let xp = x.map(|(b, o)| (b.device_ptr(&self.stream), o));
        let ep = enc.map(|b| b.device_ptr(&self.stream));
        let sp = sub.map(|b| b.device_ptr(&self.stream));
        let mp = mel.map(|(b, o)| (b.device_ptr(&self.stream), o));
        let wp = wb.map(|(w, b)| (w.device_ptr(&self.stream), b.device_ptr(&self.stream)));
        let (op, _g1) = out.device_ptr_mut(&self.stream);
        let st = stats.map(|s| s.device_ptr_mut(&self.stream));
        let off =
            |p: &Option<((u64, _), usize)>| p.as_ref().map_or(0, |((a, _), o)| a + 4 * *o as u64);
        // SAFETY: ABI contract (slot 1168); bounds checked above, the mode's
        // own operands are the caller's (the pack refuses a missing one)
        check(unsafe {
            f(
                mode,
                off(&xp) as *const _,
                ep.as_ref().map_or(0, |(p, _)| *p) as *const _,
                sp.as_ref().map_or(0, |(p, _)| *p) as *const _,
                off(&mp) as *const _,
                wp.as_ref().map_or(0, |((p, _), _)| *p) as *const _,
                wp.as_ref().map_or(0, |(_, (p, _))| *p) as *const _,
                op as *mut _,
                st.as_ref().map_or(0, |(p, _)| *p) as *mut _,
                frames as u32,
                h as u32,
                k as u32,
                dil as u32,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries the encoder's FP8 class (slots 1169-1170).
    pub fn has_cohere_fp8(&self) -> bool {
        self.kernels.ca_w8a8_gemm.is_some() && self.kernels.ca_rms_q.is_some()
    }

    /// The FP8 class's GEMM (slot 1169): `w` e4m3 `[out][in]` with per-row
    /// scales `sw`, `x` e4m3 `[batch][in]` at scale `sx`, landing as `y` says.
    #[allow(clippy::too_many_arguments)]
    pub fn ca_w8a8_gemm(
        &self,
        w: &CudaSlice<u8>,
        sw: &CudaSlice<f32>,
        x: &CudaSlice<u8>,
        y: CaW8Out<'_>,
        bias: Option<&CudaSlice<f32>>,
        sx: f32,
        (in_dim, out_dim, batch): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_w8a8_gemm
            .ok_or(GpuError::MissingOp("ca_w8a8_gemm"))?;
        let (epi, ok) = match &y {
            CaW8Out::H16(b) => (0u32, b.len() >= batch * out_dim),
            CaW8Out::Res(b) => (1, b.len() >= batch * out_dim),
            CaW8Out::SwiGluQ(b, _) => (2, b.len() >= batch * out_dim / 2),
            CaW8Out::Glu(b) => (3, b.len() >= batch * out_dim / 2),
        };
        need(
            ok && w.len() >= in_dim * out_dim
                && sw.len() >= out_dim
                && x.len() >= batch * in_dim
                && (epi == 0 || bias.is_some_and(|b| b.len() >= out_dim)),
            "fp8 GEMM buffers under the geometry",
        )?;
        super::basic_ops::gemm_census("B-gemm-ca-w8a8", in_dim, out_dim, batch);
        let s_next = match &y {
            CaW8Out::SwiGluQ(_, s) => *s,
            _ => 1.0,
        };
        let (wp, _g1) = w.device_ptr(&self.stream);
        let (sp, _g2) = sw.device_ptr(&self.stream);
        let (xp, _g3) = x.device_ptr(&self.stream);
        let bp = bias.map(|b| b.device_ptr(&self.stream));
        let (yp, _g4) = match y {
            CaW8Out::H16(b) | CaW8Out::Glu(b) => b.device_ptr_mut(&self.stream),
            CaW8Out::Res(b) => b.device_ptr_mut(&self.stream),
            CaW8Out::SwiGluQ(b, _) => b.device_ptr_mut(&self.stream),
        };
        // SAFETY: ABI contract (slot 1169); bounds checked above
        check(unsafe {
            f(
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                bp.as_ref().map_or(0, |(p, _)| *p) as *const _,
                sp as *const _,
                sx,
                s_next,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                epi,
                self.stream_ptr(),
            )
        })
    }

    /// RMSNorm of `rows` f32 rows into e4m3 at `scale` (slot 1170).
    pub fn ca_rms_q(
        &self,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        y: &mut CudaSlice<u8>,
        (rows, d): (usize, usize),
        eps: f32,
        scale: f32,
    ) -> Result<(), GpuError> {
        let f = self
            .kernels
            .ca_rms_q
            .ok_or(GpuError::MissingOp("ca_rms_q"))?;
        need(
            x.len() >= rows * d && w.len() >= d && y.len() >= rows * d && scale > 0.0,
            "rms-to-e4m3 buffers under the geometry",
        )?;
        let (xp, _g1) = x.device_ptr(&self.stream);
        let (wp, _g2) = w.device_ptr(&self.stream);
        let (yp, _g3) = y.device_ptr_mut(&self.stream);
        // SAFETY: ABI contract (slot 1170); bounds checked above
        check(unsafe {
            f(
                xp as *const _,
                wp as *const _,
                yp as *mut _,
                rows as u32,
                d as u32,
                eps,
                scale,
                self.stream_ptr(),
            )
        })
    }

    /// Whether the pack carries the decoder's linears (slot 1171).
    pub fn has_ca_gemv(&self) -> bool {
        self.kernels.ca_gemv.is_some()
    }

    /// The decoder's linear `w` (`[out][in]` f16) over `batch` rows of `x`,
    /// landing as `y` says (slot 1171): a row's output does not depend on
    /// `batch`.
    pub fn ca_gemv(
        &self,
        w: &HalfTensor,
        x: &CudaSlice<f16>,
        y: CaGvOut<'_>,
        bias: Option<&CudaSlice<f32>>,
        batch: usize,
    ) -> Result<(), GpuError> {
        let f = self.kernels.ca_gemv.ok_or(GpuError::MissingOp("ca_gemv"))?;
        let (in_dim, out_dim) = (w.dims[0], w.dims[1]);
        let (epi, ok) = match &y {
            CaGvOut::H16(b) => (0u32, b.len() >= batch * out_dim),
            CaGvOut::Res(b) => (1, b.len() >= batch * out_dim && bias.is_some()),
            CaGvOut::SwiGlu(b) => (2, b.len() >= batch * out_dim / 2),
            CaGvOut::F32(b) => (3, b.len() >= batch * out_dim),
        };
        need(
            ok && in_dim.is_multiple_of(32)
                && out_dim.is_multiple_of(16)
                && w.buf.len() >= in_dim * out_dim
                && x.len() >= batch * in_dim
                && bias.is_none_or(|b| b.len() >= out_dim),
            "decoder linear buffers under the geometry",
        )?;
        let (wp, _g1) = w.buf.device_ptr(&self.stream);
        let (xp, _g2) = x.device_ptr(&self.stream);
        let bp = bias.map(|b| b.device_ptr(&self.stream));
        let (yp, _g3) = match y {
            CaGvOut::H16(b) | CaGvOut::SwiGlu(b) => b.device_ptr_mut(&self.stream),
            CaGvOut::Res(b) | CaGvOut::F32(b) => b.device_ptr_mut(&self.stream),
        };
        // SAFETY: ABI contract (slot 1171); bounds checked above
        check(unsafe {
            f(
                wp as *const _,
                xp as *const _,
                yp as *mut _,
                bp.as_ref().map_or(0, |(p, _)| *p) as *const _,
                in_dim as u32,
                out_dim as u32,
                batch as u32,
                epi,
                self.stream_ptr(),
            )
        })
    }
}
