//! Reading a Cohere Transcribe 2 checkpoint directory onto the device.
//!
//! The safetensors keep NeMo's tensor names (transformers renames them on
//! load); every plane is checked for its shape before it moves. What is
//! re-laid here, all exact:
//! - the FFNs' gate | up and the conv module's pointwise_conv1 into 16-row
//!   blocks for the gated landings (biases with them);
//! - the Macaron 0.5 into both FFNs' down projections and their biases (a
//!   power of two: exact on every normal f16 / f32);
//! - BatchNorm (eval statistics) into the depthwise conv's weights and bias,
//!   formed in f64;
//! - the subsampler's flatten (`c * 16 + f`) into its linear's columns, so
//!   the pointwise GEMM's `[f][C]` landing is the linear's input as it lies;
//! - q | k | v onto one out axis, every decoder layer's cross K | V onto one;
//! - the alignment heads' convs to tap-major GEMM rows (bf16 bytes kept).

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::f16;
use paddock_models::cohere_asr::CohereAsrConfig;
use paddock_models::safetensors::{ShardedSafetensors, StDtype};

use super::*;
use crate::audio::dsp::mel_filterbank_slaney;
use crate::gpu_model::st_load::{bf16_to_f16_exact, bf16_to_f32};

/// A tensor's raw bf16 bytes, its shape checked.
fn raw<'a>(
    st: &'a ShardedSafetensors,
    name: &str,
    shape: &[usize],
) -> Result<&'a [u8], GpuModelError> {
    let (t, bytes) = st
        .bytes(name)
        .ok_or_else(|| bad(format!("{name}: tensor missing")))?;
    if t.dtype != StDtype::Bf16 {
        return Err(bad(format!("{name}: expected bf16, got {:?}", t.dtype)));
    }
    if t.shape != shape {
        return Err(bad(format!(
            "{name}: shape {:?}, expected {shape:?}",
            t.shape
        )));
    }
    Ok(bytes)
}

struct Ld<'a> {
    st: &'a ShardedSafetensors,
    exec: &'a Arc<GpuExecutor>,
    bytes: u64,
}

impl Ld<'_> {
    fn f32v(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, GpuModelError> {
        Ok(bf16_to_f32(raw(self.st, name, shape)?))
    }

    fn f32d(&mut self, v: &[f32]) -> Result<CudaSlice<f32>, GpuModelError> {
        self.bytes += 4 * v.len() as u64;
        Ok(self.exec.to_device(v)?)
    }

    fn vec(&mut self, name: &str, shape: &[usize]) -> Result<CudaSlice<f32>, GpuModelError> {
        let v = self.f32v(name, shape)?;
        self.f32d(&v)
    }

    /// An f16 GEMM plane `[in, out]` from f16 rows `[out][in]`.
    fn plane(&mut self, rows: &[f16], out: usize, inp: usize) -> Result<HalfTensor, GpuModelError> {
        debug_assert_eq!(rows.len(), out * inp);
        self.bytes += 2 * rows.len() as u64;
        Ok(HalfTensor {
            buf: halves(self.exec, rows)?,
            dims: vec![inp, out],
        })
    }

    fn h16(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f16>, GpuModelError> {
        bf16_to_f16_exact(raw(self.st, name, shape)?, name)
    }

    /// A linear `[out][in]` as an f16 plane, optionally scaled by a power of two.
    fn lin(
        &mut self,
        name: &str,
        out: usize,
        inp: usize,
        scale: f32,
    ) -> Result<HalfTensor, GpuModelError> {
        let mut v = self.h16(name, &[out, inp])?;
        if scale != 1.0 {
            for x in &mut v {
                *x = f16::from_f32(x.to_f32() * scale);
            }
        }
        self.plane(&v, out, inp)
    }

    fn u8d(&mut self, v: &[u8]) -> Result<CudaSlice<u8>, GpuModelError> {
        self.bytes += v.len() as u64;
        Ok(self.exec.to_device_u8(v)?)
    }
}

/// A linear as loaded, before its block knows its class.
enum Lin {
    F16(HalfTensor),
    Fp8(Fp8Lin),
}

impl GpuCohereAsr {
    pub fn load(exec: Arc<GpuExecutor>, dir: &Path) -> Result<Self, GpuModelError> {
        Self::load_class(exec, dir, EncoderClass::F16)
    }

    /// [`Self::load`] with the encoder in `class`.
    pub fn load_class(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        class: EncoderClass,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_cohere_asr() {
            return Err(bad(
                "this kernel pack predates the Cohere Transcribe 2 lane (slots 1156-1168)",
            ));
        }
        if class == EncoderClass::Fp8 && !exec.has_cohere_fp8() {
            return Err(bad(
                "this kernel pack predates the FP8 encoder class (slots 1169-1170)",
            ));
        }
        let cfg = CohereAsrConfig::from_dir(dir).map_err(bad)?;
        let st = ShardedSafetensors::open_dir(dir).map_err(|e| bad(e.to_string()))?;
        let e = cfg.encoder.clone();
        let dg = cfg.decoder.clone();
        let hg = cfg.heads.clone();
        let (d, ff, c) = (e.d, e.ff, e.sub_channels);
        let mut ld = Ld {
            st: &st,
            exec: &exec,
            bytes: 0,
        };

        // ---- frontend planes: the 400-tap symmetric Hann centred in 512, the
        // slaney filterbank (both formed in f64), its band spans, twiddles
        let n_fft = cfg.front.n_fft;
        let win = cfg.front.win;
        let mut window = vec![0f32; n_fft];
        let off = (n_fft - win) / 2;
        for (i, w) in window[off..off + win].iter_mut().enumerate() {
            *w = (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win - 1) as f64).cos())
                as f32;
        }
        let bins = n_fft / 2 + 1;
        let fb: Vec<f32> = mel_filterbank_slaney(
            e.mel,
            n_fft,
            cfg.front.sample_rate as f64,
            0.0,
            cfg.front.sample_rate as f64 / 2.0,
        )
        .into_iter()
        .map(|x| x as f32)
        .collect();
        let spans: Vec<u32> = fb
            .chunks_exact(bins)
            .flat_map(|row| {
                let first = row.iter().position(|&v| v != 0.).unwrap_or(0) as u32;
                let end = row.iter().rposition(|&v| v != 0.).map_or(0, |i| i + 1) as u32;
                [first, end.max(first)]
            })
            .collect();
        let twiddle: Vec<f32> = (0..n_fft / 2)
            .flat_map(|i| {
                let (s, c) = (-2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).sin_cos();
                [c as f32, s as f32]
            })
            .collect();
        let front = Frontend {
            window: exec.to_device(&window)?,
            fb: exec.to_device(&fb)?,
            spans: exec.to_device_u32(&spans)?,
            twiddle: exec.to_device(&twiddle)?,
        };

        // ---- subsampler (conv indices 0, 2 / 3, 5 / 6 of NeMo's Sequential)
        let p = "encoder.pre_encode";
        let stem_w = ld.vec(&format!("{p}.conv.0.weight"), &[c, 1, 3, 3])?;
        let stem_b = ld.vec(&format!("{p}.conv.0.bias"), &[c])?;
        let mut dw = Vec::new();
        let mut pw = Vec::new();
        for (a, b) in [(2, 3), (5, 6)] {
            dw.push((
                ld.vec(&format!("{p}.conv.{a}.weight"), &[c, 1, 3, 3])?,
                ld.vec(&format!("{p}.conv.{a}.bias"), &[c])?,
            ));
            let w = ld.h16(&format!("{p}.conv.{b}.weight"), &[c, c, 1, 1])?;
            pw.push((
                ld.plane(&w, c, c)?,
                ld.vec(&format!("{p}.conv.{b}.bias"), &[c])?,
            ));
        }
        let fq = e.mel / e.sub_factor;
        let lin_in = c * fq;
        let w = ld.h16(&format!("{p}.out.weight"), &[d, lin_in])?;
        // column f * C + c of the re-laid plane = column c * F + f of the file's
        let mut relaid = vec![f16::ZERO; w.len()];
        for o in 0..d {
            for ch in 0..c {
                for f in 0..fq {
                    relaid[o * lin_in + f * c + ch] = w[o * lin_in + ch * fq + f];
                }
            }
        }
        let sub_out = ld.plane(&relaid, d, lin_in)?;
        let sub_out_b = ld.vec(&format!("{p}.out.bias"), &[d])?;
        let [dw0, dw1]: [(CudaSlice<f32>, CudaSlice<f32>); 2] =
            dw.try_into().map_err(|_| bad("subsampler stages"))?;
        let [pw0, pw1]: [(HalfTensor, CudaSlice<f32>); 2] =
            pw.try_into().map_err(|_| bad("subsampler stages"))?;
        let sub = Subsampler {
            stem_w,
            stem_b,
            dw: [dw0, dw1],
            pw: [pw0, pw1],
            out: sub_out,
            out_b: sub_out_b,
        };

        // ---- encoder blocks
        let (hd, k) = (e.head_dim, e.conv_kernel);
        // the FP8 class's input scales: the shipped calibrated amax per linear
        let amax: Option<std::collections::HashMap<String, f32>> = match class {
            EncoderClass::F16 => None,
            EncoderClass::Fp8 => {
                let f = paddock_models::safetensors::SafetensorsFile::open(
                    &dir.join("fp8_scales.safetensors"),
                )
                .map_err(|e| bad(format!("the FP8 class needs fp8_scales.safetensors: {e}")))?;
                let mut m = std::collections::HashMap::new();
                for (name, t) in f.tensors() {
                    let (_, b) = f.bytes(name).ok_or_else(|| bad("fp8 scale unreadable"))?;
                    if t.dtype != StDtype::F32 || b.len() != 4 {
                        return Err(bad(format!("fp8 scale {name}: not one f32")));
                    }
                    m.insert(name.clone(), f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
                Some(m)
            }
        };
        let sx = |name: &str| -> Result<f32, GpuModelError> {
            let a = amax
                .as_ref()
                .and_then(|m| m.get(name))
                .ok_or_else(|| bad(format!("fp8_scales.safetensors has no `{name}`")))?;
            Ok(paddock_models::cohere_asr::fp8::input_scale(*a))
        };
        let mut layers = Vec::with_capacity(e.layers);
        for i in 0..e.layers {
            let l = format!("encoder.layers.{i}");
            // f32 rows of a linear (bf16 widened exactly), for either class
            let rows = |ld: &mut Ld<'_>, name: &str, shape: &[usize]| ld.f32v(name, shape);
            let lin = |ld: &mut Ld<'_>,
                       w: Vec<f32>,
                       out: usize,
                       inp: usize,
                       gated: bool,
                       scale: f32,
                       key: Option<&str>|
             -> Result<Lin, GpuModelError> {
                match key {
                    None => {
                        let mut h: Vec<f16> = w.iter().map(|&x| f16::from_f32(x * scale)).collect();
                        if gated {
                            h = relay16(&h, out, inp);
                        }
                        Ok(Lin::F16(ld.plane(&h, out, inp)?))
                    }
                    Some(key) => {
                        let (mut q, mut sw) =
                            paddock_models::cohere_asr::fp8::quantize_rows(&w, out, inp);
                        for s in &mut sw {
                            *s *= scale;
                        }
                        if gated {
                            q = relay16(&q, out, inp);
                            sw = relay16(&sw, out, 1);
                        }
                        Ok(Lin::Fp8(Fp8Lin {
                            w: ld.u8d(&q)?,
                            sw: ld.f32d(&sw)?,
                            sx: sx(key)?,
                            inp,
                            out,
                        }))
                    }
                }
            };
            let fp8 = class == EncoderClass::Fp8;
            let key = |n: &str| fp8.then(|| format!("{i}.{n}"));
            let ffn = |ld: &mut Ld<'_>, n: &str| -> Result<_, GpuModelError> {
                let g = rows(ld, &format!("{l}.{n}.gate_proj.weight"), &[ff, d])?;
                let u = rows(ld, &format!("{l}.{n}.up_proj.weight"), &[ff, d])?;
                let gb = ld.f32v(&format!("{l}.{n}.gate_proj.bias"), &[ff])?;
                let ub = ld.f32v(&format!("{l}.{n}.up_proj.bias"), &[ff])?;
                let gu = lin(
                    ld,
                    [g, u].concat(),
                    2 * ff,
                    d,
                    true,
                    1.0,
                    key(&format!("{n}.gate_proj")).as_deref(),
                )?;
                let gub = ld.f32d(&relay16(&[gb, ub].concat(), 2 * ff, 1))?;
                // the Macaron 0.5: a power of two, exact on the f16 rows and
                // on the e4m3 rows' scales alike
                let dw = rows(ld, &format!("{l}.{n}.down_proj.weight"), &[d, ff])?;
                let dn = lin(
                    ld,
                    dw,
                    d,
                    ff,
                    false,
                    0.5,
                    key(&format!("{n}.down_proj")).as_deref(),
                )?;
                let dnb: Vec<f32> = ld
                    .f32v(&format!("{l}.{n}.down_proj.bias"), &[d])?
                    .into_iter()
                    .map(|x| 0.5 * x)
                    .collect();
                let dnb = ld.f32d(&dnb)?;
                Ok((gu, gub, dn, dnb))
            };
            let (ff1_gu, ff1_gu_b, ff1_dn, ff1_dn_b) = ffn(&mut ld, "feed_forward1")?;
            let (ff2_gu, ff2_gu_b, ff2_dn, ff2_dn_b) = ffn(&mut ld, "feed_forward2")?;
            let q = rows(&mut ld, &format!("{l}.self_attn.linear_q.weight"), &[d, d])?;
            let kk = rows(&mut ld, &format!("{l}.self_attn.linear_k.weight"), &[d, d])?;
            let v = rows(&mut ld, &format!("{l}.self_attn.linear_v.weight"), &[d, d])?;
            let qkv = lin(
                &mut ld,
                [q, kk, v].concat(),
                3 * d,
                d,
                false,
                1.0,
                key("self_attn.qkv_proj").as_deref(),
            )?;
            let ow = rows(
                &mut ld,
                &format!("{l}.self_attn.linear_out.weight"),
                &[d, d],
            )?;
            let o = lin(
                &mut ld,
                ow,
                d,
                d,
                false,
                1.0,
                key("self_attn.o_proj").as_deref(),
            )?;
            let pw1w = rows(
                &mut ld,
                &format!("{l}.conv.pointwise_conv1.weight"),
                &[2 * d, d, 1],
            )?;
            let pw1 = lin(
                &mut ld,
                pw1w,
                2 * d,
                d,
                true,
                1.0,
                key("conv.pointwise_conv1").as_deref(),
            )?;
            let pw1b = ld.f32v(&format!("{l}.conv.pointwise_conv1.bias"), &[2 * d])?;
            let pw1_b = ld.f32d(&relay16(&pw1b, 2 * d, 1))?;
            // BatchNorm1d(eval, eps 1e-5) folded into the depthwise conv
            let dww = ld.f32v(&format!("{l}.conv.depthwise_conv.weight"), &[d, 1, k])?;
            let dwb = ld.f32v(&format!("{l}.conv.depthwise_conv.bias"), &[d])?;
            let g = ld.f32v(&format!("{l}.conv.batch_norm.weight"), &[d])?;
            let bb = ld.f32v(&format!("{l}.conv.batch_norm.bias"), &[d])?;
            let rm = ld.f32v(&format!("{l}.conv.batch_norm.running_mean"), &[d])?;
            let rv = ld.f32v(&format!("{l}.conv.batch_norm.running_var"), &[d])?;
            let mut fw = vec![0f32; d * k];
            let mut fbias = vec![0f32; d];
            for ch in 0..d {
                let s = f64::from(g[ch]) / (f64::from(rv[ch]) + 1e-5).sqrt();
                for j in 0..k {
                    fw[ch * k + j] = (f64::from(dww[ch * k + j]) * s) as f32;
                }
                fbias[ch] =
                    ((f64::from(dwb[ch]) - f64::from(rm[ch])) * s + f64::from(bb[ch])) as f32;
            }
            let lins = match (ff1_gu, ff1_dn, qkv, o, pw1, ff2_gu, ff2_dn) {
                (
                    Lin::F16(a),
                    Lin::F16(b),
                    Lin::F16(c),
                    Lin::F16(dd),
                    Lin::F16(ee),
                    Lin::F16(f),
                    Lin::F16(gg),
                ) => EncLins::F16 {
                    ff1_gu: a,
                    ff1_dn: b,
                    qkv: c,
                    o: dd,
                    pw1: ee,
                    ff2_gu: f,
                    ff2_dn: gg,
                },
                (
                    Lin::Fp8(a),
                    Lin::Fp8(b),
                    Lin::Fp8(c),
                    Lin::Fp8(dd),
                    Lin::Fp8(ee),
                    Lin::Fp8(f),
                    Lin::Fp8(gg),
                ) => EncLins::Fp8 {
                    ff1_gu: a,
                    ff1_dn: b,
                    qkv: c,
                    o: dd,
                    pw1: ee,
                    ff2_gu: f,
                    ff2_dn: gg,
                },
                _ => return Err(bad("mixed encoder classes")),
            };
            layers.push(EncLayer {
                n_ff1: ld.vec(&format!("{l}.norm_feed_forward1.weight"), &[d])?,
                n_att: ld.vec(&format!("{l}.norm_self_att.weight"), &[d])?,
                n_conv: ld.vec(&format!("{l}.norm_conv.weight"), &[d])?,
                n_ff2: ld.vec(&format!("{l}.norm_feed_forward2.weight"), &[d])?,
                ff1_gu_b,
                ff1_dn_b,
                qn: ld.vec(&format!("{l}.self_attn.q_norm.weight"), &[hd])?,
                kn: ld.vec(&format!("{l}.self_attn.k_norm.weight"), &[hd])?,
                o_b: ld.vec(&format!("{l}.self_attn.linear_out.bias"), &[d])?,
                pw1_b,
                dw_w: ld.f32d(&fw)?,
                dw_b: ld.f32d(&fbias)?,
                pw2: {
                    let w = ld.h16(&format!("{l}.conv.pointwise_conv2.weight"), &[d, d, 1])?;
                    ld.plane(&w, d, d)?
                },
                pw2_b: ld.vec(&format!("{l}.conv.pointwise_conv2.bias"), &[d])?,
                ff2_gu_b,
                ff2_dn_b,
                lin: lins,
            });
        }
        let final_norm = ld.vec("encoder.final_norm.weight", &[d])?;

        // ---- decoder
        let dd = dg.d;
        let td = "transf_decoder._decoder";
        let proj = ld.lin(&format!("{td}.encoder_bridge.weight"), dd, d, 1.0)?;
        let emb = ld.h16(
            &format!("{td}.embedding.token_embedding.weight"),
            &[dg.vocab, dd],
        )?;
        let embed = ld.plane(&emb, dg.vocab, dd)?;
        let (qd, kvd) = (dg.heads * dg.head_dim, dg.kv_heads * dg.head_dim);
        let mut dec = Vec::with_capacity(dg.layers);
        let mut cross = Vec::with_capacity(dg.layers * 2 * dd * dd);
        let mut cross_kn = Vec::with_capacity(dg.layers * dg.head_dim);
        for i in 0..dg.layers {
            let l = format!("{td}.layers.{i}");
            let q = ld.h16(&format!("{l}.self_attention.q_proj.weight"), &[qd, dd])?;
            let kk = ld.h16(&format!("{l}.self_attention.k_proj.weight"), &[kvd, dd])?;
            let v = ld.h16(&format!("{l}.self_attention.v_proj.weight"), &[kvd, dd])?;
            let qkv = ld.plane(&[q, kk, v].concat(), qd + 2 * kvd, dd)?;
            cross.extend(ld.h16(&format!("{l}.cross_attention.k_proj.weight"), &[dd, dd])?);
            cross.extend(ld.h16(&format!("{l}.cross_attention.v_proj.weight"), &[dd, dd])?);
            cross_kn.extend(ld.f32v(
                &format!("{l}.cross_attention.k_norm.weight"),
                &[dg.head_dim],
            )?);
            let g = ld.h16(&format!("{l}.ffn.gate_proj.weight"), &[dg.ff, dd])?;
            let u = ld.h16(&format!("{l}.ffn.up_proj.weight"), &[dg.ff, dd])?;
            let gu = ld.plane(&relay16(&[g, u].concat(), 2 * dg.ff, dd), 2 * dg.ff, dd)?;
            dec.push(DecLayer {
                n_self: ld.vec(&format!("{l}.self_norm.weight"), &[dd])?,
                n_cross: ld.vec(&format!("{l}.cross_norm.weight"), &[dd])?,
                n_ffn: ld.vec(&format!("{l}.ffn_norm.weight"), &[dd])?,
                qkv,
                qn: ld.vec(&format!("{l}.self_attention.q_norm.weight"), &[dg.head_dim])?,
                kn: ld.vec(&format!("{l}.self_attention.k_norm.weight"), &[dg.head_dim])?,
                o: ld.lin(&format!("{l}.self_attention.o_proj.weight"), dd, qd, 1.0)?,
                cq: ld.lin(&format!("{l}.cross_attention.q_proj.weight"), dd, dd, 1.0)?,
                cqn: ld.vec(
                    &format!("{l}.cross_attention.q_norm.weight"),
                    &[dg.head_dim],
                )?,
                co: ld.lin(&format!("{l}.cross_attention.o_proj.weight"), dd, dd, 1.0)?,
                gu,
                dn: ld.lin(&format!("{l}.ffn.down_proj.weight"), dd, dg.ff, 1.0)?,
            });
        }
        let cross_kv = ld.plane(&cross, dg.layers * 2 * dd, dd)?;
        let cross_kn = ld.f32d(&cross_kn)?;
        let dec_norm = ld.vec(&format!("{td}.final_norm.weight"), &[dd])?;
        let zero_bias = ld.f32d(&vec![0f32; (2 * dg.ff).max(qd).max(dd)])?;

        // ---- alignment heads (bf16 bytes for the F32-class GEMM)
        let ts = hg.timestamp_layer;
        let ctc_raw = raw(
            &st,
            &format!("aux_ctc.heads.{ts}.net.1.weight"),
            &[hg.ctc_vocab, d, 1],
        )?;
        let ctc_rows = hg.ctc_vocab.div_ceil(4) * 4;
        let mut ctc = ctc_raw.to_vec();
        ctc.resize(ctc_rows * d * 2, 0);
        let mut ctc_b = ld.f32v(&format!("aux_ctc.heads.{ts}.net.1.bias"), &[hg.ctc_vocab])?;
        ctc_b.resize(ctc_rows, 0.0);
        let bh = "aux_ctc.boundary_head";
        let hh = hg.hidden;
        let mut blocks = Vec::with_capacity(hg.dilations.len());
        for (b, &dil) in hg.dilations.iter().enumerate() {
            let cw = raw(
                &st,
                &format!("{bh}.blocks.{b}.conv.weight"),
                &[hh, hh, hg.kernel],
            )?;
            // [o][c][j] -> [o][j * H + c]
            let mut conv = vec![0u8; cw.len()];
            for o in 0..hh {
                for ch in 0..hh {
                    for j in 0..hg.kernel {
                        let src = ((o * hh + ch) * hg.kernel + j) * 2;
                        let dst = (o * hg.kernel * hh + j * hh + ch) * 2;
                        conv[dst..dst + 2].copy_from_slice(&cw[src..src + 2]);
                    }
                }
            }
            let pwr = raw(&st, &format!("{bh}.blocks.{b}.pw.weight"), &[hh, hh, 1])?;
            blocks.push(BndBlock {
                gn_w: ld.vec(&format!("{bh}.blocks.{b}.norm.weight"), &[hh])?,
                gn_b: ld.vec(&format!("{bh}.blocks.{b}.norm.bias"), &[hh])?,
                conv: ld.u8d(&conv)?,
                conv_b: ld.vec(&format!("{bh}.blocks.{b}.conv.bias"), &[hh])?,
                pw: ld.u8d(pwr)?,
                pw_b: ld.vec(&format!("{bh}.blocks.{b}.pw.bias"), &[hh])?,
                dil,
            });
        }
        let heads = Heads {
            ctc: ld.u8d(&ctc)?,
            ctc_b: ld.f32d(&ctc_b)?,
            ctc_rows,
            enc_proj: {
                let r = raw(&st, &format!("{bh}.enc_proj.weight"), &[hh, d])?;
                ld.u8d(r)?
            },
            enc_proj_b: ld.vec(&format!("{bh}.enc_proj.bias"), &[hh])?,
            sub: ld.vec(&format!("{bh}.sub"), &[e.sub_factor, hh])?,
            mel_w: ld.vec(&format!("{bh}.mel_proj.weight"), &[hh, e.mel, 5])?,
            mel_b: ld.vec(&format!("{bh}.mel_proj.bias"), &[hh])?,
            blocks,
            cls_w: ld.vec(&format!("{bh}.out.weight"), &[2, hh, 1])?,
            cls_b: ld.vec(&format!("{bh}.out.bias"), &[2])?,
        };

        // ---- rope tables
        let (ec, es) = rope_table(e.rope_theta, hd, MAX_CHUNK_ROWS);
        let (dc, ds) = rope_table(dg.rope_theta, dg.head_dim, MAX_DEC_POS);
        let enc_rope = Rope {
            cos: ld.f32d(&ec)?,
            sin: ld.f32d(&es)?,
        };
        let dec_rope = Rope {
            cos: ld.f32d(&dc)?,
            sin: ld.f32d(&ds)?,
        };
        let weight_bytes = ld.bytes;
        exec.synchronize()?;
        Ok(Self {
            exec,
            cfg,
            front,
            sub,
            layers,
            class,
            final_norm,
            proj,
            enc_rope,
            embed,
            dec,
            dec_norm,
            cross_kv,
            cross_kn,
            dec_rope,
            zero_bias,
            heads,
            weight_bytes,
            ws: None,
            dws: None,
            hws: None,
            kept: None,
            trace_after: Vec::new(),
            traced: Vec::new(),
        })
    }
}
