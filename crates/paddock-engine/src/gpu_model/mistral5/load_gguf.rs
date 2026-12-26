//! Loading a GGUF export of Mistral 5 Nano (llama.cpp's `nemochonk` graph;
//! unsloth's UD-Q4_K_XL: the release's MXFP4 experts unchanged, the dense
//! planes Q8_0) into the lane's planes.
//!
//! What the export changes, and how each part comes back:
//! - the routed experts are the release's codes and E8M0 scales in ggml's
//!   17-byte MXFP4 blocks, whose nibble order (byte j = values j, j + 16) IS
//!   the split order the expert kernels read: the blocks split into a code
//!   plane and a scale plane, byte for byte the release lane's after slot
//!   1146;
//! - the dense planes are Q8_0 (the converter quantized the release's bf16
//!   and MXFP8-in-bf16 planes alike): they ride the qwen4exp dense class
//!   (`DensePlane::Kq`), fused the way the release lane fuses them;
//! - the GDP's k / v / beta rows and k / v conv channels come householder-
//!   major (llama.cpp's delta-net runs one update of every head at a time):
//!   put back head-major;
//! - the planes the converter widened to F32 from the release's bf16 (norms,
//!   router, indexer weights, conv taps) narrow back to bf16 exactly -
//!   checked, a value with low bits set refuses the file;
//! - the wide residual's gates arrive applied (sigmoid read, 2 sigmoid write,
//!   the retention as a diagonal 3 x 3 mix) and A as -exp(A_log): the kernels
//!   take them as values (`M5Gates::Values`, `Gdp::a_direct`);
//! - the token table is Q8_0, dequantized once into the bf16 table the
//!   embedding reads. The streams are bf16, so a trunk row lands the same
//!   bits as gathering Q8_0 straight into them; the MTP head's rmsnorm(embed)
//!   reads the bf16 row where llama.cpp reads f32.
//!
//! The MTP head is the export's own file (`mtp-*.gguf`: one block past the
//! trunk + the nextn planes), the picture tower its mmproj
//! (`Tower::load_mmproj`).

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::ggml_type::GgmlType;
use paddock_models::mapped::MappedGguf;
use paddock_models::mistral5::{self as m5, Ffn as FfnClass, Mixer as MixerClass};

use super::load::Planes;
use super::{Block, Experts, Ffn, FfnKind, Gdp, GpuMistral5, Mixer, Moe, Mqa, Mtp, Read, Write};
use crate::gpu::{GpuExecutor, M5Gates, QuantTensor, QuantW};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::DensePlane;

fn unsupported(e: impl std::fmt::Display) -> GpuModelError {
    GpuModelError::Unsupported(format!("mistral5 GGUF: {e}"))
}

/// A tensor's bytes after checking its type and GGUF dims (`[ne0, ..]`).
fn raw<'a>(
    map: &'a MappedGguf,
    name: &str,
    ty: GgmlType,
    dims: &[usize],
) -> Result<&'a [u8], GpuModelError> {
    let (info, bytes) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    // ggml pads dims to four with ones
    let mut d: Vec<usize> = info.dims.iter().map(|&x| x as usize).collect();
    while d.len() > dims.len() && d.last() == Some(&1) {
        d.pop();
    }
    if info.ggml_type != ty || d != dims {
        return Err(unsupported(format!(
            "{name}: {:?} {d:?}, expected {ty:?} {dims:?}",
            info.ggml_type
        )));
    }
    Ok(bytes)
}

fn f32s(map: &MappedGguf, name: &str, dims: &[usize]) -> Result<Vec<f32>, GpuModelError> {
    Ok(raw(map, name, GgmlType::F32, dims)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// F32 values that are the exact widening of the release's bf16, narrowed
/// back.
fn bf16_exact(name: &str, v: &[f32]) -> Result<Vec<half::bf16>, GpuModelError> {
    v.iter()
        .map(|x| {
            let bits = x.to_bits();
            if bits & 0xffff != 0 {
                return Err(unsupported(format!(
                    "{name}: {x} is not a bf16 value - the export re-quantized a plane \
                     the release ships in bf16"
                )));
            }
            Ok(half::bf16::from_bits((bits >> 16) as u16))
        })
        .collect()
}

/// An F32 vector the release ships in bf16, on the device as bf16.
fn bf16_dev(
    e: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    n: usize,
) -> Result<CudaSlice<half::bf16>, GpuModelError> {
    Ok(e.to_device_bf16(&bf16_exact(name, &f32s(map, name, &[n])?)?)?)
}

/// A gate triple as the converter left it (F32 [3]).
fn gates(e: &GpuExecutor, map: &MappedGguf, name: &str) -> Result<M5Gates, GpuModelError> {
    Ok(M5Gates::Values(e.to_device(&f32s(map, name, &[3])?)?))
}

/// The retention: the converter's diagonal 3 x 3 mix, its diagonal.
fn retention(e: &GpuExecutor, map: &MappedGguf, name: &str) -> Result<M5Gates, GpuModelError> {
    let m = f32s(map, name, &[3, 3])?;
    for (i, v) in m.iter().enumerate() {
        if i % 4 != 0 && *v != 0.0 {
            return Err(unsupported(format!(
                "{name}: the mix is not diagonal - each stream keeps only its own residual"
            )));
        }
    }
    Ok(M5Gates::Values(e.to_device(&[m[0], m[4], m[8]])?))
}

fn read(e: &GpuExecutor, map: &MappedGguf, gate: &str, norm: &str) -> Result<Read, GpuModelError> {
    Ok(Read {
        logit: gates(e, map, gate)?,
        norm: bf16_dev(e, map, norm, m5::WIDTH)?,
    })
}

fn write(e: &GpuExecutor, map: &MappedGguf, w: &str, mix: &str) -> Result<Write, GpuModelError> {
    Ok(Write {
        write: gates(e, map, w)?,
        retention: retention(e, map, mix)?,
    })
}

/// A Q8_0 tensor's rows (`[in_dim]` each) as raw 34-byte blocks.
fn q8_rows<'a>(
    map: &'a MappedGguf,
    name: &str,
    in_dim: usize,
    rows: usize,
) -> Result<&'a [u8], GpuModelError> {
    raw(map, name, GgmlType::Q8_0, &[in_dim, rows])
}

/// Bytes of one Q8_0 row over `in_dim`.
fn q8_row_bytes(in_dim: usize) -> usize {
    in_dim / 32 * 34
}

/// One Q8_0 plane of `parts` stacked by rows over `in_dim`.
fn q8_plane(e: &GpuExecutor, parts: &[&[u8]], in_dim: usize) -> Result<DensePlane, GpuModelError> {
    let rows = parts.iter().map(|p| p.len()).sum::<usize>() / q8_row_bytes(in_dim);
    let w = if let [one] = parts {
        e.repack_q8_blocks(one, vec![in_dim, rows])?
    } else {
        e.repack_q8_blocks(&parts.concat(), vec![in_dim, rows])?
    };
    Ok(DensePlane::Kq {
        w: QuantW::Q8(w),
        in_dim,
        out_dim: rows,
    })
}

/// One Q8_0 tensor as a plane.
fn kq(
    e: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    in_dim: usize,
    out: usize,
) -> Result<DensePlane, GpuModelError> {
    q8_plane(e, &[q8_rows(map, name, in_dim, out)?], in_dim)
}

/// A bf16 plane `[out][in]` from an F32 tensor the release ships in bf16.
fn bf16_plane(
    e: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    in_dim: usize,
    out: usize,
) -> Result<DensePlane, GpuModelError> {
    let v = bf16_exact(name, &f32s(map, name, &[in_dim, out])?)?;
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    Ok(DensePlane::Bf16(QuantTensor {
        bytes: e.to_device_u8(&bytes)?,
        ty: GgmlType::Bf16,
        dims: vec![in_dim, out],
    }))
}

/// Householder-major units back to head-major: the export's unit `(r, h)`
/// (`[3][24]` of `unit` bytes each) goes to the release's `(h, r)`.
fn head_major(src: &[u8], unit: usize) -> Vec<u8> {
    let (hs, rs) = (m5::GDP_HEADS, m5::GDP_UPDATES);
    debug_assert_eq!(src.len(), hs * rs * unit);
    let mut out = Vec::with_capacity(src.len());
    for h in 0..hs {
        for r in 0..rs {
            let at = (r * hs + h) * unit;
            out.extend_from_slice(&src[at..at + unit]);
        }
    }
    out
}

/// ggml MXFP4 blocks (`[e8m0][16 code bytes]`, 17 a block) split into the
/// code plane and the scale plane, uploaded in chunks.
fn split_mxfp4(
    e: &GpuExecutor,
    blocks: &[u8],
) -> Result<(CudaSlice<u8>, CudaSlice<u8>), GpuModelError> {
    let n = blocks.len() / 17;
    let mut codes = e.alloc_u8(n * 16)?;
    let mut scales = e.alloc_u8(n)?;
    const CHUNK: usize = 1 << 22;
    let mut c = Vec::with_capacity(CHUNK.min(n) * 16);
    let mut s = Vec::with_capacity(CHUNK.min(n));
    let mut b0 = 0;
    while b0 < n {
        let k = (n - b0).min(CHUNK);
        c.clear();
        s.clear();
        for b in blocks[b0 * 17..(b0 + k) * 17].as_chunks::<17>().0 {
            s.push(b[0]);
            c.extend_from_slice(&b[1..]);
        }
        e.upload_u8_at(&c, &mut codes, b0 * 16)?;
        e.upload_u8_at(&s, &mut scales, b0)?;
        b0 += k;
    }
    Ok((codes, scales))
}

fn experts(e: &GpuExecutor, map: &MappedGguf, b: &str) -> Result<Experts, GpuModelError> {
    let (n, ff, lat) = (m5::EXPERTS, m5::EXPERT_FF, m5::LATENT);
    let up = raw(
        map,
        &format!("{b}.ffn_up_exps.weight"),
        GgmlType::Mxfp4,
        &[lat, ff, n],
    )?;
    let dn = raw(
        map,
        &format!("{b}.ffn_down_exps.weight"),
        GgmlType::Mxfp4,
        &[ff, lat, n],
    )?;
    let (w1, s1) = split_mxfp4(e, up)?;
    let (w2, s2) = split_mxfp4(e, dn)?;
    Ok(Experts { w1, s1, w2, s2 })
}

/// One MQA block's planes under `b` (`blk.{i}`), its K / V at KV layer `at`.
fn mqa(e: &GpuExecutor, map: &MappedGguf, b: &str, at: usize) -> Result<Mqa, GpuModelError> {
    let w = m5::WIDTH;
    let hd = m5::HEADS * m5::HEAD_DIM;
    let t = |s: &str| format!("{b}.{s}");
    Ok(Mqa {
        qkv: q8_plane(
            e,
            &[
                q8_rows(map, &t("attn_q.weight"), w, hd)?,
                q8_rows(map, &t("attn_k.weight"), w, m5::HEAD_DIM)?,
                q8_rows(map, &t("attn_v.weight"), w, m5::HEAD_DIM)?,
            ],
            w,
        )?,
        wo: kq(e, map, &t("attn_output.weight"), hd, w)?,
        idx_wk: kq(e, map, &t("indexer.attn_k.weight"), w, m5::IDX_DIM)?,
        idx_k_norm: (
            bf16_dev(e, map, &t("indexer.k_norm.weight"), m5::IDX_DIM)?,
            bf16_dev(e, map, &t("indexer.k_norm.bias"), m5::IDX_DIM)?,
        ),
        idx_q_norm: (
            bf16_dev(e, map, &t("indexer.q_norm.weight"), w)?,
            bf16_dev(e, map, &t("indexer.q_norm.bias"), w)?,
        ),
        idx_wq: kq(
            e,
            map,
            &t("indexer.attn_q_b.weight"),
            w,
            m5::IDX_HEADS * m5::IDX_DIM,
        )?,
        idx_wproj: bf16_plane(e, map, &t("indexer.proj.weight"), w, m5::IDX_HEADS)?,
        at,
    })
}

/// One latent MoE under `b`, its shared expert included.
fn moe(
    e: &GpuExecutor,
    map: &MappedGguf,
    b: &str,
    shortcut: Option<Read>,
) -> Result<Moe, GpuModelError> {
    let w = m5::WIDTH;
    let t = |s: &str| format!("{b}.{s}");
    Ok(Moe {
        shortcut,
        gate: bf16_plane(e, map, &t("ffn_gate_inp.weight"), w, m5::EXPERTS)?,
        bias: e.to_device(&f32s(map, &t("exp_probs_b.bias"), &[m5::EXPERTS])?)?,
        down: kq(e, map, &t("ffn_latent_down.weight"), w, m5::LATENT)?,
        up: kq(e, map, &t("ffn_latent_up.weight"), m5::LATENT, w)?,
        routed_norm: bf16_dev(e, map, &t("ffn_routed_norm.weight"), m5::LATENT)?,
        shared: Some((
            kq(e, map, &t("ffn_up_shexp.weight"), w, m5::EXPERT_FF)?,
            kq(e, map, &t("ffn_down_shexp.weight"), m5::EXPERT_FF, w)?,
        )),
        experts: experts(e, map, b)?,
    })
}

/// One GDP block's planes under `b`, its state at `at`.
fn gdp(e: &GpuExecutor, map: &MappedGguf, b: &str, at: usize) -> Result<Gdp, GpuModelError> {
    let w = m5::WIDTH;
    let t = |s: &str| format!("{b}.{s}");
    let rb = q8_row_bytes(w);
    let k = head_major(
        q8_rows(map, &t("attn_k.weight"), w, m5::GDP_K)?,
        m5::GDP_DK * rb,
    );
    let v = head_major(
        q8_rows(map, &t("attn_v.weight"), w, m5::GDP_V)?,
        m5::GDP_DV * rb,
    );
    let beta = head_major(
        q8_rows(
            map,
            &t("ssm_beta.weight"),
            w,
            m5::GDP_HEADS * m5::GDP_UPDATES,
        )?,
        rb,
    );
    // conv taps [channel][4]: q as is, the k / v channels head-major
    let taps = f32s(
        map,
        &t("ssm_conv1d.weight"),
        &[m5::GDP_CONV, m5::GDP_CHANNELS],
    )?;
    let tb: Vec<u8> = taps.iter().flat_map(|x| x.to_le_bytes()).collect();
    let cb = 4 * m5::GDP_CONV;
    let (q_end, k_end) = (m5::GDP_Q * cb, (m5::GDP_Q + m5::GDP_K) * cb);
    let mut conv = tb[..q_end].to_vec();
    conv.extend(head_major(&tb[q_end..k_end], m5::GDP_DK * cb));
    conv.extend(head_major(&tb[k_end..], m5::GDP_DV * cb));
    let conv: Vec<f32> = conv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(Gdp {
        // q | k | v | z | beta | decay: the beta / decay rows ride the same
        // plane (one launch, one activation quantize), landing after z
        qkvz: q8_plane(
            e,
            &[
                q8_rows(map, &t("attn_q.weight"), w, m5::GDP_Q)?,
                &k,
                &v,
                q8_rows(map, &t("attn_gate.weight"), w, m5::GDP_OUT)?,
                &beta,
                q8_rows(map, &t("ssm_alpha.weight"), w, m5::GDP_HEADS)?,
            ],
            w,
        )?,
        bd: None,
        conv: e.to_device_bf16(&bf16_exact(&t("ssm_conv1d.weight"), &conv)?)?,
        a: e.to_device(&f32s(map, &t("ssm_a.weight"), &[m5::GDP_HEADS])?)?,
        a_direct: true,
        dt_bias: e.to_device(&f32s(map, &t("ssm_dt.bias"), &[m5::GDP_HEADS])?)?,
        o_norm: bf16_dev(e, map, &t("ssm_norm.weight"), m5::GDP_OUT)?,
        wo: kq(e, map, &t("attn_output.weight"), m5::GDP_OUT, w)?,
        at,
    })
}

/// The token table: Q8_0 rows dequantized into bf16 on the device.
fn embed_table(e: &GpuExecutor, map: &MappedGguf) -> Result<CudaSlice<half::bf16>, GpuModelError> {
    let (w, v) = (m5::WIDTH, m5::VOCAB);
    let t = QuantTensor {
        bytes: e.to_device_u8(q8_rows(map, "token_embd.weight", w, v)?)?,
        ty: GgmlType::Q8_0,
        dims: vec![w, v],
    };
    let mut table = e.stream_alloc_bf16(v * w)?;
    const CHUNK: usize = 8192;
    let mut ids = e.alloc_u32(CHUNK)?;
    let mut f = e.alloc(CHUNK * w)?;
    let mut b = e.stream_alloc_bf16(CHUNK * w)?;
    for c0 in (0..v).step_by(CHUNK) {
        let host: Vec<u32> = (c0..c0 + CHUNK).map(|x| x as u32).collect();
        e.m5_htod_at(&host, &mut ids, 0)?;
        e.embed_gather_q8(&t, &ids, &mut f, w, CHUNK, 1.0)?;
        e.convert_f32_bf16(&f, &mut b, CHUNK * w)?;
        e.copy_region(&b, 0, &mut table, c0 * w, CHUNK * w)?;
    }
    e.synchronize()?;
    Ok(table)
}

/// The export's MTP file: the block one past the trunk and the nextn planes;
/// its MQA rows at KV layer 8. Its copies of the token table and head are
/// the trunk's planes again and stay unread.
fn load_mtp(e: &GpuExecutor, path: &Path) -> Result<Mtp, GpuModelError> {
    let map =
        MappedGguf::open(path).map_err(|e| unsupported(format!("{}: {e}", path.display())))?;
    let b = map
        .tensor_infos()
        .find_map(|t| t.name.strip_suffix(".nextn.eh_proj.weight"))
        .ok_or_else(|| unsupported(format!("{}: no nextn planes", path.display())))?
        .to_owned();
    let w = m5::WIDTH;
    let t = |s: &str| format!("{b}.{s}");
    Ok(Mtp {
        norm_e: bf16_dev(e, &map, &t("nextn.enorm.weight"), w)?,
        norm_h: bf16_dev(e, &map, &t("nextn.hnorm.weight"), w)?,
        linear: kq(e, &map, &t("nextn.eh_proj.weight"), 2 * w, w)?,
        attn_norm: bf16_dev(e, &map, &t("attn_norm.weight"), w)?,
        mqa: mqa(e, &map, &b, 8)?,
        ffn_norm: bf16_dev(e, &map, &t("ffn_norm.weight"), w)?,
        shortcut_norm: bf16_dev(e, &map, &t("ffn_pre_exp_norm.weight"), w)?,
        moe: moe(e, &map, &b, None)?,
        out_norm: bf16_dev(e, &map, &t("nextn.shared_head_norm.weight"), w)?,
        draft_nv4: None,
    })
    .inspect(|_| {
        let _ = e.synchronize();
        map.release_except(&[]);
    })
}

/// The draft head: the trunk's Q8_0 head re-quantized to NVFP4 on the device
/// (e4m3 per 16, the lm-head GEMVs' plane) - half its bytes for the three
/// head reads a round. None without the GEMV.
fn draft_nv4(
    e: &GpuExecutor,
    head: &DensePlane,
) -> Result<Option<crate::gpu::Nvf4Plane>, GpuModelError> {
    let DensePlane::Kq {
        w: QuantW::Q8(q),
        in_dim,
        out_dim,
    } = head
    else {
        return Ok(None);
    };
    if !e.has_nvf4_gemv() {
        return Ok(None);
    }
    let p = e.q8_0_to_nvf4(q)?;
    Ok(Some(crate::gpu::Nvf4Plane {
        data: p.data,
        scale: p.scale,
        scale2: 1.0,
        out_dim: *out_dim,
        in_dim: *in_dim,
        layout: crate::gpu::Nvf4Layout::Row,
        gu_pairs: false,
        scale_tc5: None,
    }))
}

impl GpuMistral5 {
    /// Load a GGUF export (`path`: the file, or a split family's first
    /// shard), its MTP file and mmproj when given, for contexts of `max_ctx`
    /// tokens and passes of up to `chunk` rows.
    pub fn load_gguf(
        exec: Arc<GpuExecutor>,
        path: &Path,
        mtp: Option<&Path>,
        mmproj: Option<&Path>,
        max_ctx: usize,
        chunk: usize,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_mistral5() || !exec.has_mistral5_tc() {
            return Err(unsupported("the pack lacks slots 1123-1149"));
        }
        let map =
            MappedGguf::open(path).map_err(|e| unsupported(format!("{}: {e}", path.display())))?;
        let cfg = m5::gguf_blocks(map.gguf()).map_err(unsupported)?;
        let e = &*exec;
        let w = m5::WIDTH;
        let held0 = e.process_mem_used().unwrap_or(0);
        // GB10's memory is unified: the export's page-cache copy and the
        // device planes share it, so every block's pages are dropped once
        // uploaded - a 53 GB file kept cached beside its 55 GB of planes left
        // a later load thrashing reclaim for minutes
        let embed = embed_table(e, &map)?;
        let head = kq(e, &map, "output.weight", w, m5::VOCAB)?;
        let readout = read(e, &map, "hc_head_read.weight", "output_norm.weight")?;
        e.synchronize()?;
        map.release_except(&[]);
        let mut blocks = Vec::with_capacity(cfg.len());
        let (mut gdp_at, mut mqa_at) = (0, 0);
        for (i, blk) in cfg.iter().enumerate() {
            let b = format!("blk.{i}");
            let t = |s: &str| format!("{b}.{s}");
            let rd = read(e, &map, &t("hc_attn_read.weight"), &t("attn_norm.weight"))?;
            let wr = write(
                e,
                &map,
                &t("hc_attn_write.weight"),
                &t("hc_attn_mix.weight"),
            )?;
            let mixer = match blk.mixer {
                MixerClass::Gdp => {
                    gdp_at += 1;
                    Mixer::Gdp(Box::new(gdp(e, &map, &b, gdp_at - 1)?))
                }
                MixerClass::Mqa => {
                    mqa_at += 1;
                    Mixer::Mqa(Box::new(mqa(e, &map, &b, mqa_at - 1)?))
                }
            };
            let ffn = match blk.ffn {
                FfnClass::None => None,
                kind => {
                    let kind = if kind == FfnClass::Dense {
                        FfnKind::Dense(Box::new((
                            kq(e, &map, &t("ffn_up.weight"), w, m5::DENSE_FF)?,
                            kq(e, &map, &t("ffn_down.weight"), m5::DENSE_FF, w)?,
                        )))
                    } else {
                        let sc = read(
                            e,
                            &map,
                            &t("hc_moe_read.weight"),
                            &t("ffn_pre_exp_norm.weight"),
                        )?;
                        FfnKind::Moe(Box::new(moe(e, &map, &b, Some(sc))?))
                    };
                    Some(Ffn {
                        read: read(e, &map, &t("hc_ffn_read.weight"), &t("ffn_norm.weight"))?,
                        write: write(e, &map, &t("hc_ffn_write.weight"), &t("hc_ffn_mix.weight"))?,
                        kind,
                    })
                }
            };
            blocks.push(Block {
                read: rd,
                write: wr,
                mixer,
                ffn,
            });
            e.synchronize()?;
            map.release_except(&[]);
        }
        drop(map);
        // spec "off" / `vision = false` leave the head / tower unloaded (the
        // runner drops the companions too; the switches hold either way)
        let mtp = mtp.filter(|_| std::env::var_os("PADDOCK_NO_SPEC").is_none());
        let mmproj = mmproj.filter(|_| std::env::var_os("PADDOCK_NO_VISION").is_none());
        let mtp = match mtp.map(|p| load_mtp(e, p)).transpose() {
            Ok(Some(mut m)) => {
                m.draft_nv4 = draft_nv4(e, &head)?;
                Some(Box::new(m))
            }
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(
                    "mistral5: MTP head not loaded ({err}); serving without spec decoding"
                );
                None
            }
        };
        let vision = match mmproj {
            Some(p) if e.has_mistral5_vision() && e.has_nemotron_embed() => {
                match MappedGguf::open(p)
                    .map_err(|err| unsupported(format!("{}: {err}", p.display())))
                    .and_then(|m| super::vision::Tower::load_mmproj(e, &m))
                {
                    Ok(t) => {
                        tracing::info!(
                            "mistral5: picture tower loaded from the mmproj, {:.2} GiB of f16 planes",
                            t.bytes as f64 / (1u64 << 30) as f64
                        );
                        Some(t)
                    }
                    Err(err) => {
                        tracing::warn!(
                            "mistral5: picture tower not loaded ({err}); serving text only"
                        );
                        None
                    }
                }
            }
            _ => None,
        };
        Self::assemble(
            exec.clone(),
            Planes {
                embed,
                head,
                readout,
                blocks,
                mtp,
                vision,
            },
            held0,
            max_ctx,
            chunk,
            true,
        )
    }
}
