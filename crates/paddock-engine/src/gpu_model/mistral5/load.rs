//! Loading the official release (Mistral's consolidated format) into the
//! lane's planes. A MoE FFN's tensors sit under its block's mixer index
//! (`Block::ffn_tensors`); the routed experts are stacked by expert straight
//! from their per-expert tensors; the MXFP8 planes are folded on the device
//! from bf16 + `qscale_weight` (slot 1128) - the reference's own conversion,
//! byte for byte.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::ggml_type::GgmlType;
use paddock_models::mistral5::{self as m5, Ffn as FfnClass, Mistral5Config, Mixer as MixerClass};
use paddock_models::safetensors::{ShardedSafetensors, StDtype};

use super::{
    Block, Experts, Ffn, FfnKind, Gdp, GpuMistral5, Mixer, Moe, Mqa, Mtp, Read, Scratch, Write, kv,
    spec,
};
use crate::gpu::{GpuExecutor, M5Gates, QuantTensor, RepackedMxfp4};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::{DensePlane, DenseStage};
use crate::gpu_model::st_load::{bf16_bytes, f32_tensor};

/// Rows of logits one head GEMM produces at once.
pub(crate) const HEAD_ROWS: usize = 64;

/// Key-list rows a pass may hold for the sparse MQA to split each row's keys
/// over spans (decode ticks, verifies, drafts of up to 64 rows; 17 MB of
/// partials). Wider passes fill the die a row a block.
pub(crate) const MQA_SPLIT_ROWS: usize = 64;

fn unsupported(e: impl std::fmt::Display) -> GpuModelError {
    GpuModelError::Unsupported(format!("mistral5: {e}"))
}

fn raw<'a>(
    st: &'a ShardedSafetensors,
    name: &str,
    dtype: StDtype,
    elems: usize,
) -> Result<&'a [u8], GpuModelError> {
    let (t, b) = st
        .bytes(name)
        .ok_or_else(|| unsupported(format!("{name}: tensor missing")))?;
    let width = match dtype {
        StDtype::Bf16 => 2,
        StDtype::F32 => 4,
        _ => 1,
    };
    if t.dtype != dtype || b.len() != elems * width {
        return Err(unsupported(format!(
            "{name}: {:?} {} bytes, expected {dtype:?} x {elems}",
            t.dtype,
            b.len()
        )));
    }
    Ok(b)
}

fn bf16_vec(bytes: &[u8]) -> Vec<half::bf16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_bits(u16::from_le_bytes(*c)))
        .collect()
}

fn bf16_dev(
    e: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    elems: usize,
) -> Result<CudaSlice<half::bf16>, GpuModelError> {
    let b = bf16_bytes(st, name, elems)?;
    e.to_device_bf16(&bf16_vec(b)).map_err(GpuModelError::from)
}

/// A bf16 plane of `parts` (name, rows) stacked by rows over `k` inputs.
fn bf16_plane(
    e: &GpuExecutor,
    st: &ShardedSafetensors,
    parts: &[(&str, usize)],
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    let n: usize = parts.iter().map(|p| p.1).sum();
    let bytes = if parts.len() == 1 {
        e.to_device_u8(bf16_bytes(st, parts[0].0, n * k)?)
            .map_err(GpuModelError::from)?
    } else {
        let mut cat = Vec::with_capacity(n * k * 2);
        for (name, rows) in parts {
            cat.extend_from_slice(bf16_bytes(st, name, rows * k)?);
        }
        e.to_device_u8(&cat).map_err(GpuModelError::from)?
    };
    Ok(DensePlane::Bf16(QuantTensor {
        bytes,
        ty: GgmlType::Bf16,
        dims: vec![k, n],
    }))
}

/// An MXFP8 plane of `parts` (tensor prefix, rows) over `k` inputs: each
/// part's bf16 `weight` and f32 `qscale_weight` stacked by rows and folded
/// on the device.
fn mx8_plane(
    e: &GpuExecutor,
    st: &ShardedSafetensors,
    parts: &[(&str, usize)],
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    let n: usize = parts.iter().map(|p| p.1).sum();
    let mut w = Vec::with_capacity(n * k);
    let mut qs: Vec<f32> = Vec::with_capacity(n * k / 32);
    for (pfx, rows) in parts {
        w.extend(bf16_vec(raw(
            st,
            &format!("{pfx}.weight"),
            StDtype::Bf16,
            rows * k,
        )?));
        let q = raw(
            st,
            &format!("{pfx}.qscale_weight"),
            StDtype::F32,
            rows * k / 32,
        )?;
        qs.extend(q.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
    }
    let wd = e.to_device_bf16(&w).map_err(GpuModelError::from)?;
    let qd = e.to_device(&qs).map_err(GpuModelError::from)?;
    let mut data = e.alloc_u8(n * k).map_err(GpuModelError::from)?;
    let mut scale = e.alloc_u8(n * k / 32).map_err(GpuModelError::from)?;
    let mut bad = e.alloc_u32(1).map_err(GpuModelError::from)?;
    e.m5_mxf8_fold(&wd, &qd, &mut data, &mut scale, &mut bad)?;
    if e.to_host_u32(&bad).map_err(GpuModelError::from)?[0] != 0 {
        return Err(unsupported(format!(
            "{}: a qscale is not a power of two",
            parts[0].0
        )));
    }
    Ok(DensePlane::Mxf8 {
        plane: RepackedMxfp4 { data, scale },
        in_dim: k,
        out_dim: n,
    })
}

fn read(
    e: &GpuExecutor,
    st: &ShardedSafetensors,
    logit: &str,
    norm: &str,
    width: usize,
) -> Result<Read, GpuModelError> {
    Ok(Read {
        logit: M5Gates::Logits(bf16_dev(e, st, logit, 3)?),
        norm: bf16_dev(e, st, norm, width)?,
    })
}

fn write(e: &GpuExecutor, st: &ShardedSafetensors, pfx: &str) -> Result<Write, GpuModelError> {
    Ok(Write {
        write: M5Gates::Logits(bf16_dev(e, st, &format!("{pfx}.write_logit"), 3)?),
        retention: M5Gates::Logits(bf16_dev(
            e,
            st,
            &format!("{pfx}.discount.retention_logit"),
            3,
        )?),
    })
}

fn experts(e: &GpuExecutor, st: &ShardedSafetensors, pfx: &str) -> Result<Experts, GpuModelError> {
    let (n, ff, lat) = (m5::EXPERTS, m5::EXPERT_FF, m5::LATENT);
    let (w1b, s1b) = (ff * lat / 2, ff * lat / 32);
    let (w2b, s2b) = (lat * ff / 2, lat * ff / 32);
    let mut out = Experts {
        w1: e.alloc_u8(n * w1b)?,
        s1: e.alloc_u8(n * s1b)?,
        w2: e.alloc_u8(n * w2b)?,
        s2: e.alloc_u8(n * s2b)?,
    };
    for x in 0..n {
        let p = format!("{pfx}.experts.{x}");
        e.upload_u8_at(
            raw(st, &format!("{p}.w1.weight"), StDtype::U8, w1b)?,
            &mut out.w1,
            x * w1b,
        )?;
        e.upload_u8_at(
            raw(st, &format!("{p}.w1.weight_scale"), StDtype::U8, s1b)?,
            &mut out.s1,
            x * s1b,
        )?;
        e.upload_u8_at(
            raw(st, &format!("{p}.w2.weight"), StDtype::U8, w2b)?,
            &mut out.w2,
            x * w2b,
        )?;
        e.upload_u8_at(
            raw(st, &format!("{p}.w2.weight_scale"), StDtype::U8, s2b)?,
            &mut out.s2,
            x * s2b,
        )?;
    }
    // the codes to the split nibble order every expert kernel reads (slot 1146)
    e.m5_fp4_split(&mut out.w1)?;
    e.m5_fp4_split(&mut out.w2)?;
    Ok(out)
}

/// One MQA layer's planes under `a` (`layers.{i}.attention` /
/// `mtp_layers.0.attention`), its K / V at KV layer `at`.
fn load_mqa(
    e: &GpuExecutor,
    st: &ShardedSafetensors,
    a: &str,
    at: usize,
) -> Result<Mqa, GpuModelError> {
    let w = m5::WIDTH;
    let hd = m5::HEADS * m5::HEAD_DIM;
    Ok(Mqa {
        qkv: mx8_plane(
            e,
            st,
            &[
                (&format!("{a}.wq"), hd),
                (&format!("{a}.wk"), m5::HEAD_DIM),
                (&format!("{a}.wv"), m5::HEAD_DIM),
            ],
            w,
        )?,
        wo: mx8_plane(e, st, &[(&format!("{a}.wo"), w)], hd)?,
        idx_wk: bf16_plane(
            e,
            st,
            &[(&format!("{a}.indexer.wk.weight"), m5::IDX_DIM)],
            w,
        )?,
        idx_k_norm: (
            bf16_dev(e, st, &format!("{a}.indexer.k_norm.weight"), m5::IDX_DIM)?,
            bf16_dev(e, st, &format!("{a}.indexer.k_norm.bias"), m5::IDX_DIM)?,
        ),
        idx_q_norm: (
            bf16_dev(e, st, &format!("{a}.indexer.q_input_norm.weight"), w)?,
            bf16_dev(e, st, &format!("{a}.indexer.q_input_norm.bias"), w)?,
        ),
        idx_wq: mx8_plane(
            e,
            st,
            &[(&format!("{a}.indexer.wq_b"), m5::IDX_HEADS * m5::IDX_DIM)],
            w,
        )?,
        idx_wproj: bf16_plane(
            e,
            st,
            &[(&format!("{a}.indexer.weights_proj.weight"), m5::IDX_HEADS)],
            w,
        )?,
        at,
    })
}

/// One latent MoE's planes under `f`, its shared expert when present (every
/// MoE of the release has one).
fn load_moe(
    e: &GpuExecutor,
    st: &ShardedSafetensors,
    f: &str,
    shortcut: Option<Read>,
) -> Result<Moe, GpuModelError> {
    let w = m5::WIDTH;
    let shared = if st.bytes(&format!("{f}.shared_experts.w1.weight")).is_some() {
        Some((
            mx8_plane(
                e,
                st,
                &[(&format!("{f}.shared_experts.w1"), m5::EXPERT_FF)],
                w,
            )?,
            mx8_plane(
                e,
                st,
                &[(&format!("{f}.shared_experts.w2"), w)],
                m5::EXPERT_FF,
            )?,
        ))
    } else {
        None
    };
    Ok(Moe {
        shortcut,
        gate: bf16_plane(e, st, &[(&format!("{f}.gate.weight"), m5::EXPERTS)], w)?,
        bias: e.to_device(&f32_tensor(st, &format!("{f}.router_biases"), m5::EXPERTS)?)?,
        down: bf16_plane(
            e,
            st,
            &[(&format!("{f}.routed_expert_down_proj.weight"), m5::LATENT)],
            w,
        )?,
        up: bf16_plane(
            e,
            st,
            &[(&format!("{f}.routed_expert_up_proj.weight"), w)],
            m5::LATENT,
        )?,
        routed_norm: bf16_dev(e, st, &format!("{f}.routed_expert_norm.weight"), m5::LATENT)?,
        shared,
        experts: experts(e, st, f)?,
    })
}

/// The MTP head, when the release ships one (`mtp_linear`) and the pack has
/// its helpers (slots 1150 / 1151); its MQA rows at KV layer 8.
fn load_mtp(e: &GpuExecutor, st: &ShardedSafetensors) -> Result<Option<Mtp>, GpuModelError> {
    if st.bytes("mtp_linear.weight").is_none() || !e.has_mistral5_mtp() {
        return Ok(None);
    }
    let w = m5::WIDTH;
    let l = "mtp_layers.0";
    Ok(Some(Mtp {
        norm_e: bf16_dev(e, st, "mtp_norm_e.weight", w)?,
        norm_h: bf16_dev(e, st, "mtp_norm_h.weight", w)?,
        linear: mx8_plane(e, st, &[("mtp_linear", w)], 2 * w)?,
        attn_norm: bf16_dev(e, st, &format!("{l}.attention_norm.weight"), w)?,
        mqa: load_mqa(e, st, &format!("{l}.attention"), 8)?,
        ffn_norm: bf16_dev(e, st, &format!("{l}.ffn_norm.weight"), w)?,
        shortcut_norm: bf16_dev(e, st, &format!("{l}.shortcut_moe_pre_norm.weight"), w)?,
        moe: load_moe(e, st, l, None)?,
        out_norm: bf16_dev(e, st, "mtp_norm.weight", w)?,
        // the release's drafts read its own bf16 head over the vocab prefix
        // (an NVFP4 copy cost this lane acceptance: spec2 71.2 -> 60.3%)
        draft_nv4: None,
    }))
}

impl Scratch {
    pub(crate) fn alloc(e: &GpuExecutor, rows: usize) -> Result<Self, GpuModelError> {
        let w = m5::WIDTH;
        let pairs = rows * m5::TOP_K;
        Ok(Self {
            rows,
            ids: e.alloc_u32(rows)?,
            row_sp: e.alloc_u32(rows)?,
            run_of: e.alloc_u32(rows)?,
            run_first: e.alloc_u32(rows)?,
            run_len: e.alloc_u32(rows)?,
            run_slot: e.alloc_u32(rows)?,
            groups: e.alloc_u32(rows)?,
            singles: e.alloc_u32(rows)?,
            sparse: e.alloc_u32(rows)?,
            sgroups: e.alloc_u32(rows)?,
            gout: e.alloc_u32(rows)?,
            head_rows: e.alloc_u32(rows)?,
            streams: e.stream_alloc_bf16(rows * 3 * w)?,
            xn: e.alloc(rows * w)?,
            xs: e.alloc(rows * w)?,
            xf: e.alloc(rows * w)?,
            proj: e.alloc(rows * (m5::GDP_CHANNELS + m5::GDP_OUT + 96))?,
            bd: e.alloc(rows * 96)?,
            conv: e.alloc(rows * m5::GDP_CHANNELS)?,
            beta: e.alloc(rows * 72)?,
            g: e.alloc(rows * 24)?,
            o: e.alloc(rows * m5::GDP_OUT)?,
            y: e.alloc(rows * m5::GDP_OUT)?,
            upd: e.alloc(rows * w)?,
            upd2: e.alloc(rows * w)?,
            att: e.alloc(rows * m5::HEADS * m5::HEAD_DIM)?,
            ik: e.alloc(rows * m5::IDX_DIM)?,
            ikn: e.alloc(rows * m5::IDX_DIM)?,
            qn: e.alloc(rows * w)?,
            iq: e.alloc(rows * m5::IDX_HEADS * m5::IDX_DIM)?,
            iw: e.alloc(rows * m5::IDX_HEADS)?,
            q8: e.alloc_u8(rows * m5::IDX_HEADS * m5::IDX_DIM)?,
            wq: e.alloc(rows * m5::IDX_HEADS)?,
            topk: e.alloc_i32(rows * m5::IDX_TOPK)?,
            count: e.alloc_u32(rows)?,
            mqa_part: e.alloc(MQA_SPLIT_ROWS * crate::gpu::M5_MQA_PART_ROW)?,
            scores: None,
            x16: e.stream_alloc_bf16(rows * w)?,
            ks_part: e.alloc(8 * m5::DENSE_FF * 16)?,
            img_rows: e.alloc_u32(rows)?,
            img_feats: e.alloc(rows * w)?,
            logits: e.alloc(rows * m5::EXPERTS)?,
            eids: e.alloc_u32(pairs)?,
            ewts: e.alloc(pairs)?,
            lat: e.alloc(rows * m5::LATENT)?,
            lat_out: e.alloc(rows * m5::LATENT)?,
            lat_n: e.alloc(rows * m5::LATENT)?,
            lat8: e.alloc_u8(rows * m5::LATENT)?,
            lat8s: e.alloc_u8(rows * m5::LATENT / 32)?,
            off: e.alloc_u32(m5::EXPERTS + 1)?,
            list: e.alloc_u32(pairs)?,
            active: e.alloc_u32(m5::EXPERTS)?,
            n_active: e.alloc_u32(1)?,
            tiles: e.alloc_u32(pairs.div_ceil(64) + m5::EXPERTS + 1)?,
            n_tiles: e.alloc_u32(1)?,
            hq: e.alloc_u8(pairs * m5::EXPERT_FF)?,
            hs: e.alloc_u8(pairs * m5::EXPERT_FF / 32)?,
            h: None,
            ey: e.alloc(pairs * m5::LATENT)?,
            ff: e.alloc(rows * m5::DENSE_FF)?,
            picks: e.alloc_u32(HEAD_ROWS)?,
            alt: e.alloc_u32(HEAD_ROWS)?,
            stats: e.alloc(HEAD_ROWS * 4)?,
            top2_part: e.alloc_u32(HEAD_ROWS * crate::gpu::M5_TOP2_PART_ROW)?,
            d_par: e.alloc_u32(HEAD_ROWS * 4)?,
            d_tpar: e.alloc_u32(HEAD_ROWS * 4)?,
            run_stash: e.alloc_u32(rows)?,
            run_cap: e.alloc_u32(rows)?,
            mh: e.alloc(rows * w)?,
            mx6: e.alloc(rows * 2 * w)?,
            mx: e.alloc(rows * w)?,
            mres: e.alloc(rows * w)?,
            mout: e.alloc(rows * w)?,
            head_in: e.alloc(rows.max(HEAD_ROWS) * w)?,
            head_out: e.alloc(HEAD_ROWS * m5::VOCAB)?,
        })
    }
}

impl GpuMistral5 {
    /// Load the release from `dir` for contexts of `max_ctx` tokens and
    /// passes of up to `chunk` rows; one slot until `enable_batch`.
    pub fn load(
        exec: Arc<GpuExecutor>,
        dir: &Path,
        max_ctx: usize,
        chunk: usize,
    ) -> Result<Self, GpuModelError> {
        let cfg = Mistral5Config::read(dir).map_err(unsupported)?;
        if !exec.has_mistral5() || !exec.has_mistral5_tc() {
            return Err(unsupported("the pack lacks slots 1123-1149"));
        }
        let st = ShardedSafetensors::open_index(dir, "consolidated.safetensors.index.json")
            .map_err(unsupported)?;
        let e = &*exec;
        let w = m5::WIDTH;
        let held0 = e.process_mem_used().unwrap_or(0);
        let embed = bf16_dev(e, &st, "tok_embeddings.weight", m5::VOCAB * w)?;
        let head = bf16_plane(e, &st, &[("output.weight", m5::VOCAB)], w)?;
        let readout = read(e, &st, "wide_residual_readout.read_logit", "norm.weight", w)?;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let (mut gdp_at, mut mqa_at) = (0, 0);
        for b in &cfg.blocks {
            let l = format!("layers.{}", b.mixer_sub);
            let rd = read(
                e,
                &st,
                &format!("{l}.attention_connection.reader.read_logit"),
                &format!("{l}.attention_norm.weight"),
                w,
            )?;
            let wr = write(e, &st, &format!("{l}.attention_connection.writer"))?;
            let a = format!("{l}.attention");
            let mixer = match b.mixer {
                MixerClass::Gdp => {
                    let mut conv = bf16_vec(raw(
                        &st,
                        &format!("{a}.q_conv1d.weight"),
                        StDtype::Bf16,
                        m5::GDP_Q * 4,
                    )?);
                    conv.extend(bf16_vec(raw(
                        &st,
                        &format!("{a}.k_conv1d.weight"),
                        StDtype::Bf16,
                        m5::GDP_K * 4,
                    )?));
                    conv.extend(bf16_vec(raw(
                        &st,
                        &format!("{a}.v_conv1d.weight"),
                        StDtype::Bf16,
                        m5::GDP_V * 4,
                    )?));
                    let g = Gdp {
                        qkvz: bf16_plane(
                            e,
                            &st,
                            &[
                                (&format!("{a}.wq.weight"), m5::GDP_Q),
                                (&format!("{a}.wk.weight"), m5::GDP_K),
                                (&format!("{a}.wv.weight"), m5::GDP_V),
                                (&format!("{a}.wo_gate.weight"), m5::GDP_OUT),
                            ],
                            w,
                        )?,
                        bd: Some(bf16_plane(
                            e,
                            &st,
                            &[
                                (
                                    &format!("{a}.w_beta.weight"),
                                    m5::GDP_HEADS * m5::GDP_UPDATES,
                                ),
                                (&format!("{a}.w_decay.weight"), m5::GDP_HEADS),
                            ],
                            w,
                        )?),
                        conv: e.to_device_bf16(&conv)?,
                        a: e.to_device(&f32_tensor(
                            &st,
                            &format!("{a}.decay.A_log"),
                            m5::GDP_HEADS,
                        )?)?,
                        a_direct: false,
                        dt_bias: e.to_device(&f32_tensor(
                            &st,
                            &format!("{a}.decay.dt_bias"),
                            m5::GDP_HEADS,
                        )?)?,
                        o_norm: bf16_dev(e, &st, &format!("{a}.o_norm.weight"), m5::GDP_OUT)?,
                        wo: bf16_plane(e, &st, &[(&format!("{a}.wo.weight"), w)], m5::GDP_OUT)?,
                        at: gdp_at,
                    };
                    gdp_at += 1;
                    Mixer::Gdp(Box::new(g))
                }
                MixerClass::Mqa => {
                    let q = load_mqa(e, &st, &a, mqa_at)?;
                    mqa_at += 1;
                    Mixer::Mqa(Box::new(q))
                }
            };
            let ffn = match (b.ffn, b.ffn_tensors()) {
                (FfnClass::None, _) | (_, None) => None,
                (kind, Some(fi)) => {
                    let f = format!("layers.{fi}");
                    let rd = read(
                        e,
                        &st,
                        &format!("{f}.ffn_connection.reader.read_logit"),
                        &format!("{f}.ffn_norm.weight"),
                        w,
                    )?;
                    let wr = write(e, &st, &format!("{f}.ffn_connection.writer"))?;
                    let kind = if kind == FfnClass::Dense {
                        FfnKind::Dense(Box::new((
                            mx8_plane(e, &st, &[(&format!("{f}.ffn.ffn.w1"), m5::DENSE_FF)], w)?,
                            mx8_plane(e, &st, &[(&format!("{f}.ffn.ffn.w2"), w)], m5::DENSE_FF)?,
                        )))
                    } else {
                        FfnKind::Moe(Box::new(load_moe(
                            e,
                            &st,
                            &f,
                            Some(read(
                                e,
                                &st,
                                &format!("{f}.shortcut_moe_reader.read_logit"),
                                &format!("{f}.shortcut_moe_pre_norm.weight"),
                                w,
                            )?),
                        )?))
                    };
                    Some(Ffn {
                        read: rd,
                        write: wr,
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
            // unified memory: drop the block's page-cache copy once uploaded
            e.synchronize()?;
            st.release_except(|_| false);
        }
        // spec "off" (`PADDOCK_NO_SPEC`) and `vision = false`
        // (`PADDOCK_NO_VISION`) leave the head / tower unloaded: the memory
        // the manager stops pricing for them
        let mtp = match if std::env::var_os("PADDOCK_NO_SPEC").is_some() {
            Ok(None)
        } else {
            load_mtp(e, &st)
        } {
            Ok(m) => m.map(Box::new),
            // the trunk serves without its drafter: say so, keep serving
            Err(err) => {
                tracing::warn!(
                    "mistral5: MTP head not loaded ({err}); serving without spec decoding"
                );
                None
            }
        };
        // the picture tower: the release ships it, the pack carries the
        // processor + overlay (1152 / 1153) and the Pixtral tower ops
        let vision = if st.bytes("vision_encoder.ln_pre.weight").is_some()
            && std::env::var_os("PADDOCK_NO_VISION").is_none()
            && e.has_mistral5_vision()
            && e.has_nemotron_embed()
        {
            match super::vision::Tower::load(e, &st) {
                Ok(t) => {
                    tracing::info!(
                        "mistral5: picture tower loaded, {:.2} GiB of f16 planes",
                        t.bytes as f64 / (1u64 << 30) as f64
                    );
                    Some(t)
                }
                Err(err) => {
                    tracing::warn!("mistral5: picture tower not loaded ({err}); serving text only");
                    None
                }
            }
        } else {
            None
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
            false,
        )
    }
}

/// The loaded planes either source (the release, a GGUF export) hands to
/// [`GpuMistral5::assemble`].
pub(crate) struct Planes {
    pub embed: CudaSlice<half::bf16>,
    pub head: DensePlane,
    pub readout: Read,
    pub blocks: Vec<Block>,
    pub mtp: Option<Box<Mtp>>,
    pub vision: Option<super::vision::Tower>,
}

impl GpuMistral5 {
    /// The lane over loaded planes: the dense stage (`kq`: the Q8_0 classes'
    /// staging too), scratch, a one-slot KV store until `enable_batch`.
    /// `held0`: the process's device bytes before the planes loaded.
    pub(crate) fn assemble(
        exec: Arc<GpuExecutor>,
        p: Planes,
        held0: u64,
        max_ctx: usize,
        chunk: usize,
        kq: bool,
    ) -> Result<Self, GpuModelError> {
        let e = &*exec;
        let mut stage = DenseStage::alloc(e, chunk, m5::DENSE_FF, m5::VOCAB, kq)?;
        // dev: every dense plane row by row through its one-row entry
        stage.row_exact = paddock_models::dev_var_os!("PADDOCK_M5_ROW_EXACT").is_some();
        // the Q8_0 planes decode in the int8 class (activations per 32, as
        // the export's own engine runs them)
        stage.wide_decode = kq && !crate::gpu_model::qwen4exp::f32_decode();
        e.synchronize()?;
        let weights_bytes = e.process_mem_used().unwrap_or(0).saturating_sub(held0);
        let scratch = Scratch::alloc(e, chunk)?;
        let mqa_layers = 8 + usize::from(p.mtp.is_some());
        // one slot, the whole context, until enable_batch re-plans
        let kv = kv::Kv::alloc(e, 1, max_ctx, max_ctx.div_ceil(kv::BLOCK), mqa_layers)?;
        tracing::info!(
            "mistral5: {} blocks loaded, {:.2} GiB of planes",
            p.blocks.len(),
            weights_bytes as f64 / (1u64 << 30) as f64
        );
        let mut p = p;
        let spec = spec::Spec::new(1);
        // the drafts pick within a vocab prefix: the NVFP4 head's first rows
        if let Some(nv) = p.mtp.as_deref_mut().and_then(|m| m.draft_nv4.as_mut()) {
            nv.out_dim = nv.out_dim.min(spec.draft_vocab);
        }
        Ok(Self {
            embed: p.embed,
            head: p.head,
            readout: p.readout,
            blocks: p.blocks,
            stage,
            kv,
            scratch,
            max_ctx,
            chunk,
            weights_bytes,
            moe_tc: !paddock_models::dev_var_os!("PADDOCK_M5_NO_TC").is_some(),
            mtp: p.mtp,
            spec,
            vision: p.vision,
            overlay: Vec::new(),
            prefix: None,
            pic_store: Default::default(),
            gguf: kq,
            trace: None,
            exec,
        })
    }
}
