//! Loading a GGUF export of Inkling 2 Mini (the `inkling2_loop` layout
//! mainline llama.cpp reads) into the lane's planes.
//!
//! What the export changes, and how each part comes back:
//! - the NVFP4 experts (layers 0-19) are the release's own codes and e4m3
//!   block scales in ggml's 64-value blocks, gate and up as two halves rather
//!   than interleaved rows - repacked to the release's layout byte for byte,
//!   so the lane's W4A4 kernels read exactly the release's bytes, and the
//!   per-expert `.scale` is the release's `amax / denominator` factor;
//! - the release's MXFP8 experts (20-23) were dequantized and re-quantized
//!   to Q8_0 by the converter: they ride the Q8_0 expert kernels, gate and up
//!   split out of the file's gate|up plane;
//! - the dense planes are Q8_0: they ride the qwen4exp dense classes
//!   (`DensePlane::Kq`), a fused plane's rows the export keeps in bf16 (the
//!   sinks, the full layers' dynamic conv taps) behind them as a tail;
//! - the planes the converter widened to F32 from the release's bf16 (convs,
//!   clips, the relative bank, the router, the loop controllers) narrow back
//!   to bf16 exactly - checked, a value with low bits set refuses the file.
//!
//! The picture tower comes from the export's mmproj (`Tower::load_mmproj`).
//! The DSpark draft is the release's own (`mtp.safetensors`, sideloaded):
//! its head and anchors read this lane's Q8_0 planes (the export's drafter
//! files are a re-formatted copy of the same weights).

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use paddock_models::ggml_type::GgmlType;
use paddock_models::inkling2 as ik;
use paddock_models::mapped::MappedGguf;

use super::{Controller, DYN, GpuInkling2, KV, Layer, Proj, Scratch, kv};
use crate::gpu::{GpuExecutor, Inkling2Experts, Inkling2Q8Experts, QuantTensor, QuantW};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::{DensePlane, DenseStage};

fn unsupported(s: String) -> GpuModelError {
    GpuModelError::Unsupported(s)
}

/// A tensor's bytes after checking its type and GGUF dims (`[ne0, ..]`).
fn raw<'a>(
    map: &'a MappedGguf,
    name: &str,
    ty: &[GgmlType],
    dims: &[usize],
) -> Result<&'a [u8], GpuModelError> {
    let (info, bytes) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    let d: Vec<usize> = info.dims.iter().map(|&x| x as usize).collect();
    if !ty.contains(&info.ggml_type) || d != dims {
        return Err(unsupported(format!(
            "{name}: {:?} {d:?}, expected one of {ty:?} {dims:?}",
            info.ggml_type
        )));
    }
    Ok(bytes)
}

fn ty_of(map: &MappedGguf, name: &str) -> Result<GgmlType, GpuModelError> {
    map.tensor_info(name)
        .map(|t| t.ggml_type)
        .ok_or_else(|| unsupported(format!("{name}: tensor missing")))
}

/// An F32 tensor's values (`n` of them, GGUF dims `dims`).
fn f32s(map: &MappedGguf, name: &str, dims: &[usize]) -> Result<Vec<f32>, GpuModelError> {
    let b = raw(map, name, &[GgmlType::F32], dims)?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// bf16 bytes of an F32 tensor that is the exact widening of the release's
/// bf16 (low half zero), or of a BF16 tensor as stored.
fn bf16_bytes(map: &MappedGguf, name: &str, dims: &[usize]) -> Result<Vec<u8>, GpuModelError> {
    if ty_of(map, name)? == GgmlType::Bf16 {
        return Ok(raw(map, name, &[GgmlType::Bf16], dims)?.to_vec());
    }
    bf16_exact(name, &f32s(map, name, dims)?)
}

fn bf16_exact(name: &str, v: &[f32]) -> Result<Vec<u8>, GpuModelError> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        let bits = x.to_bits();
        if bits & 0xffff != 0 {
            return Err(unsupported(format!(
                "{name}: {x} is not a bf16 value - the export re-quantized a plane the \
                 release ships in bf16"
            )));
        }
        out.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
    Ok(out)
}

fn dev_u8(exec: &GpuExecutor, b: &[u8]) -> Result<CudaSlice<u8>, GpuModelError> {
    exec.to_device_u8(b).map_err(GpuModelError::from)
}

fn dev_f32(exec: &GpuExecutor, v: &[f32]) -> Result<CudaSlice<f32>, GpuModelError> {
    exec.to_device(v).map_err(GpuModelError::from)
}

/// A `[out][in]` bf16 plane from its bytes (the QuantTensor `[in, out]` dims).
fn bf16_plane(
    exec: &GpuExecutor,
    bytes: &[u8],
    out: usize,
    in_dim: usize,
) -> Result<QuantTensor, GpuModelError> {
    if bytes.len() != out * in_dim * 2 {
        return Err(unsupported(format!(
            "bf16 plane: {} bytes for [{out}][{in_dim}]",
            bytes.len()
        )));
    }
    Ok(QuantTensor {
        bytes: dev_u8(exec, bytes)?,
        ty: GgmlType::Bf16,
        dims: vec![in_dim, out],
    })
}

/// A fused dense plane over `in_dim` inputs: the `main` tensors' rows back to
/// back, then the `tail` tensor's (each `(name, rows)`). All bf16: one bf16
/// plane, the release's own layout. Q8_0 main rows: one repacked Q8_0 plane
/// (the rows' blocks back to back) and a bf16 tail.
fn proj(
    exec: &GpuExecutor,
    map: &MappedGguf,
    main: &[(&str, usize)],
    tail: Option<(&str, usize)>,
    in_dim: usize,
) -> Result<Proj, GpuModelError> {
    let types = main
        .iter()
        .map(|(n, _)| ty_of(map, n))
        .collect::<Result<Vec<_>, _>>()?;
    let rows: usize = main.iter().map(|p| p.1).sum();
    if types.iter().all(|t| *t == GgmlType::Bf16) {
        let mut b = Vec::new();
        for (n, r) in main.iter().chain(tail.iter()) {
            b.extend_from_slice(raw(map, n, &[GgmlType::Bf16], &[in_dim, *r])?);
        }
        let all = rows + tail.map_or(0, |t| t.1);
        return Ok(Proj::Bf16(bf16_plane(exec, &b, all, in_dim)?));
    }
    if !types.iter().all(|t| *t == GgmlType::Q8_0) {
        return Err(unsupported(format!(
            "{}: {types:?} - the GGUF lane reads Q8_0 or BF16 dense planes",
            main[0].0
        )));
    }
    let main_plane = if let [(n, r)] = main {
        raw(map, n, &[GgmlType::Q8_0], &[in_dim, *r])?;
        exec.load_quantw(map, n)
            .map_err(|e| unsupported(format!("{n}: {e}")))?
    } else {
        let mut b = Vec::new();
        for (n, r) in main {
            b.extend_from_slice(raw(map, n, &[GgmlType::Q8_0], &[in_dim, *r])?);
        }
        QuantW::Q8(
            exec.repack_q8_blocks(&b, vec![in_dim, rows])
                .map_err(GpuModelError::from)?,
        )
    };
    let tail = match tail {
        Some((n, r)) => Some(bf16_plane(
            exec,
            &bf16_bytes(map, n, &[in_dim, r])?,
            r,
            in_dim,
        )?),
        None => None,
    };
    Ok(Proj::Q8 {
        main: DensePlane::Kq {
            w: main_plane,
            in_dim,
            out_dim: rows,
        },
        rows,
        tail,
    })
}

/// ggml NVFP4 `[k, rows, E]` (64-value blocks: four e4m3 scales, then 32
/// bytes holding value j of each 16-group in the low nibble of byte j and
/// value j + 8 in the high nibble) back to the release's layout: per expert
/// and row `k / 2` code bytes (value 2m low, 2m + 1 high) and `k / 16` scale
/// bytes. `gu`: the file's rows are [gate; up] halves, the release's
/// interleaved (gate row i at 2i, up row i at 2i + 1).
fn nvfp4_release(
    src: &[u8],
    n_expert: usize,
    rows: usize,
    k: usize,
    gu: bool,
) -> (Vec<u8>, Vec<u8>) {
    let (blocks, row_bytes) = (k / 64, k / 64 * 36);
    let mut codes = vec![0u8; n_expert * rows * k / 2];
    let mut scales = vec![0u8; n_expert * rows * k / 16];
    let per_expert = rows * k / 2;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = n_expert.div_ceil(threads);
    std::thread::scope(|s| {
        let c_chunks = codes.chunks_mut(chunk * per_expert);
        let s_chunks = scales.chunks_mut(chunk * rows * k / 16);
        for (t, (cs, ss)) in c_chunks.zip(s_chunks).enumerate() {
            s.spawn(move || {
                for el in 0..cs.len() / per_expert {
                    let e = t * chunk + el;
                    for r in 0..rows {
                        // the release row this file row lands on
                        let dst = if gu {
                            let half = rows / 2;
                            if r < half { 2 * r } else { 2 * (r - half) + 1 }
                        } else {
                            r
                        };
                        let row = &src[(e * rows + r) * row_bytes..][..row_bytes];
                        let co = &mut cs[(el * rows + dst) * k / 2..][..k / 2];
                        let so = &mut ss[(el * rows + dst) * k / 16..][..k / 16];
                        for b in 0..blocks {
                            let blk = &row[b * 36..b * 36 + 36];
                            for g in 0..4 {
                                so[b * 4 + g] = blk[g];
                                let qs = &blk[4 + g * 8..4 + g * 8 + 8];
                                let mut v = [0u8; 16];
                                for j in 0..8 {
                                    v[j] = qs[j] & 0x0f;
                                    v[j + 8] = qs[j] >> 4;
                                }
                                for m in 0..8 {
                                    co[b * 32 + g * 8 + m] = v[2 * m] | (v[2 * m + 1] << 4);
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    (codes, scales)
}

/// A layer's routed experts: NVFP4 below `MXFP8_FROM` (the release's codes,
/// repacked), Q8_0 from it (the converter's re-quantization of the
/// release's MXFP8, gate and up split).
fn experts(
    exec: &GpuExecutor,
    map: &MappedGguf,
    i: usize,
) -> Result<Inkling2Experts, GpuModelError> {
    let (e, h, ff) = (ik::EXPERTS, ik::WIDTH, ik::FF);
    let gu = format!("blk.{i}.ffn_gate_up_exps");
    let dn = format!("blk.{i}.ffn_down_exps");
    let empty = || exec.alloc_u8(1).map_err(GpuModelError::from);
    if i < ik::MXFP8_FROM {
        let nv = [GgmlType::Nvfp4];
        let (w13, s13) = nvfp4_release(
            raw(map, &format!("{gu}.weight"), &nv, &[h, 2 * ff, e])?,
            e,
            2 * ff,
            h,
            true,
        );
        let (w2, s2) = nvfp4_release(
            raw(map, &format!("{dn}.weight"), &nv, &[ff, h, e])?,
            e,
            h,
            ff,
            false,
        );
        let f13 = f32s(map, &format!("{gu}.scale"), &[e])?;
        let f2 = f32s(map, &format!("{dn}.scale"), &[e])?;
        return Ok(Inkling2Experts {
            fmt: 0,
            w13: dev_u8(exec, &w13)?,
            s13: dev_u8(exec, &s13)?,
            f13: Some(dev_f32(exec, &f13)?),
            w2: dev_u8(exec, &w2)?,
            s2: dev_u8(exec, &s2)?,
            f2: Some(dev_f32(exec, &f2)?),
            n_expert: e,
            hidden: h,
            ff,
            q8: None,
        });
    }
    let q8 = [GgmlType::Q8_0];
    let src = raw(map, &format!("{gu}.weight"), &q8, &[h, 2 * ff, e])?;
    // a Q8_0 row is h / 32 blocks of 34 bytes; the file's expert rows are
    // [gate; up]
    let row = h / 32 * 34;
    let (mut gate, mut up) = (
        Vec::with_capacity(src.len() / 2),
        Vec::with_capacity(src.len() / 2),
    );
    for x in 0..e {
        let base = x * 2 * ff * row;
        gate.extend_from_slice(&src[base..base + ff * row]);
        up.extend_from_slice(&src[base + ff * row..base + 2 * ff * row]);
    }
    let repack = |b: &[u8]| {
        exec.repack_q8_blocks(b, vec![h, ff, e])
            .map_err(GpuModelError::from)
    };
    raw(map, &format!("{dn}.weight"), &q8, &[ff, h, e])?;
    let down = exec
        .repack_q8(map, &format!("{dn}.weight"))
        .map_err(|er| unsupported(format!("{dn}.weight: {er}")))?;
    Ok(Inkling2Experts {
        fmt: 2,
        w13: empty()?,
        s13: empty()?,
        f13: None,
        w2: empty()?,
        s2: empty()?,
        f2: None,
        n_expert: e,
        hidden: h,
        ff,
        q8: Some(Box::new(Inkling2Q8Experts {
            gate: repack(&gate)?,
            up: repack(&up)?,
            down,
        })),
    })
}

fn layer(exec: &GpuExecutor, map: &MappedGguf, i: usize) -> Result<Layer, GpuModelError> {
    let (w, heads, hd) = (ik::WIDTH, ik::HEADS, ik::HEAD_DIM);
    let full = ik::full_attention(i);
    let p = format!("blk.{i}");
    let n = |s: &str| format!("{p}.{s}");
    let qrs = proj(
        exec,
        map,
        &[
            (&n("attn_q.weight"), heads * hd),
            (&n("attn_rel.weight"), heads * ik::D_REL),
        ],
        Some((&n("attn_sink_proj.weight"), heads)),
        w,
    )?;
    let gate = proj(exec, map, &[(&n("attn_gate.weight"), heads * hd)], None, w)?;
    let kv = |c: &str| {
        let tail = format!("{p}.attn_{c}_conv_proj.weight");
        proj(
            exec,
            map,
            &[(&n(&format!("attn_{c}.weight")), KV)],
            full.then_some((tail.as_str(), DYN)),
            w,
        )
    };
    let k = kv("k")?;
    let v = kv("v")?;
    let o = proj(
        exec,
        map,
        &[(&n("attn_output.weight"), w)],
        None,
        heads * hd,
    )?;
    // [24][128] / [24][16]: the clips keep the release's memory order
    let q_scale = dev_u8(
        exec,
        &bf16_bytes(map, &n("attn_q_clip.weight"), &[hd, heads])?,
    )?;
    let rel_scale = dev_u8(
        exec,
        &bf16_bytes(map, &n("attn_rel_clip.weight"), &[ik::D_REL, heads])?,
    )?;
    // the export transposed the bank: its memory is the [1024][16] layout
    // the prompt-row attention reads (`rel_bank_t`); the release's [16][1024]
    // is the transpose back
    let bank_t = bf16_bytes(
        map,
        &n("attn_rel_bias.weight"),
        &[ik::D_REL, ik::REL_EXTENT],
    )?;
    let mut bank = vec![0u8; bank_t.len()];
    for d in 0..ik::REL_EXTENT {
        for r in 0..ik::D_REL {
            let (src, dst) = (2 * (d * ik::D_REL + r), 2 * (r * ik::REL_EXTENT + d));
            bank[dst..dst + 2].copy_from_slice(&bank_t[src..src + 2]);
        }
    }
    // K / V taps: the export stores [channel][4] for every layer. The sliding
    // layers' release layout is the same ([KV][1][4]); the full layers'
    // static taps are the release's [4][KV] by lag, which the converter
    // flipped by lag and transposed - undone here.
    let conv = |c: &str| -> Result<CudaSlice<u8>, GpuModelError> {
        let t = bf16_bytes(
            map,
            &n(&format!("attn_{c}_conv.weight")),
            &[ik::SCONV_K, KV],
        )?;
        if !full {
            return dev_u8(exec, &t);
        }
        let mut out = vec![0u8; t.len()];
        for ch in 0..KV {
            for lag in 0..ik::SCONV_K {
                let src = 2 * (ch * ik::SCONV_K + (ik::SCONV_K - 1 - lag));
                let dst = 2 * (lag * KV + ch);
                out[dst..dst + 2].copy_from_slice(&t[src..src + 2]);
            }
        }
        dev_u8(exec, &out)
    };
    let k_conv = conv("k")?;
    let v_conv = conv("v")?;
    let attn_conv = dev_u8(
        exec,
        &bf16_bytes(map, &n("attn_post_conv.weight"), &[ik::SCONV_K, w])?,
    )?;
    let mlp_conv = dev_u8(
        exec,
        &bf16_bytes(map, &n("ffn_post_conv.weight"), &[ik::SCONV_K, w])?,
    )?;
    let norm = |s: &str| -> Result<CudaSlice<f32>, GpuModelError> {
        dev_f32(exec, &f32s(map, &n(&format!("{s}.weight")), &[w])?)
    };
    let in_norm = if full {
        vec![
            norm("attn_q_inp_norm")?,
            norm("attn_k_inp_norm")?,
            norm("attn_v_inp_norm")?,
        ]
    } else {
        vec![norm("attn_norm")?]
    };
    let mlp_norm = norm("ffn_norm")?;
    let attn_q = if i == 0 {
        None
    } else {
        let dims: &[usize] = if full { &[w, 3] } else { &[w] };
        Some(dev_f32(
            exec,
            &f32s(map, &n("attn_res_query.weight"), dims)?,
        )?)
    };
    let mlp_q = dev_f32(exec, &f32s(map, &n("ffn_res_query.weight"), &[w])?)?;
    let router = bf16_plane(
        exec,
        &bf16_bytes(map, &n("ffn_gate_inp.weight"), &[w, ik::EXPERTS])?,
        ik::EXPERTS,
        w,
    )?;
    let router_bias = dev_f32(exec, &f32s(map, &n("exp_probs_b.bias"), &[ik::EXPERTS])?)?;
    let ctrl = if ik::looped(i) {
        let c = |s: &str| -> Result<Controller, GpuModelError> {
            let pre = n(&format!("loop_{s}_ctrl"));
            Ok(Controller {
                down: bf16_plane(
                    exec,
                    &bf16_bytes(map, &format!("{pre}_down.weight"), &[2 * w, ik::GATE_RANK])?,
                    ik::GATE_RANK,
                    2 * w,
                )?,
                forget: dev_u8(
                    exec,
                    &bf16_bytes(map, &format!("{pre}_forget.weight"), &[ik::GATE_RANK, w])?,
                )?,
                gain: dev_u8(
                    exec,
                    &bf16_bytes(map, &format!("{pre}_gain.weight"), &[ik::GATE_RANK, w])?,
                )?,
            })
        };
        // q gates the query input (the release's `attn` controller)
        Some([c("q")?, c("k")?, c("v")?, c("ffn")?])
    } else {
        None
    };
    Ok(Layer {
        full,
        qrs,
        gate,
        k,
        v,
        o,
        q_scale,
        rel_scale,
        rel_bank: dev_u8(exec, &bank)?,
        rel_bank_t: dev_u8(exec, &bank_t)?,
        k_conv,
        v_conv,
        attn_conv,
        mlp_conv,
        in_norm,
        mlp_norm,
        attn_q,
        mlp_q,
        router,
        router_bias,
        experts: experts(exec, map, i)?,
        ctrl,
    })
}

/// The header's geometry against the lane's constants: a file that differs
/// anywhere is another model.
fn check_meta(map: &MappedGguf) -> Result<(), GpuModelError> {
    let g = map.gguf();
    let arch = g
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if arch != "inkling2_loop" {
        return Err(unsupported(format!(
            "inkling2: general.architecture {arch:?}, the lane reads inkling2_loop"
        )));
    }
    let u = |k: &str| {
        g.metadata
            .get(&format!("inkling2_loop.{k}"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    };
    let want = [
        ("block_count", ik::LAYERS),
        ("embedding_length", ik::WIDTH),
        ("expert_count", ik::EXPERTS),
        ("expert_used_count", ik::TOP_K),
        ("expert_feed_forward_length", ik::FF),
        ("loop.start", ik::LOOP_START),
        ("loop.end", ik::LOOP_END),
        ("loop.gate_rank", ik::GATE_RANK),
        ("attention.key_length", ik::HEAD_DIM),
        ("attention.relative_length", ik::D_REL),
        ("attention.relative_extent", ik::REL_EXTENT),
        ("shortconv.l_cache", ik::SCONV_K),
        ("vocab_size", ik::VOCAB),
    ];
    for (k, v) in want {
        if u(k) != Some(v) {
            return Err(unsupported(format!(
                "inkling2: {k} = {:?}, the lane serves {v}",
                u(k)
            )));
        }
    }
    Ok(())
}

impl GpuInkling2 {
    /// Load a GGUF export from `path` (see the module doc), like
    /// [`Self::load`]: sequences of up to `max_ctx` positions, prompt chunks
    /// of up to `chunk` rows, K / V rows in class `kv_dtype`.
    /// `mmproj`: the export's picture tower (unless `PADDOCK_NO_VISION`);
    /// `draft`: a directory holding the release's `mtp.safetensors`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_gguf(
        exec: Arc<GpuExecutor>,
        path: &Path,
        mmproj: Option<&Path>,
        draft: Option<&Path>,
        max_ctx: usize,
        chunk: usize,
        kv_dtype: u32,
    ) -> Result<Self, GpuModelError> {
        if !exec.has_inkling2()
            || !exec.has_bf16_dense()
            || !exec.has_embed_gather_bf16()
            || !exec.has_q8_0_moe_raw()
        {
            return Err(GpuModelError::Unsupported(
                "Inkling 2's GGUF lane needs pack slots 977-990, 1092-1093 and the bf16 lane"
                    .into(),
            ));
        }
        let map =
            MappedGguf::open(path).map_err(|e| unsupported(format!("{}: {e}", path.display())))?;
        check_meta(&map)?;
        let (w, e) = (ik::WIDTH, &*exec);
        let held0 = e.process_mem_used().unwrap_or(0);
        let embed = QuantTensor {
            bytes: dev_u8(
                e,
                raw(
                    &map,
                    "token_embd.weight",
                    &[GgmlType::Q8_0],
                    &[w, ik::VOCAB],
                )?,
            )?,
            ty: GgmlType::Q8_0,
            dims: vec![w, ik::VOCAB],
        };
        // the head's real rows only: a Q8_0 row is its own blocks, so the
        // padded vocabulary's tail drops off the plane exactly
        let head = raw(&map, "output.weight", &[GgmlType::Q8_0], &[w, ik::VOCAB])?;
        let unembed = Proj::Q8 {
            main: DensePlane::Kq {
                w: QuantW::Q8(
                    e.repack_q8_blocks(
                        &head[..ik::VOCAB_REAL * (w / 32 * 34)],
                        vec![w, ik::VOCAB_REAL],
                    )
                    .map_err(GpuModelError::from)?,
                ),
                in_dim: w,
                out_dim: ik::VOCAB_REAL,
            },
            rows: ik::VOCAB_REAL,
            tail: None,
        };
        let embed_norm = dev_f32(e, &f32s(&map, "token_embd_norm.weight", &[w])?)?;
        let norm = dev_f32(e, &f32s(&map, "output_norm.weight", &[w])?)?;
        let final_q = dev_f32(e, &f32s(&map, "output_res_query.weight", &[w])?)?;
        // each looped layer's four message queries, already [q, k, v, mlp]
        let msg_q = (ik::LOOP_START..ik::LOOP_END)
            .map(|i| {
                dev_f32(
                    e,
                    &f32s(&map, &format!("blk.{i}.loop_msg_query.weight"), &[w, 4])?,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layers = (0..ik::LAYERS)
            .map(|i| layer(e, &map, i))
            .collect::<Result<Vec<_>, _>>()?;
        e.synchronize()?;
        let target_bytes = e.process_mem_used().unwrap_or(0).saturating_sub(held0);
        let mut draft = match draft {
            Some(dir) => super::draft::Draft::load(e, dir, &unembed)?,
            None => None,
        };
        let on = draft.is_some();
        // the draft's planes count as weights, its round scratch does not
        e.synchronize()?;
        let weights_bytes = e.process_mem_used().unwrap_or(0).saturating_sub(held0);
        tracing::info!(
            target_bytes,
            draft_bytes = weights_bytes.saturating_sub(target_bytes),
            "inkling2 GGUF weights: {:.2} GiB ({:.2} GiB of it the DSpark draft)",
            weights_bytes as f64 / (1u64 << 30) as f64,
            weights_bytes.saturating_sub(target_bytes) as f64 / (1u64 << 30) as f64
        );
        if let Some(d) = draft.as_mut() {
            d.alloc_scratch(e, 1, chunk)?;
        }
        // the picture tower and its pass workspace, resident before the KV
        // plan reads what is free (as the release's lane)
        let vision = match mmproj {
            Some(_) if std::env::var_os("PADDOCK_NO_VISION").is_some() => {
                tracing::info!("inkling2: PADDOCK_NO_VISION - the picture tower left unloaded");
                None
            }
            Some(mp) => {
                let mm = MappedGguf::open(mp)
                    .map_err(|er| unsupported(format!("{}: {er}", mp.display())))?;
                Some(super::vision::Tower::load_mmproj(exec.clone(), &mm)?)
            }
            None => None,
        };
        // the widest dense input is the attention rows into o
        let mut stage = DenseStage::alloc(e, chunk, ik::HEADS * ik::HEAD_DIM, ik::VOCAB, true)?;
        stage.wide_decode = true;
        // the side stream's: k / v inputs, their planes' rows
        let mut stage2 = DenseStage::alloc(e, super::SIDE_ROWS, ik::WIDTH, KV + DYN, true)?;
        stage2.wide_decode = true;
        let kv = kv::Kv::alloc(e, 1, max_ctx, chunk, kv_dtype, max_ctx.div_ceil(16), on)?;
        let scratch = Scratch::alloc(e, chunk, on, true)?;
        Ok(Self {
            exec,
            embed,
            embed_norm,
            norm,
            final_q,
            msg_q,
            unembed,
            layers,
            stage: Some(stage),
            stage2: Some(stage2),
            pf_ahead: None,
            kv,
            draft,
            last_verify: Vec::new(),
            draft_margins: None,
            queue: Default::default(),
            vision,
            prefix: None,
            overlay: Vec::new(),
            graphs: Default::default(),
            graph_seen: Default::default(),
            scratch,
            max_ctx,
            chunk,
            weights_bytes,
            trace_rows: 0,
            trace: Vec::new(),
            stages: Vec::new(),
        })
    }
}

/// FNV-1a over a plane's bytes.
fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl GpuInkling2 {
    /// Gates: a digest of every plane both lanes hold from the same release
    /// bytes - the NVFP4 experts and their factors, the convs, clips and
    /// relative banks, the router and controllers, norms and queries, and the
    /// bf16 rows of the fused planes (the sinks, the full layers' conv taps).
    /// The release's lane and a GGUF export's must agree name for name; the
    /// planes the export re-quantized (Q8_0) are not listed.
    pub fn plane_digests(&self) -> Result<Vec<(String, u64)>, GpuModelError> {
        let e = &*self.exec;
        let u8s = |b: &CudaSlice<u8>| e.to_host_u8_len(b, b.len()).map(|v| fnv(&v));
        let f32s = |b: &CudaSlice<f32>| {
            e.to_host(b)
                .map(|v| fnv(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()))
        };
        // a fused plane's bf16 rows past `rows` (of `in_dim` inputs)
        let tail = |p: &Proj, rows: usize, in_dim: usize| -> Result<u64, GpuModelError> {
            match p {
                Proj::Bf16(t) => {
                    let all = e.to_host_u8_len(&t.bytes, t.bytes.len())?;
                    Ok(fnv(&all[rows * in_dim * 2..]))
                }
                Proj::Q8 { tail: Some(t), .. } => Ok(u8s(&t.bytes)?),
                Proj::Q8 { tail: None, .. } => Err(unsupported(
                    "plane_digests: a fused plane without its tail".into(),
                )),
            }
        };
        let mut out = vec![
            ("embed_norm".to_owned(), f32s(&self.embed_norm)?),
            ("vision".to_owned(), u64::from(self.vision.is_some())),
            ("norm".to_owned(), f32s(&self.norm)?),
            ("final_q".to_owned(), f32s(&self.final_q)?),
        ];
        for (j, q) in self.msg_q.iter().enumerate() {
            out.push((format!("msg_q{j}"), f32s(q)?));
        }
        let (w, heads, hd) = (ik::WIDTH, ik::HEADS, ik::HEAD_DIM);
        for (i, ly) in self.layers.iter().enumerate() {
            let mut put = |n: &str, h: u64| out.push((format!("L{i}.{n}"), h));
            put(
                "qrs.sinks",
                tail(&ly.qrs, heads * hd + heads * ik::D_REL, w)?,
            );
            if ly.full {
                put("k.taps", tail(&ly.k, KV, w)?);
                put("v.taps", tail(&ly.v, KV, w)?);
            }
            for (n, b) in [
                ("q_scale", &ly.q_scale),
                ("rel_scale", &ly.rel_scale),
                ("rel_bank", &ly.rel_bank),
                ("rel_bank_t", &ly.rel_bank_t),
                ("k_conv", &ly.k_conv),
                ("v_conv", &ly.v_conv),
                ("attn_conv", &ly.attn_conv),
                ("mlp_conv", &ly.mlp_conv),
                ("router", &ly.router.bytes),
            ] {
                put(n, u8s(b)?);
            }
            for (j, b) in ly.in_norm.iter().enumerate() {
                put(&format!("in_norm{j}"), f32s(b)?);
            }
            put("mlp_norm", f32s(&ly.mlp_norm)?);
            if let Some(q) = &ly.attn_q {
                put("attn_q", f32s(q)?);
            }
            put("mlp_q", f32s(&ly.mlp_q)?);
            put("router_bias", f32s(&ly.router_bias)?);
            let x = &ly.experts;
            if x.fmt == 0 {
                put("w13", u8s(&x.w13)?);
                put("s13", u8s(&x.s13)?);
                put("w2", u8s(&x.w2)?);
                put("s2", u8s(&x.s2)?);
                for (n, f) in [("f13", &x.f13), ("f2", &x.f2)] {
                    if let Some(f) = f {
                        put(n, f32s(f)?);
                    }
                }
            }
            if let Some(c) = &ly.ctrl {
                for (j, c) in c.iter().enumerate() {
                    put(&format!("ctrl{j}.down"), u8s(&c.down.bytes)?);
                    put(&format!("ctrl{j}.forget"), u8s(&c.forget)?);
                    put(&format!("ctrl{j}.gain"), u8s(&c.gain)?);
                }
            }
        }
        if let Some(t) = &self.vision {
            for (n, b) in t.digests()? {
                out.push((n, fnv(&b)));
            }
        }
        Ok(out)
    }
}
