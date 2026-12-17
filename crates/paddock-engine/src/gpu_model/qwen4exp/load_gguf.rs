//! Contributed by NodeNestor (github.com/Nodenester) in truespar/paddock PR #18.
//! Qwen3.8-Flash-Next off a llama.cpp `qwen4exp` GGUF - the Unsloth UD
//! exports (UD-IQ1_S, UD-Q2_K_XL, UD-Q4_K_XL, ...) and any requant of them.
//!
//! The safetensors loader (`load.rs`) is the parity lane and stays as it is;
//! this is the consumer-card lane: every dense projection lands as a
//! `DensePlane::Kq` on the qwen35 k-quant/Q8_0 dense streams, the routed
//! experts as k-quant / i-quant seats on the repacked MoE stream - in VRAM,
//! or host-mapped under `[moe_offload]` with the slot cache
//! (`enable_moe_cache`) - and the PLE n-gram table stays a host mmap of the
//! GGUF, gathered per token on the CPU (`forward.rs::gather_ple_rows`).
//!
//! What the converter did to the bytes, and what this loader does about it
//! (llama.cpp `conversion/qwen4exp.py` + the `_LinearAttentionVReorderBase`
//! it inherits):
//! - GDN value heads are in TILED order (qkv V rows, z, a/b, A, dt_bias,
//!   the conv's V channels, out_proj's columns). The pack's DeltaNet kernels
//!   read exactly that order (`hk = hv % n_k_heads`), so nothing is permuted
//!   here.
//! - `A_log` is stored as `-exp(A_log)` (`ssm_a`) - which is the form the
//!   gate kernel consumes; `a_log` is recovered as `ln(-ssm_a)`.
//! - Every `*norm.weight` except the GDN's own carries the Gemma `+1`. The
//!   pack applies `(1+w)` itself for the hyper-connection, PLE and indexer
//!   norms (`q4x_group_norm_1p`), so those are handed back as raw `w`; the
//!   attention q/k norms are consumed in `(1+w)` form and pass through.
//! - The indexer's fused `index_qk_proj` was split into `indexer.q_proj` and
//!   `indexer.k_proj`; they are joined back (rows q then k, bf16 as shipped).
//! - The shared-expert scalar gate (`ffn_gate_inp_shexp`) is appended to the
//!   router as row `n_expert`, as the safetensors loader does.
//! - The newer export (Qwen4-35B-A3B's GGUFs) fuses projections that read the
//!   same input along the out dim: `attn_qkv_gate` = [qkv | z],
//!   `ssm_beta_alpha` = [b | a] (Q8_0, not F32), `hc_*_down_inject` =
//!   [down | inject]. They are split back by rows at load; the older split
//!   names still load.
//!
//! Unknown shape or type is an error, never a default.

use std::sync::Arc;

use paddock_models::ggml_type::GgmlType;
use paddock_models::mapped::MappedGguf;
use paddock_models::qwen4exp::{Qwen4ExpBlock, Qwen4ExpConfig, Qwen4ExpPleHash};

use crate::gpu::{DeviceTensor, GpuExecutor, QuantTensor, QuantW, RepackedKQ};
use crate::gpu_model::gpt_oss::GpuModelError;

use super::{
    AttnW, DensePlane, Embed, ExpertSeats, GdnW, HcW, KqSeat, MixerW, MoeW, PleW, Qwen4ExpLayer,
};

fn unsupported(m: String) -> GpuModelError {
    GpuModelError::Unsupported(m)
}

/// GGUF dims of a tensor, `[ne0, ne1, ...]` (ne0 = the contiguous dim).
fn dims_of(map: &MappedGguf, name: &str) -> Result<Vec<usize>, GpuModelError> {
    let (info, _) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    Ok(info.dims.iter().map(|&d| d as usize).collect())
}

fn want_dims(map: &MappedGguf, name: &str, want: &[usize]) -> Result<(), GpuModelError> {
    let d = dims_of(map, name)?;
    if d != want {
        return Err(unsupported(format!("{name}: dims {d:?}, want {want:?}")));
    }
    Ok(())
}

/// An F32 tensor's values, checked to hold exactly `want` elements. F16 /
/// BF16 widen exactly (Qwen4's export writes `ple_conv1d` as F16).
fn f32_vec(map: &MappedGguf, name: &str, want: usize) -> Result<Vec<f32>, GpuModelError> {
    let (info, bytes) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    let width = match info.ggml_type {
        GgmlType::F32 => 4,
        GgmlType::F16 | GgmlType::Bf16 => 2,
        ty => return Err(unsupported(format!("{name}: type {ty:?}, want F32"))),
    };
    if bytes.len() != want * width {
        return Err(unsupported(format!(
            "{name}: {} bytes for {want} {:?}",
            bytes.len(),
            info.ggml_type
        )));
    }
    Ok(match info.ggml_type {
        GgmlType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect(),
        GgmlType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect(),
        _ => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    })
}

fn f32_dt(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    dims: Vec<usize>,
) -> Result<DeviceTensor, GpuModelError> {
    let n: usize = dims.iter().product();
    super::load::dt(exec, f32_vec(map, name, n)?, dims).map_err(GpuModelError::from)
}

/// An F32 plane that may also ship as Q8_0: the MTP head's `hc_*_inject`
/// rows are Q8_0 where the trunk's are F32. The mix kernels read f32, so a
/// Q8_0 copy is expanded on the host - that is the Q8_0 values themselves
/// (scale x int8), not a requant, and the plane is 4 rows.
fn f32_or_q8_dt(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    dims: Vec<usize>,
) -> Result<DeviceTensor, GpuModelError> {
    let n: usize = dims.iter().product();
    super::load::dt(exec, f32_or_q8_vec(map, name, n)?, dims).map_err(GpuModelError::from)
}

/// The values of an F32 or Q8_0 tensor of exactly `want` elements; Q8_0 is
/// expanded as stored (scale x int8).
fn f32_or_q8_vec(map: &MappedGguf, name: &str, want: usize) -> Result<Vec<f32>, GpuModelError> {
    let (info, bytes) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    if info.ggml_type != GgmlType::Q8_0 {
        return f32_vec(map, name, want);
    }
    if !want.is_multiple_of(32) || bytes.len() != want / 32 * 34 {
        return Err(unsupported(format!(
            "{name}: {} Q8_0 bytes for {want} elements",
            bytes.len()
        )));
    }
    let mut v = Vec::with_capacity(want);
    for blk in bytes.as_chunks::<34>().0 {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        v.extend(blk[2..].iter().map(|&q| (q as i8) as f32 * d));
    }
    Ok(v)
}

/// Out rows `row0 .. row0 + rows` of a 2-D tensor as an f32 `[rows, k]`
/// plane. F32 / Q8_0 expand on the host as stored; any other type (the UD
/// exports' Q5_K MTP block) goes through the pack's dequant and a row copy.
fn f32_rows(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    row0: usize,
    rows: usize,
    k: usize,
) -> Result<DeviceTensor, GpuModelError> {
    let (info, _) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    let total = dims_of(map, name)?.get(1).copied().unwrap_or(0);
    if row0 + rows > total {
        return Err(unsupported(format!(
            "{name}: rows {row0}..{} of {total}",
            row0 + rows
        )));
    }
    if matches!(info.ggml_type, GgmlType::F32 | GgmlType::Q8_0) {
        let all = f32_or_q8_vec(map, name, total * k)?;
        return super::load::dt(
            exec,
            all[row0 * k..(row0 + rows) * k].to_vec(),
            vec![rows, k],
        )
        .map_err(GpuModelError::from);
    }
    let all = exec
        .upload(map, name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    let mut buf = exec
        .stream
        .alloc_zeros::<f32>(rows * k)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    exec.copy_slice(&all.buf, row0 * k, rows * k, &mut buf)
        .map_err(GpuModelError::from)?;
    Ok(DeviceTensor {
        buf,
        dims: vec![rows, k],
    })
}

/// True when the converter fused this tensor with its neighbours (the newer
/// `qwen4exp` export, Qwen4's GGUFs): `attn_qkv_gate`, `ssm_beta_alpha`,
/// `hc_*_down_inject` stand where the split tensors stood.
fn has(map: &MappedGguf, name: &str) -> bool {
    map.tensor_info(name).is_some()
}

/// A norm the converter stored as `(1+w)` for a kernel that applies the `+1`
/// itself: hand back `w`.
fn f32_dt_m1(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    dims: Vec<usize>,
) -> Result<DeviceTensor, GpuModelError> {
    let n: usize = dims.iter().product();
    let v: Vec<f32> = f32_vec(map, name, n)?
        .into_iter()
        .map(|w| w - 1.0)
        .collect();
    super::load::dt(exec, v, dims).map_err(GpuModelError::from)
}

/// A dense projection `[n (out), k (in)]` on the k-quant / Q8_0 dense
/// streams. GGUF dims are `[k, n]`. A BF16 tensor (the UD exports keep
/// Qwen4's PLE key / value in BF16) stays bf16 on the bf16 lane.
fn dense(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    n: usize,
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    want_dims(map, name, &[k, n])?;
    if map.tensor_info(name).map(|t| t.ggml_type) == Some(GgmlType::Bf16) {
        return Ok(DensePlane::Bf16(bf16_concat(exec, map, &[(name, n)], k)?));
    }
    let w = exec
        .load_quantw(map, name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    Ok(DensePlane::Kq {
        w,
        in_dim: k,
        out_dim: n,
    })
}

/// `dense` over out rows `row0 .. row0 + n` of a fused `[k, total]` tensor.
fn dense_rows(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    row0: usize,
    n: usize,
    k: usize,
    total: usize,
) -> Result<DensePlane, GpuModelError> {
    want_dims(map, name, &[k, total])?;
    let w = exec
        .load_quantw_rows(map, name, row0, n)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    Ok(DensePlane::Kq {
        w,
        in_dim: k,
        out_dim: n,
    })
}

/// Row-concatenated bf16 plane `[sum rows, k]` off BF16 tensors, dims
/// `[k, rows]` in the QuantTensor convention the bf16 lanes read.
fn bf16_concat(
    exec: &GpuExecutor,
    map: &MappedGguf,
    parts: &[(&str, usize)],
    k: usize,
) -> Result<QuantTensor, GpuModelError> {
    let rows: usize = parts.iter().map(|(_, r)| r).sum();
    let mut raw: Vec<u8> = Vec::with_capacity(rows * k * 2);
    for (name, r) in parts {
        let (info, bytes) = map
            .tensor_bytes(name)
            .map_err(|e| unsupported(format!("{name}: {e}")))?;
        if info.ggml_type != GgmlType::Bf16 {
            return Err(unsupported(format!(
                "{name}: type {:?}, want BF16",
                info.ggml_type
            )));
        }
        want_dims(map, name, &[k, *r])?;
        if bytes.len() != r * k * 2 {
            return Err(unsupported(format!(
                "{name}: {} bytes for [{r}, {k}] bf16",
                bytes.len()
            )));
        }
        raw.extend_from_slice(bytes);
    }
    Ok(QuantTensor {
        bytes: exec.to_device_u8(&raw).map_err(GpuModelError::from)?,
        ty: GgmlType::Bf16,
        dims: vec![k, rows],
    })
}

/// One routed-expert plane `[in, out, n_expert]` on the repacked k-quant
/// stream: host-mapped when `[moe_offload]` is on, else in VRAM. i-quant
/// types need the pack's `kquant_iq` marker.
fn kq_seat(
    exec: &GpuExecutor,
    map: &MappedGguf,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    n_expert: usize,
) -> Result<KqSeat, GpuModelError> {
    want_dims(map, name, &[in_dim, out_dim, n_expert])?;
    let (info, _) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    if !exec.has_kquant_moe() {
        return Err(unsupported(
            "kernel pack has no k-quant MoE lanes - rebuild packs/cuda".into(),
        ));
    }
    // Q5_1 / Q8_0 expert planes (UD-Q4_K_XL's routed down) ride the i-quant
    // lanes as flat 32-weight blocks; an all-Q8_0 layer never reaches here
    // (load_layer seats it on the Q8_0 expert kernels), so a Q8_0 plane here
    // is one mixed with k-quant gate/up.
    let flat = matches!(info.ggml_type, GgmlType::Q5_1 | GgmlType::Q8_0);
    if flat && !exec.has_kquant_flat32() {
        return Err(unsupported(format!(
            "{name} is {:?} but the kernel pack does not serve flat 32-weight expert blocks \
             (slot 600) - rebuild packs/cuda",
            info.ggml_type
        )));
    }
    if crate::gpu::kq_is_iq(info.ggml_type) && !exec.has_kquant_iq() {
        return Err(unsupported(format!(
            "{name} is {:?} but the kernel pack has no i-quant seats (slot 539) - rebuild packs/cuda",
            info.ggml_type
        )));
    }
    let seat = if crate::gpu::moe_offload().enabled {
        if info.ggml_type == GgmlType::Q8_0 {
            return Err(unsupported(format!(
                "{name}: a Q8_0 expert plane mixed with k-quant gate/up is not served under \
                 [moe_offload] yet"
            )));
        }
        exec.try_repack_kquant_host_mapped(map, name)
            .map_err(|e| unsupported(format!("{name}: {e}")))?
            .map(KqSeat::Host)
    } else if info.ggml_type == GgmlType::Q8_0 {
        // asked for by name: `try_repack_kquant` keeps Q8_0 on its own lanes
        Some(KqSeat::Dev(
            exec.repack_kquant(map, name)
                .map_err(|e| unsupported(format!("{name}: {e}")))?,
        ))
    } else {
        exec.try_repack_kquant(map, name)
            .map_err(|e| unsupported(format!("{name}: {e}")))?
            .map(KqSeat::Dev)
    };
    seat.ok_or_else(|| {
        unsupported(format!(
            "{name}: type {:?} has no k-quant expert seat (Q8_0 experts are not served on this lane)",
            info.ggml_type
        ))
    })
}

/// One hyper-connection sub-block off `{pfx}_norm/_down/_up[/_inject]`
/// (`blk.N.hc_attn`, `blk.N.hc_ffn`, `output_hc`). The 8-bit `down` plane
/// cannot fold the f32 inject rows, so they stay a separate plane exactly as
/// the safetensors loader's 8-bit class does.
pub(super) fn hc_weights(
    exec: &GpuExecutor,
    map: &MappedGguf,
    c: &Qwen4ExpConfig,
    pfx: &str,
    inject: bool,
) -> Result<HcW, GpuModelError> {
    let hw = c.hc_width();
    let (lr, hc) = (c.hc_lowrank, c.hc_count);
    let fused = format!("{pfx}_down_inject.weight");
    let (down, inject, inject_q8) = if inject && has(map, &fused) {
        // [down (lr rows) | inject (hc rows)] in one tensor; the inject rows
        // become f32 (the mix kernels' form) off the same bytes, and stay a
        // plane of the file's own type for the int8 decode class
        (
            dense_rows(exec, map, &fused, 0, lr, hw, lr + hc)?,
            Some(f32_rows(exec, map, &fused, lr, hc, hw)?),
            Some(dense_rows(exec, map, &fused, lr, hc, hw, lr + hc)?),
        )
    } else {
        (
            dense(exec, map, &format!("{pfx}_down.weight"), lr, hw)?,
            if inject {
                Some(f32_or_q8_dt(
                    exec,
                    map,
                    &format!("{pfx}_inject.weight"),
                    vec![hc, hw],
                )?)
            } else {
                None
            },
            None,
        )
    };
    Ok(HcW {
        // stored (1+w); the group-norm kernel adds the 1
        norm: f32_dt_m1(exec, map, &format!("{pfx}_norm.weight"), vec![hw])?,
        down,
        down4: None,
        chain4: None,
        chain16: None,
        lowrank: lr,
        inject_rows: 0,
        up: dense(exec, map, &format!("{pfx}_up.weight"), hw, lr)?,
        up_hcmix: None,
        down_p42: None,
        up_p42: None,
        inject,
        inject_q8,
    })
}

pub(super) fn load_layer(
    exec: &Arc<GpuExecutor>,
    map: &MappedGguf,
    c: &Qwen4ExpConfig,
    li: usize,
) -> Result<Qwen4ExpLayer, GpuModelError> {
    let p = format!("blk.{li}");
    let h = c.hidden;
    let mixer = match c.blocks[li] {
        Qwen4ExpBlock::Gdn => {
            let hv = c.gdn_v_heads;
            // a || b as one [2*v_heads, hidden] plane (delta_gate_ab's layout);
            // the fused export stores b first, and as Q8_0
            let ba = format!("{p}.ssm_beta_alpha.weight");
            let ab_v = if has(map, &ba) {
                want_dims(map, &ba, &[h, 2 * hv])?;
                let v = f32_or_q8_vec(map, &ba, 2 * hv * h)?;
                let mut ab = v[hv * h..].to_vec();
                ab.extend_from_slice(&v[..hv * h]);
                ab
            } else {
                let mut ab = f32_vec(map, &format!("{p}.ssm_alpha.weight"), hv * h)?;
                ab.extend(f32_vec(map, &format!("{p}.ssm_beta.weight"), hv * h)?);
                ab
            };
            // the converter stores -exp(A_log); the gate kernel wants that,
            // the raw plane is kept for the graph's own use
            let ssm_a = f32_vec(map, &format!("{p}.ssm_a"), hv)?;
            if !ssm_a.iter().all(|&a| a < 0.0) {
                return Err(unsupported(format!(
                    "{p}.ssm_a: expected -exp(A_log) (all negative), got {ssm_a:?}"
                )));
            }
            let a_log: Vec<f32> = ssm_a.iter().map(|&a| (-a).ln()).collect();
            let qkv_gate = format!("{p}.attn_qkv_gate.weight");
            let (qkv, z) = if has(map, &qkv_gate) {
                // [qkv | z] rows in one tensor
                let (r_qkv, r_z) = (c.gdn_qkv_rows(), c.gdn_z_rows());
                (
                    dense_rows(exec, map, &qkv_gate, 0, r_qkv, h, r_qkv + r_z)?,
                    dense_rows(exec, map, &qkv_gate, r_qkv, r_z, h, r_qkv + r_z)?,
                )
            } else {
                (
                    dense(
                        exec,
                        map,
                        &format!("{p}.attn_qkv.weight"),
                        c.gdn_qkv_rows(),
                        h,
                    )?,
                    dense(
                        exec,
                        map,
                        &format!("{p}.attn_gate.weight"),
                        c.gdn_z_rows(),
                        h,
                    )?,
                )
            };
            MixerW::Gdn(GdnW {
                qkv,
                z,
                zqkv: None,
                ab: super::load::dt(exec, ab_v, vec![2 * hv, h])?,
                ab16: None,
                walk: None,
                conv: {
                    want_dims(
                        map,
                        &format!("{p}.ssm_conv1d.weight"),
                        &[c.gdn_conv, c.gdn_qkv_rows()],
                    )?;
                    f32_dt(
                        exec,
                        map,
                        &format!("{p}.ssm_conv1d.weight"),
                        vec![c.gdn_qkv_rows(), c.gdn_conv],
                    )?
                },
                a_log: super::load::dt(exec, a_log, vec![hv])?,
                ssm_a: super::load::dt(exec, ssm_a, vec![hv])?,
                dt_bias: f32_dt(exec, map, &format!("{p}.ssm_dt.bias"), vec![hv])?,
                // the GDN norm is the one norm the converter leaves raw
                norm: f32_dt(
                    exec,
                    map,
                    &format!("{p}.ssm_norm.weight"),
                    vec![c.gdn_v_dim],
                )?,
                out: dense(exec, map, &format!("{p}.ssm_out.weight"), h, c.gdn_z_rows())?,
                // the converter tiles the value heads (see the module doc)
                tiled_heads: true,
            })
        }
        Qwen4ExpBlock::Attention => {
            let kv = c.n_kv_heads * c.head_dim;
            MixerW::Attn(AttnW {
                q: dense(exec, map, &format!("{p}.attn_q.weight"), c.attn_q_rows(), h)?,
                k: dense(exec, map, &format!("{p}.attn_k.weight"), kv, h)?,
                v: dense(exec, map, &format!("{p}.attn_v.weight"), kv, h)?,
                qkv_f: None,
                o: dense(
                    exec,
                    map,
                    &format!("{p}.attn_output.weight"),
                    h,
                    c.attn_o_in(),
                )?,
                // consumed in (1+w) form - the converter's +1 is the fold
                q_norm: f32_dt(
                    exec,
                    map,
                    &format!("{p}.attn_q_norm.weight"),
                    vec![c.head_dim],
                )?,
                k_norm: f32_dt(
                    exec,
                    map,
                    &format!("{p}.attn_k_norm.weight"),
                    vec![c.head_dim],
                )?,
                // the GGUF export splits the indexer into q_proj/k_proj and
                // stores both bf16, so the fused plane is a byte concat that
                // then wears the bf16 class
                idx_qk: DensePlane::Bf16(bf16_concat(
                    exec,
                    map,
                    &[
                        (
                            &format!("{p}.indexer.q_proj.weight"),
                            c.idx_heads * c.idx_head_dim,
                        ),
                        (
                            &format!("{p}.indexer.k_proj.weight"),
                            c.idx_kv_heads * c.idx_head_dim,
                        ),
                    ],
                    h,
                )?),
                // stored (1+w); the pack's indexer norm adds the 1
                idx_q_norm: f32_dt_m1(
                    exec,
                    map,
                    &format!("{p}.indexer.q_norm.weight"),
                    vec![c.idx_head_dim],
                )?,
                idx_k_norm: f32_dt_m1(
                    exec,
                    map,
                    &format!("{p}.indexer.k_norm.weight"),
                    vec![c.idx_head_dim],
                )?,
                s8: None,
            })
        }
    };
    // router [n_expert, hidden] f32 + the shared expert's scalar gate as row
    // n_expert (see the safetensors loader)
    want_dims(map, &format!("{p}.ffn_gate_inp.weight"), &[h, c.n_expert])?;
    let mut router_v = f32_vec(map, &format!("{p}.ffn_gate_inp.weight"), c.n_expert * h)?;
    router_v.extend(f32_vec(map, &format!("{p}.ffn_gate_inp_shexp.weight"), h)?);
    let exp_ty = |part: &str| -> Result<GgmlType, GpuModelError> {
        let name = format!("{p}.ffn_{part}_exps.weight");
        map.tensor_bytes(&name)
            .map(|(info, _)| info.ggml_type)
            .map_err(|e| unsupported(format!("{name}: {e}")))
    };
    let all_q8 = [exp_ty("gate")?, exp_ty("up")?, exp_ty("down")?]
        .iter()
        .all(|t| *t == GgmlType::Q8_0);
    let seats = if all_q8 {
        // the MTP head's block: every expert plane Q8_0 (a mixed Q8_0 /
        // k-quant layer still refuses in kq_seat below)
        let q8 = |part: &str, in_dim: usize, out_dim: usize| {
            let name = format!("{p}.ffn_{part}_exps.weight");
            want_dims(map, &name, &[in_dim, out_dim, c.n_expert])?;
            exec.repack_q8(map, &name)
                .map_err(|e| unsupported(format!("{name}: {e}")))
        };
        ExpertSeats::Q8 {
            gate: q8("gate", h, c.moe_ff)?,
            up: q8("up", h, c.moe_ff)?,
            down: q8("down", c.moe_ff, h)?,
        }
    } else {
        ExpertSeats::Kq {
            gate: kq_seat(
                exec,
                map,
                &format!("{p}.ffn_gate_exps.weight"),
                h,
                c.moe_ff,
                c.n_expert,
            )?,
            up: kq_seat(
                exec,
                map,
                &format!("{p}.ffn_up_exps.weight"),
                h,
                c.moe_ff,
                c.n_expert,
            )?,
            down: kq_seat(
                exec,
                map,
                &format!("{p}.ffn_down_exps.weight"),
                c.moe_ff,
                h,
                c.n_expert,
            )?,
            cache: None,
        }
    };
    let router_b16 = super::load::router_bf16_image(exec, c, &router_v)?;
    let moe = MoeW {
        router: super::load::dt(exec, router_v, vec![c.n_expert + 1, h])?,
        router16: None,
        router_b16,
        router_b8: None,
        seats,
        sh_gate: dense(
            exec,
            map,
            &format!("{p}.ffn_gate_shexp.weight"),
            c.shared_ff,
            h,
        )?,
        sh_gu: None,
        sh_up: dense(
            exec,
            map,
            &format!("{p}.ffn_up_shexp.weight"),
            c.shared_ff,
            h,
        )?,
        sh_down: dense(
            exec,
            map,
            &format!("{p}.ffn_down_shexp.weight"),
            h,
            c.shared_ff,
        )?,
        walk: None,
    };
    Ok(Qwen4ExpLayer {
        attn_hc: hc_weights(exec, map, c, &format!("{p}.hc_attn"), true)?,
        mlp_hc: hc_weights(exec, map, c, &format!("{p}.hc_ffn"), true)?,
        mixer,
        moe,
        ple: None,
    })
}

/// The n-gram table tensor of a GGUF export: `[width, rows]`, one of the
/// 32-wide block types `forward.rs::ple_row_dequant` decodes.
pub(super) const PLE_TABLE: &str = "per_layer_token_embd.weight";

/// The PLE projections + hash constants; the table itself stays in the
/// GGUF mmap (see [`PLE_TABLE`]), `table: None` selects the host gather.
pub(super) fn load_ple(
    exec: &Arc<GpuExecutor>,
    map: &MappedGguf,
    c: &Qwen4ExpConfig,
    li: usize,
    hash: &Qwen4ExpPleHash,
) -> Result<PleW, GpuModelError> {
    let p = format!("blk.{li}");
    let hw = c.hc_width();
    let width = c.ple_embed / c.ple_heads();
    let (info, _) = map
        .tensor_bytes(PLE_TABLE)
        .map_err(|e| unsupported(format!("{PLE_TABLE}: {e}")))?;
    let d: Vec<usize> = info.dims.iter().map(|&x| x as usize).collect();
    if d.len() != 2 || d[0] != width {
        return Err(unsupported(format!(
            "{PLE_TABLE}: dims {d:?}, want [{width}, rows]"
        )));
    }
    if super::forward::ple_row_bytes(info.ggml_type, width).is_none() {
        return Err(unsupported(format!(
            "{PLE_TABLE}: type {:?} has no host row decoder (want IQ4_NL / Q4_0 / Q8_0 / F16 / BF16 / F32)",
            info.ggml_type
        )));
    }
    // the exporter pads the table's row count (to a multiple of 512 in the
    // Unsloth files: 320,001,536 rows for a 320,001,446-row hash space);
    // every hashed row id must land inside the tensor, padding is never read
    let total: i64 = hash.head_vocab_sizes.iter().sum();
    if total > d[1] as i64 {
        return Err(unsupported(format!(
            "{PLE_TABLE}: {} rows but the head vocab sizes sum to {total}",
            d[1]
        )));
    }
    if hash.multipliers.len() != c.ngram_size
        || hash.head_offsets.len() != c.ple_heads()
        || hash.head_vocab_sizes.len() != c.ple_heads()
    {
        return Err(unsupported(format!(
            "ple hash constants: {} multipliers, {} offsets, {} vocab sizes for ngram {} x {} heads",
            hash.multipliers.len(),
            hash.head_offsets.len(),
            hash.head_vocab_sizes.len(),
            c.ngram_size,
            c.ple_heads()
        )));
    }
    Ok(PleW {
        key: dense(exec, map, &format!("{p}.ple_key.weight"), hw, c.hidden)?,
        value: dense(
            exec,
            map,
            &format!("{p}.ple_value.weight"),
            c.hidden,
            c.hidden,
        )?,
        s8: None,
        conv: {
            want_dims(map, &format!("{p}.ple_conv1d.weight"), &[c.ple_conv, hw])?;
            f32_dt(
                exec,
                map,
                &format!("{p}.ple_conv1d.weight"),
                vec![hw, c.ple_conv],
            )?
        },
        // all three stored (1+w); the pack's PLE norms add the 1
        norm_key: f32_dt_m1(exec, map, &format!("{p}.ple_norm_key.weight"), vec![hw])?,
        norm_query: f32_dt_m1(exec, map, &format!("{p}.ple_norm_query.weight"), vec![hw])?,
        norm_conv: f32_dt_m1(exec, map, &format!("{p}.ple_norm_conv.weight"), vec![hw])?,
        table: None,
        table_rows: d[1],
        // the quantized rows carry their own scales
        table_scale: 1.0,
        multipliers: hash.multipliers.clone(),
        head_vocab: hash.head_vocab_sizes.clone(),
        head_offset: hash.head_offsets.clone(),
    })
}

/// `token_embd` on the k-quant gather (Q4_K in the UD exports).
pub(super) fn load_embed(
    exec: &GpuExecutor,
    map: &MappedGguf,
    c: &Qwen4ExpConfig,
) -> Result<Embed, GpuModelError> {
    let name = "token_embd.weight";
    want_dims(map, name, &[c.hidden, c.vocab])?;
    let (info, bytes) = map
        .tensor_bytes(name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    if info.ggml_type == GgmlType::Bf16 {
        return Ok(Embed::Bf16(QuantTensor {
            bytes: exec.to_device_u8(bytes).map_err(GpuModelError::from)?,
            ty: GgmlType::Bf16,
            dims: vec![c.hidden, c.vocab],
        }));
    }
    if info.ggml_type == GgmlType::Q8_0 {
        return Ok(Embed::Q8(QuantTensor {
            bytes: exec.to_device_u8(bytes).map_err(GpuModelError::from)?,
            ty: GgmlType::Q8_0,
            dims: vec![c.hidden, c.vocab],
        }));
    }
    let w: RepackedKQ = exec
        .try_repack_kquant(map, name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?
        .ok_or_else(|| {
            unsupported(format!(
                "{name}: type {:?} has no k-quant gather",
                info.ggml_type
            ))
        })?;
    Ok(Embed::Kq(w))
}

pub(super) fn load_head(
    exec: &GpuExecutor,
    map: &MappedGguf,
    c: &Qwen4ExpConfig,
) -> Result<DensePlane, GpuModelError> {
    dense(exec, map, "output.weight", c.vocab, c.hidden)
}

/// The MTP head off its own GGUF (unsloth's `mtp-*-shared-Q8_0.gguf`, the
/// file ds4 opens through `--mtp-model`): one qwen4exp block at index
/// `n_layer`, the nextn input projections, and the head's own hyper-connection
/// mixer. No `token_embd` / `output` in the file - the head borrows the
/// target's (`qwen4exp.nextn_shared_target_tensors`).
pub(super) struct MtpWeights {
    pub layer: Qwen4ExpLayer,
    /// `nextn.eh_proj` split at load into its two input halves. The plane is
    /// `[fc_embedding ; fc_hidden]` side by side along the INPUT (the
    /// embedding half is columns `[0, hidden)`), Q8_0 blocks are 32 wide and
    /// hidden is a whole number of them, so each row's first hidden/32 blocks
    /// are fc_embedding byte for byte. Split, the hidden half runs over the
    /// four streams as plain rows and the embedding half once per token;
    /// fused, every (token, stream) row would have to be packed `[e | h_s]`
    /// first. Same weights, the f32 sum of the two halves reassociated.
    pub eh_e: DensePlane,
    pub eh_h: DensePlane,
    pub enorm: DeviceTensor,
    /// One rms statistic over the whole 4-stream row - ungrouped, unlike
    /// every hyper-connection norm (ds4 reads it this way)
    pub hnorm: DeviceTensor,
    /// the same weight as raw `w`, for the grouped (per-stream) reading
    pub hnorm_raw: DeviceTensor,
    /// `nextn.hc_head_*`: the final mixer's shape, no inject
    pub head_mix: HcW,
}

pub(super) fn load_mtp(
    exec: &Arc<GpuExecutor>,
    map: &MappedGguf,
    target: &Qwen4ExpConfig,
) -> Result<MtpWeights, GpuModelError> {
    use paddock_models::gguf::Value;
    let g = map.gguf();
    let arch = g.architecture().unwrap_or("");
    if arch != "qwen4exp" {
        return Err(unsupported(format!(
            "MTP head: general.architecture is {arch:?}, not qwen4exp"
        )));
    }
    let num = |k: &str| g.arch_field(k).and_then(Value::as_u64).map(|v| v as usize);
    if num("nextn_predict_layers") != Some(1) {
        return Err(unsupported(format!(
            "MTP head: nextn_predict_layers is {:?}; this lane serves exactly one head",
            num("nextn_predict_layers")
        )));
    }
    // the head writes the target's stream and reads the target's lm_head, so
    // every width it shares with the target has to be the target's
    for (k, want) in [
        ("block_count", target.n_layer + 1),
        ("embedding_length", target.hidden),
        ("hyper_connection.count", target.hc_count),
        ("hyper_connection.low_rank", target.hc_lowrank),
        ("attention.head_count", target.n_heads),
        ("attention.head_count_kv", target.n_kv_heads),
        ("attention.key_length", target.head_dim),
        ("expert_count", target.n_expert),
        ("expert_used_count", target.n_active),
        ("expert_feed_forward_length", target.moe_ff),
    ] {
        if num(k) != Some(want) {
            return Err(unsupported(format!(
                "MTP head: {k} is {:?}, the target has {want}",
                num(k)
            )));
        }
    }
    let li = target.n_layer;
    // The head's block is full attention whatever the file's compress_ratios
    // says at this index (0, which from_gguf would read as a GDN layer).
    let mut c = target.clone();
    c.blocks.push(Qwen4ExpBlock::Attention);
    c.n_layer += 1;
    let layer = load_layer(exec, map, &c, li)?;
    let h = c.hidden;
    let name = format!("blk.{li}.nextn.eh_proj.weight");
    want_dims(map, &name, &[2 * h, h])?;
    let (info, bytes) = map
        .tensor_bytes(&name)
        .map_err(|e| unsupported(format!("{name}: {e}")))?;
    let kq = |w| DensePlane::Kq {
        w,
        in_dim: h,
        out_dim: h,
    };
    let (eh_e, eh_h) = if info.ggml_type == GgmlType::Q8_0 {
        let half_bytes = h / 32 * 34;
        if !h.is_multiple_of(32) || bytes.len() != 2 * half_bytes * h {
            return Err(unsupported(format!(
                "{name}: {} bytes - want Q8_0 [{}, {h}]",
                bytes.len(),
                2 * h
            )));
        }
        let (mut be, mut bh) = (
            Vec::with_capacity(half_bytes * h),
            Vec::with_capacity(half_bytes * h),
        );
        for row in bytes.chunks_exact(2 * half_bytes) {
            be.extend_from_slice(&row[..half_bytes]);
            bh.extend_from_slice(&row[half_bytes..]);
        }
        let plane = |raw: &[u8]| -> Result<DensePlane, GpuModelError> {
            let w = exec
                .repack_q8_blocks(raw, vec![h, h])
                .map_err(GpuModelError::from)?;
            Ok(kq(QuantW::Q8(w)))
        };
        (plane(&be)?, plane(&bh)?)
    } else {
        // a k-quant head (the UD exports quantize the MTP block like the
        // trunk): the two halves are superblock-aligned input bands
        let mut bands = exec
            .repack_kquant_bands(map, &name, 2)
            .map_err(|e| unsupported(format!("{name}: {e}")))?;
        let bh = bands.pop().expect("two bands");
        let be = bands.pop().expect("two bands");
        (kq(QuantW::Kq(be)), kq(QuantW::Kq(bh)))
    };
    Ok(MtpWeights {
        layer,
        eh_e,
        eh_h,
        enorm: f32_dt(exec, map, &format!("blk.{li}.nextn.enorm.weight"), vec![h])?,
        hnorm: f32_dt(
            exec,
            map,
            &format!("blk.{li}.nextn.hnorm.weight"),
            vec![c.hc_width()],
        )?,
        hnorm_raw: f32_dt_m1(
            exec,
            map,
            &format!("blk.{li}.nextn.hnorm.weight"),
            vec![c.hc_width()],
        )?,
        head_mix: hc_weights(exec, map, &c, &format!("blk.{li}.nextn.hc_head"), false)?,
    })
}
