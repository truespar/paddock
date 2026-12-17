//! Checkpoint-dir loader - every residency byte-exact to the file (charter:
//! bf16 parity first). Big GEMM planes keep their bf16 bytes on device;
//! small vectors widen to f32 (exact - bf16 is the top half of f32); routed
//! experts ride `nvf4_moe_upload` with the checkpoint's own nibbles.

use std::sync::Arc;

use crate::gpu::{DeviceTensor, GpuError, GpuExecutor, Nvf4MoePlane, QuantTensor};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::st_load::{
    bf16_bytes, bf16_concat_plane, bf16_to_f16_exact, bf16_to_f16_held, bf16_to_f32, f32_tensor,
    nvf4_expert_stack,
};
use paddock_models::ggml_type::GgmlType;
use paddock_models::qwen4exp::{Qwen4ExpBlock, Qwen4ExpConfig};
use paddock_models::safetensors::{SafetensorsFile, ShardedSafetensors, StDtype};

use super::*;
use super::{DenseClass, DensePlane, dense_class_from_env};

pub(super) fn dt(
    exec: &GpuExecutor,
    v: Vec<f32>,
    dims: Vec<usize>,
) -> Result<DeviceTensor, GpuError> {
    Ok(DeviceTensor {
        buf: exec.to_device(&v)?,
        dims,
    })
}

/// f32 exact widen of a small tensor.
fn f32_dt(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    dims: Vec<usize>,
) -> Result<DeviceTensor, GpuModelError> {
    let n: usize = dims.iter().product();
    dt(exec, f32_tensor(st, name, n)?, dims).map_err(GpuModelError::from)
}

/// Gemma (1+w) fold for the norms the pack's PLAIN-w kernels consume
/// (attention q/k per-head RMSNorm). The checkpoint stores raw `w`, and
/// `rmsnorm_batch` computes `x*inv*w` - so `w+1` on the host is the reference
/// (`examples/q38fn_host_forward.rs` folds the same way before calling the
/// plain-w reference). The hyper-connection and PLE norms do not come through
/// here: their kernel (`q4x_group_norm_1p`) applies the (1+w) FMA itself.
fn f32_dt_1p(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    dims: Vec<usize>,
) -> Result<DeviceTensor, GpuModelError> {
    let n: usize = dims.iter().product();
    let v: Vec<f32> = f32_tensor(st, name, n)?
        .into_iter()
        .map(|w| w + 1.0)
        .collect();
    dt(exec, v, dims).map_err(GpuModelError::from)
}

/// conv1d [rows, 1, k] -> device f32 [rows, k] (squeeze the middle axis).
fn conv_plane(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    rows: usize,
    k: usize,
) -> Result<DeviceTensor, GpuModelError> {
    f32_dt(exec, st, name, vec![rows, k]).map_err(|e| match e {
        GpuModelError::Unsupported(m) => GpuModelError::Unsupported(format!("{m} (conv [r,1,k])")),
        other => other,
    })
}

/// MXFP8 (OCP microscaling) straight off the checkpoint, when the file ships
/// its dense planes that way: `weight` is e4m3 and `weight_scale` is one
/// ue8m0 byte per 32 values along K.
///
/// Detected, never elected. `DenseClass` picks among representations of a
/// bf16 source plane (keep it, narrow it to f16, add a twin, squeeze it to
/// per-row e4m3); MXFP8 is not a representation we choose, it is what the
/// checkpoint holds, and there is no bf16 underneath to fall back to. So this
/// runs before the class election and the election never sees these planes.
///
/// Byte passthrough: `RepackedMxfp4 {data, scale}` is this pair's layout -
/// out-row-major payload, scale plane `[out_dim, in_dim/32]` - which
/// `f8_gemv_at_off` already documents as "data += row_off*in, scale +=
/// row_off*in/32". Nothing is dequantized, requantized or rounded on the way
/// in, so the served weights are the checkpoint's own bits.
fn mxfp8_plane(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    n: usize,
    k: usize,
) -> Option<Result<DensePlane, GpuModelError>> {
    use paddock_models::safetensors::StDtype;
    let (t, wb) = st.bytes(name)?;
    if t.dtype != StDtype::F8E4m3 {
        return None;
    }
    // modelopt names the companion `<tensor>_scale`, i.e. `....weight_scale`
    let scale_name = format!("{name}_scale");
    let (ts, sb) = st.bytes(&scale_name)?;
    // k is the input dim; the scale plane is [out, in/32]
    let want_scale = [n, k / 32];
    if ts.dtype != StDtype::U8 || !k.is_multiple_of(32) || ts.shape != want_scale {
        return Some(Err(GpuModelError::Unsupported(format!(
            "{scale_name}: {:?} {:?} - want u8 {want_scale:?} (MXFP8 block [1, 32])",
            ts.dtype, ts.shape
        ))));
    }
    if wb.len() != n * k || sb.len() != n * k / 32 {
        return Some(Err(GpuModelError::Unsupported(format!(
            "{name}: {} payload / {} scale bytes, want {} / {}",
            wb.len(),
            sb.len(),
            n * k,
            n * k / 32
        ))));
    }
    Some((|| {
        let data = exec.to_device_u8(wb).map_err(GpuModelError::from)?;
        let scale = exec.to_device_u8(sb).map_err(GpuModelError::from)?;
        Ok(DensePlane::Mxf8 {
            plane: crate::gpu::RepackedMxfp4 { data, scale },
            in_dim: k,
            out_dim: n,
        })
    })())
}

/// Whether this plane is MXFP8 in the file. The bf16-only fusions (row
/// concats, the inject fold) have to ask before they reach for the bytes:
/// their whole trick is a byte concatenation, which a payload+scale pair
/// cannot serve.
fn is_mxfp8(st: &ShardedSafetensors, name: &str) -> bool {
    use paddock_models::safetensors::StDtype;
    st.bytes(name)
        .is_some_and(|(t, _)| t.dtype == StDtype::F8E4m3)
        && st.bytes(&format!("{name}_scale")).is_some()
}

/// Load one dense projection in the elected class. bf16 is the parity class
/// and the default; the 8-bit lane is opt-in (see `DenseClass`). A checkpoint
/// that ships MXFP8 dense planes bypasses the election entirely - see
/// [`mxfp8_plane`].
fn dense(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    n: usize,
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    if let Some(r) = mxfp8_plane(exec, st, name, n, k) {
        return r;
    }
    let class = match dense_class_for(name) {
        // a draft head beside a target in B8: what NVFP4 does not image of it
        // is in B8 as the target's is, and streamed as that is
        DenseClass::Nvf4 if dense_class_from_env() == DenseClass::B8 && !nv4_takes(name, n, k) => {
            DenseClass::B8
        }
        class => class,
    };
    match class {
        DenseClass::Bf16 => Ok(DensePlane::Bf16(QuantTensor {
            bytes: exec
                .to_device_u8(bf16_bytes(st, name, n * k)?)
                .map_err(GpuModelError::from)?,
            ty: GgmlType::Bf16,
            dims: vec![k, n],
        })),
        DenseClass::F16 => {
            if !exec.has_f16_gemm() {
                return Err(GpuModelError::Unsupported(
                    "PADDOCK_Q38FN_DENSE=f16 but the pack has no f16_gemm (slot 383)".into(),
                ));
            }
            // bf16 -> f16 is exact for every value inside f16's normal range
            // (bf16 carries 8 mantissa bits, f16 carries 11), and
            // `narrow_to_f16` REFUSES the plane if any weight overflows, so a
            // checkpoint this does not hold for fails at load rather than
            // silently losing its tail.
            let raw = bf16_bytes(st, name, n * k)?;
            Ok(DensePlane::F16 {
                w: exec
                    .f16_to_device(&bf16_to_f16_exact(raw, name)?)
                    .map_err(GpuModelError::from)?,
                in_dim: k,
                out_dim: n,
            })
        }
        DenseClass::Dual => {
            if !exec.has_f16_gemm() {
                return Err(GpuModelError::Unsupported(
                    "PADDOCK_Q38FN_DENSE=dual but the pack has no f16_gemm (slot 383)".into(),
                ));
            }
            dual_plane(exec, bf16_bytes(st, name, n * k)?, name, n, k)
        }
        DenseClass::F8Row => {
            if !exec.has_bf16_to_f8row() {
                return Err(GpuModelError::Unsupported(
                    "PADDOCK_Q38FN_DENSE=f8row but the pack has no bf16_to_f8row".into(),
                ));
            }
            // Straight from the checkpoint's own bf16 - no Q8 hop, which would
            // double-quantize (the edge `bf16_to_f8row` exists to close).
            let raw = bf16_bytes(st, name, n * k)?;
            let plane = exec.bf16_to_f8row(raw, k, n).map_err(GpuModelError::from)?;
            Ok(DensePlane::F8Row {
                plane,
                in_dim: k,
                out_dim: n,
            })
        }
        DenseClass::Nvf4 => {
            if !exec.has_f16_gemm() || !exec.has_nvf4_ckpt() || !exec.has_nvf4_gemv_batch() {
                return Err(GpuModelError::Unsupported(
                    "dense_dtype = \"nvfp4\" but the pack has no f16_gemm (slot 383) or no NVFP4 \
                     GEMV family"
                        .into(),
                ));
            }
            nvf4_plane(exec, bf16_bytes(st, name, n * k)?, name, n, k)
        }
        DenseClass::B8 => {
            let raw = bf16_bytes(st, name, n * k)?;
            let plane = if b8_takes(exec, n, k) {
                let (raw, image) = b8_image(exec, raw, name, n, k)?;
                image_plane(exec, &raw, name, n, k, None, Some(image))
            } else {
                dual_plane(exec, raw, name, n, k)
            };
            // (the output head: what the class has rounded, said where it is
            // all but done)
            if n >= 100_000 {
                b8_said();
            }
            plane
        }
    }
}

/// Whether the planes beside `name` may also seat their bf16 byte concat (the
/// fused `zqkv`, `qkv_f` and `sh_gu` planes): not where the checkpoint holds
/// MXFP8 (a scale plane beside each payload, nothing to concatenate), and not
/// under the NVFP4 class or over a plane the B8 class rounds, where a fused
/// bf16 arm would read the other class's numbers off its own bytes.
fn bf16_concat_ok(exec: &GpuExecutor, st: &ShardedSafetensors, name: &str) -> bool {
    let rounded = match dense_class_for(name) {
        DenseClass::Nvf4 => true,
        DenseClass::B8 => st
            .bytes(name)
            .is_some_and(|(t, _)| matches!(t.shape[..], [n, k] if b8_takes(exec, n, k))),
        _ => false,
    };
    !is_mxfp8(st, name) && !rounded
}

/// The class a plane is seated in: the lane's (`dense_class_from_env`), but
/// under the B8 class the draft head's planes are NVFP4 ([`draft_in_nv4`]).
fn dense_class_for(name: &str) -> DenseClass {
    if name.starts_with("mtp.") && draft_in_nv4() {
        return DenseClass::Nvf4;
    }
    dense_class_from_env()
}

/// Whether the draft head's planes are NVFP4 beside a target in B8: the head
/// only proposes, so it is free to take the fewer bytes. Default on under that
/// class; `PADDOCK_Q4X_B8_DRAFT=8` seats the head in B8 too (the A/B arm).
fn draft_in_nv4() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        dense_class_from_env() == DenseClass::B8
            && paddock_models::dev_var!("PADDOCK_Q4X_B8_DRAFT").as_deref() != Ok("8")
    })
}

/// Refuses a lossy dense class that this device, its pack or the model's
/// shapes would leave unserved, before a plane is read: a load that rounded
/// nothing would serve another class under the asked one's name, and say
/// nothing of it. An NVFP4 image that the decode walks' stream does not take is
/// read by the NVFP4 GEMV family, and the class is gated and measured on GB10
/// (12.1) alone; B8's are read by the stream alone ([`b8_takes`]), so a model
/// none of whose planes that takes is refused.
pub(crate) fn dense_class_served(
    exec: &GpuExecutor,
    c: &Qwen4ExpConfig,
) -> Result<(), GpuModelError> {
    let (major, minor) = exec.compute_capability();
    let why = match dense_class_from_env() {
        DenseClass::Nvf4 if (major, minor) != (12, 1) => format!(
            "this device has compute capability {major}.{minor}, and the class is gated and \
             measured on GB10 (12.1) alone"
        ),
        DenseClass::Nvf4
            if !exec.has_f16_gemm() || !exec.has_nvf4_ckpt() || !exec.has_nvf4_gemv_batch() =>
        {
            "the pack has no f16_gemm (slot 383) or no NVFP4 GEMV family".into()
        }
        // (ahead of the shapes: without the launch no plane is taken, and the
        // device and the widths are not what is wrong)
        DenseClass::B8 if !exec.has_gemm_stream() => {
            "the pack has no launch that reads such planes (slots 1184-1186) until packs/cuda is \
             rebuilt"
                .into()
        }
        DenseClass::B8 if !trunk_planes(c).iter().any(|&(n, k)| b8_takes(exec, n, k)) => format!(
            "it would round none of this model's dense planes on this device (compute capability \
             {major}.{minor}, hidden size {}): their one reader in B8, the decode walks' stream \
             (slots 1184-1186), runs on GB10 (12.1) alone, and there over planes whose input is \
             512, 1024, 2048 or 4096 wide",
            c.hidden
        ),
        _ => return Ok(()),
    };
    Err(dense_class_refused(&why))
}

/// Refuses such a class over a checkpoint that has its dense planes in MXFP8:
/// they are seated as they are ([`mxfp8_plane`]), so nothing of them would be
/// rounded. The first layer's mixer speaks for them.
pub(crate) fn dense_class_rounds(
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
) -> Result<(), GpuModelError> {
    let mixer = match c.blocks.first() {
        Some(Qwen4ExpBlock::Gdn) => "linear_attn.in_proj_qkv",
        _ => "self_attn.q_proj",
    };
    let name = format!("model.language_model.layers.0.{mixer}.weight");
    if dense_class_from_env().images() && is_mxfp8(st, &name) {
        return Err(dense_class_refused(
            "the checkpoint has its dense planes in MXFP8, and they are served as they are",
        ));
    }
    Ok(())
}

fn dense_class_refused(why: &str) -> GpuModelError {
    GpuModelError::Unsupported(format!(
        "dense_dtype = {:?}: {why}; leave it at auto",
        dense_class_from_env().label()
    ))
}

/// A layer's dense planes and the output head, `[out, in]`.
fn trunk_planes(c: &Qwen4ExpConfig) -> [(usize, usize); 9] {
    let h = c.hidden;
    [
        (c.gdn_qkv_rows(), h),
        (c.gdn_z_rows(), h),
        (h, c.gdn_z_rows()),
        (c.attn_q_rows(), h),
        (c.n_kv_heads * c.head_dim, h),
        (h, c.attn_o_in()),
        (c.shared_ff, h),
        (h, c.shared_ff),
        (c.vocab, h),
    ]
}

/// A `[n, k]` bf16 plane with its exact f16 twin (`DenseClass::Dual`).
fn dual_plane(
    exec: &GpuExecutor,
    raw: &[u8],
    name: &str,
    n: usize,
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    let w16 = exec
        .f16_to_device(&bf16_to_f16_exact(raw, name)?)
        .map_err(GpuModelError::from)?;
    Ok(DensePlane::Dual {
        w16: Some(w16),
        w: QuantTensor {
            bytes: exec.to_device_u8(raw).map_err(GpuModelError::from)?,
            ty: GgmlType::Bf16,
            dims: vec![k, n],
        },
        b12: None,
        nv4: None,
        b8: None,
        copy: None,
        in_dim: k,
        out_dim: n,
    })
}

/// Whether `DenseClass::Nvf4` images the `[n, k]` plane `name`: the wide-out
/// planes the decode band's GEMV family reads ([`super::nv4_wants`]) and the
/// narrow ones it names ([`super::nv4_also`]; a K of whole 32s, the image
/// kernels' step) - but no plane whose name holds a part of
/// `PADDOCK_Q4X_NV4_KEEP=<part[,part]>` (default `mtp.`: the draft head
/// keeps its numbers, where the class is the target's too).
fn nv4_takes(name: &str, n: usize, k: usize) -> bool {
    use std::sync::OnceLock;
    static KEEP: OnceLock<Vec<String>> = OnceLock::new();
    let keep = KEEP.get_or_init(|| {
        paddock_models::dev_var!("PADDOCK_Q4X_NV4_KEEP")
            .unwrap_or_else(|_| if draft_in_nv4() { "" } else { "mtp." }.into())
            .split(',')
            .filter(|p| !p.is_empty())
            .map(str::to_owned)
            .collect()
    });
    (super::nv4_wants(k, n) || (super::nv4_also(name) && k.is_multiple_of(32)))
        && !keep.iter().any(|p| name.contains(p.as_str()))
}

/// The NVFP4 triple (`packed`, `scales`, `scale2`) of the `[n, k]` bf16 plane
/// `name` for `DenseClass::Nvf4`: the image built ahead where the images
/// file holds one ([`nv4_image`]), else the load's own rounding
/// (`bf16_to_nvf4`, with its scale search). Says once, at the lm_head (the
/// last plane a load seats), what the class's images cost and what its band
/// reads, as the 12-bit copies say theirs.
fn nv4_triple(
    raw: &[u8],
    name: &str,
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32), GpuModelError> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    static BF16: AtomicUsize = AtomicUsize::new(0);
    static BUILT: AtomicUsize = AtomicUsize::new(0);
    let triple = match nv4_image(name, n, k)? {
        Some(triple) => {
            BUILT.fetch_add(1, Ordering::Relaxed);
            triple
        }
        None => crate::gpu::bf16_to_nvf4(raw, k, true).map_err(|at| {
            GpuModelError::Unsupported(format!("{name}: weight {at} is not finite"))
        })?,
    };
    let planes = N.fetch_add(1, Ordering::Relaxed) + 1;
    let bf = BF16.fetch_add(raw.len(), Ordering::Relaxed) + raw.len();
    if n >= 100_000 {
        let built = BUILT.load(Ordering::Relaxed);
        eprintln!(
            "[nv4] {planes} planes: {:.1} MB bf16 -> {:.1} MB NVFP4 in the decode band (4.5 \
             bits a weight{})",
            bf as f64 / 1e6,
            bf as f64 * 9.0 / 32.0 / 1e6,
            if built > 0 {
                format!("; {built} of them images built ahead")
            } else {
                String::new()
            }
        );
    }
    Ok(triple)
}

/// A `[n, k]` bf16 plane in the NVFP4 class (`DenseClass::Nvf4`). Where the
/// class images it ([`nv4_takes`]) the plane is quantized to NVFP4
/// ([`nv4_triple`]) and seated as a `Dual` over that image: the triple the
/// decode band reads, and the image's exact bf16 and f16 forms for the
/// prompt walks' kernels - no 12-bit copy, which nothing would read. Any
/// other plane is the served class's.
fn nvf4_plane(
    exec: &GpuExecutor,
    raw: &[u8],
    name: &str,
    n: usize,
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    if !nv4_takes(name, n, k) {
        return dual_plane(exec, raw, name, n, k);
    }
    let (packed, scales, scale2) = nv4_triple(raw, name, n, k)?;
    let raw = crate::gpu::nvf4_to_bf16(&packed, &scales, scale2);
    let nv4 = exec
        .nvf4_upload(&packed, &scales, scale2, n, k)
        .map_err(GpuModelError::from)?;
    image_plane(exec, &raw, name, n, k, Some(nv4), None)
}

/// A `Dual` plane over one image: `raw` is the image's numbers in bf16, and
/// its f16 half must be the same numbers, so a weight f16 does not hold
/// refuses the plane by name ([`bf16_to_f16_held`]) rather than round.
#[allow(clippy::too_many_arguments)]
fn image_plane(
    exec: &GpuExecutor,
    raw: &[u8],
    name: &str,
    n: usize,
    k: usize,
    nv4: Option<crate::gpu::Nvf4Plane>,
    b8: Option<crate::gpu::B8Plane>,
) -> Result<DensePlane, GpuModelError> {
    let w16 = exec
        .f16_to_device(&bf16_to_f16_held(raw, name)?)
        .map_err(GpuModelError::from)?;
    Ok(DensePlane::Dual {
        w16: Some(w16),
        w: QuantTensor {
            bytes: exec.to_device_u8(raw).map_err(GpuModelError::from)?,
            ty: GgmlType::Bf16,
            dims: vec![k, n],
        },
        b12: None,
        nv4: nv4.map(Box::new),
        b8: b8.map(Box::new),
        copy: None,
        in_dim: k,
        out_dim: n,
    })
}

/// Whether `DenseClass::B8` images a `[n, k]` plane: where the decode band's
/// stream takes it, the one reader of the format. (A mix's two projections
/// are too narrow for that and have a launch of their own: [`hc_weights`].)
fn b8_takes(exec: &GpuExecutor, n: usize, k: usize) -> bool {
    super::nv4_stream_on() && exec.gemm_stream_takes(k, n)
}

/// The `[n, k]` bf16 plane `name` rounded to B8 (`bf16_to_b8`): its numbers
/// as bf16 bytes, and its image on the device.
fn b8_image(
    exec: &GpuExecutor,
    raw: &[u8],
    name: &str,
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, crate::gpu::B8Plane), GpuModelError> {
    let (codes, exps, scale2) = crate::gpu::bf16_to_b8(raw, k)
        .map_err(|at| GpuModelError::Unsupported(format!("{name}: weight {at} is not finite")))?;
    let image = exec
        .b8_upload(&codes, &exps, scale2, n, k)
        .map_err(GpuModelError::from)?;
    B8_PLANES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    B8_BF16.fetch_add(raw.len(), std::sync::atomic::Ordering::Relaxed);
    Ok((crate::gpu::b8_to_bf16(&codes, &exps, scale2), image))
}

/// The B8 class's images so far, their bf16 bytes and the layers whose router
/// is one of them, for the line [`b8_said`] says.
static B8_PLANES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static B8_BF16: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static B8_ROUTERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Says what the B8 class has rounded so far, at the output head, as the NVFP4
/// class's `[nv4]` line does: what a load in it serves is never implicit.
fn b8_said() {
    use std::sync::atomic::Ordering;
    let bf = B8_BF16.load(Ordering::Relaxed) as f64;
    eprintln!(
        "[b8] {} planes so far, the routers of {} layers among them: {:.1} MB bf16 -> {:.1} MB \
         B8 in the decode band (8.25 bits a weight)",
        B8_PLANES.load(Ordering::Relaxed),
        B8_ROUTERS.load(Ordering::Relaxed),
        bf / 1e6,
        bf * 33.0 / 64.0 / 1e6
    );
}

/// `PADDOCK_Q4X_NV4_IMAGES=<file.safetensors>`: NVFP4 images of dense planes
/// built ahead of the load - a quantizer that had the planes' activations
/// (GPTQ over a sample of prompts) rounds better than the load's own
/// nearest-with-scale-search can. A plane `name` is there as
/// `<name>.nv4` (`[n, k/2]` u8, modelopt's nibble order), `<name>.nv4_scale`
/// (`[n, k/16]` u8, e4m3) and `<name>.nv4_scale2` (one f32, a power of two:
/// the image must be exact in bf16); a plane the file does not hold is
/// quantized here. A triple of another geometry, a scale byte that is
/// negative or no number (e4m3's sign bit, or 0x7f; a zero scales a block of
/// zeros), a plane scale that is no power of two, or a file that does not open
/// is refused.
fn nv4_image(
    name: &str,
    n: usize,
    k: usize,
) -> Result<Option<(Vec<u8>, Vec<u8>, f32)>, GpuModelError> {
    let Some(file) = nv4_file()? else {
        return Ok(None);
    };
    let Some((_, packed)) = file.bytes(&format!("{name}.nv4")) else {
        return Ok(None);
    };
    let bad = |what: &str| GpuModelError::Unsupported(format!("{name}: its NVFP4 image {what}"));
    let (_, scales) = file
        .bytes(&format!("{name}.nv4_scale"))
        .ok_or_else(|| bad("has no .nv4_scale"))?;
    let (_, s2) = file
        .bytes(&format!("{name}.nv4_scale2"))
        .ok_or_else(|| bad("has no .nv4_scale2"))?;
    if packed.len() != n * k / 2 || scales.len() != n * k / 16 || s2.len() != 4 {
        return Err(bad(&format!(
            "is {} + {} + {} bytes, not a [{n}, {k}] plane's",
            packed.len(),
            scales.len(),
            s2.len()
        )));
    }
    let scale2 = f32::from_le_bytes([s2[0], s2[1], s2[2], s2[3]]);
    if !(scale2.is_normal() && scale2 > 0.0 && scale2.to_bits() & 0x007f_ffff == 0) {
        return Err(bad(&format!(
            "has the plane scale {scale2}, not a power of two"
        )));
    }
    if let Some(at) = scales.iter().position(|&b| b >= 0x7F) {
        return Err(bad(&format!(
            "has the scale byte {:#04x} at {at}",
            scales[at]
        )));
    }
    Ok(Some((packed.to_vec(), scales.to_vec(), scale2)))
}

/// The images file `PADDOCK_Q4X_NV4_IMAGES` names, opened once. One that does
/// not open fails the load: rounding every plane here instead would measure
/// other images than the ones named.
fn nv4_file() -> Result<Option<&'static SafetensorsFile>, GpuModelError> {
    use std::sync::OnceLock;
    static FILE: OnceLock<Result<Option<SafetensorsFile>, String>> = OnceLock::new();
    FILE.get_or_init(|| {
        let Ok(path) = paddock_models::dev_var!("PADDOCK_Q4X_NV4_IMAGES") else {
            return Ok(None);
        };
        SafetensorsFile::open(std::path::Path::new(&path))
            .map(Some)
            .map_err(|e| format!("PADDOCK_Q4X_NV4_IMAGES={path}: {e}"))
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(|e| GpuModelError::Unsupported(e.clone()))
}

/// What the 12-bit copies, and the output head's in two bits, leave free for
/// what a load takes after them: the picture tower with its workspace (2 GiB),
/// and the captured decode graphs.
const B12_SPARE: u64 = 4 << 30;

/// Gives `planes` the 12-bit copies the verify's multi-row GEMV reads
/// ([`super::b12_wants`]), or none of them where memory is short. A copy saves
/// time and nothing else, so it is made from what the KV pool left: ahead of
/// the pool it would refuse a window that the weights and the KV fit in. One
/// line on stderr says what the copies hold, or why there are none.
pub(super) fn seat_b12<'a>(exec: &GpuExecutor, planes: impl Iterator<Item = &'a mut DensePlane>) {
    let want: Vec<_> = planes
        .filter_map(|p| match p {
            DensePlane::Dual {
                w,
                b12,
                nv4: None,
                b8: None,
                ..
            } => Some((&*w, b12)),
            _ => None,
        })
        .filter(|(w, _)| super::b12_wants(exec, w.dims[0], w.dims[1]))
        .collect();
    if want.is_empty() {
        return;
    }
    if !exec.has_b12() {
        tracing::warn!(
            "qwen4exp: the kernel pack has no 12-bit packer and GEMV (slots 1173 and 1174): the \
             verify's walks read the bf16 planes"
        );
        return;
    }
    let mb = |bytes: u64| bytes as f64 / 1e6;
    // (the copies come to about three quarters of the planes' own bytes)
    let need = want.iter().map(|(w, _)| w.bytes.len() as u64).sum::<u64>() + B12_SPARE;
    let left = exec.vram_headroom().unwrap_or(0);
    if left < need {
        eprintln!(
            "[b12] no 12-bit copies of the dense planes: {:.1} MB of memory left, {:.1} wanted",
            mb(left),
            mb(need)
        );
        return;
    }
    let (mut n, mut held, mut raw, mut tiles) = (0u32, 0usize, 0usize, 0usize);
    for (w, b12) in want {
        match exec.b12_pack(w) {
            Ok(Some(p)) => {
                n += 1;
                held += p.bytes();
                raw += p.raw_tiles;
                tiles += p.in_dim * p.out_dim / 64;
                *b12 = Some(Box::new(p));
            }
            Ok(None) => {}
            Err(e) => {
                tracing::warn!("qwen4exp: {e}: the planes without a 12-bit copy are read in bf16");
                break;
            }
        }
    }
    let of = tiles.max(1) as f64;
    eprintln!(
        "[b12] {n} planes: {:.1} MB bf16 -> +{:.1} MB 12-bit ({:.2} bits a weight), {raw} of \
         {tiles} tiles raw ({:.2} %)",
        mb(128 * tiles as u64),
        mb(held as u64),
        held as f64 / 8.0 / of,
        100.0 * raw as f64 / of
    );
}

/// The lm_head rides the same class election as every other dense plane -
/// it is 1.27 GB of the per-token traffic on its own.
pub(crate) fn dense_head(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    n: usize,
    k: usize,
) -> Result<DensePlane, GpuModelError> {
    dense(exec, st, name, n, k)
}

/// Gives `head`, the output head `name`, its copy in two bits a weight
/// ([`crate::gpu::HeadCopy`]) in the classes whose decode band streams the
/// head: what a round that samples its rows finds their best tokens by, in
/// place of their logits. It saves time and nothing else, so it is made from
/// what the KV pool left, as the 12-bit copies are ([`seat_b12`]).
/// `PADDOCK_Q4X_HEAD_PICK=0` leaves it out (a development build's switch).
pub(super) fn seat_head_copy(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    name: &str,
    head: &mut DensePlane,
) {
    let DensePlane::Dual {
        nv4,
        b8,
        copy,
        in_dim,
        out_dim,
        ..
    } = head
    else {
        return;
    };
    let (k, n) = (*in_dim, *out_dim);
    let pin = paddock_models::dev_var!("PADDOCK_Q4X_HEAD_PICK").ok();
    if (nv4.is_none() && b8.is_none()) || matches!(pin.as_deref(), Some("0") | Some("off")) {
        return;
    }
    if !exec.head_pick_takes(k, n) {
        // (another board, or a head of another width, is an election, not a loss)
        if exec.compute_capability() == (12, 1) && !exec.has_head_pick() {
            tracing::warn!(
                "qwen4exp: the kernel pack has no reads of the output head's best tokens (slots \
                 1196 and 1197): rounds that sample their rows make its logits"
            );
        }
        return;
    }
    let mb = |bytes: u64| bytes as f64 / 1e6;
    let need = crate::gpu::head_copy_bytes(k, n) as u64 + B12_SPARE;
    let left = exec.vram_headroom().unwrap_or(0);
    if left < need {
        eprintln!(
            "[q4x-head] {name}: no copy in two bits: {:.1} MB of memory left, {:.1} wanted",
            mb(left),
            mb(need)
        );
        return;
    }
    let t0 = std::time::Instant::now();
    let made = bf16_bytes(st, name, n * k).and_then(|raw| {
        crate::gpu::bf16_to_head_copy(raw, k)
            .map(|image| Ok(exec.head_copy_upload(&image, k, n)?))
            .transpose()
    });
    let why = match made {
        Ok(Some(c)) => {
            eprintln!(
                "[q4x-head] {name}: a copy in two bits, {:.1} MB, finds a row's best tokens ({} \
                 ms)",
                mb(c.bytes() as u64),
                t0.elapsed().as_millis()
            );
            *copy = Some(Box::new(c));
            return;
        }
        // (the device had taken the shape: this head is the odd one)
        Ok(None) => "a weight that is not finite, or a shape that is not whole tasks of whole \
                     units"
            .to_string(),
        Err(e) => e.to_string(),
    };
    tracing::warn!(
        "qwen4exp: no copy in two bits of the output head {name} ({why}): rounds that sample \
         their rows make its logits"
    );
}

pub(crate) fn hc_weights(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    pfx: &str,
    inject: bool,
) -> Result<HcW, GpuModelError> {
    let hw = c.hc_width();
    let (lr, hc) = (c.hc_lowrank, c.hc_count);
    let down_name = format!("{pfx}.input_mix_weight_down.weight");
    let inj_name = format!("{pfx}.block_inject_weight.weight");
    // Fold the inject rows onto the down plane when we may: both projections
    // read the same normalized state, so this turns two launches into one at
    // batch 1 (and two ROW-SEGMENT reads of one residency above it). Refused
    // when the dense class is 8-bit - appending f32 inject weights to a
    // quantized plane would quantize them, a numerics change a launch fold is
    // not entitled to make - and when the checkpoint does not store the
    // inject as bf16, since the concatenation is a BYTE concatenation.
    let inj_is_bf16 = st
        .bytes(&inj_name)
        .map(|(t, _)| t.dtype == StDtype::Bf16)
        .unwrap_or(false);
    let fold = inject
        // (the NVFP4 and B8 classes seat the inject rows as the served class
        // does)
        && matches!(
            dense_class_for(&inj_name),
            DenseClass::Bf16 | DenseClass::Dual | DenseClass::Nvf4 | DenseClass::B8
        )
        && inj_is_bf16;
    // one-shot witness: the unfolded path costs 1.24 ms/tick at c8 (two
    // pd_matvec_f32_batch launches, 18.7 us + 7.3 us, for an 82 KB plane),
    // so which branch this takes is worth knowing at a glance.
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[hc-fold] fold={fold} inject={inject} inj_is_bf16={inj_is_bf16}                  class={:?} inj_name={inj_name}",
                dense_class_from_env()
            );
        }
    }
    let norm = f32_dt(exec, st, &format!("{pfx}.hc_norm.weight"), vec![hw])?;
    // The B8 class rounds a mix's two projections where its decode walks'
    // launch reads the format (`HcW::chain4`): the planes hold the rounded
    // numbers for every other kernel, and the images are gone once the chain
    // has them in its own order.
    let b8 = dense_class_for(&down_name) == DenseClass::B8 && exec.hc_chain_takes(hc_shape(c), 8);
    let mix_plane = |name: &str, n: usize, k: usize| {
        if !b8 {
            return dense(exec, st, name, n, k).map(|p| (p, None));
        }
        let (raw, image) = b8_image(exec, bf16_bytes(st, name, n * k)?, name, n, k)?;
        image_plane(exec, &raw, name, n, k, None, None).map(|p| (p, Some(image)))
    };
    let (up, up8) = mix_plane(&format!("{pfx}.input_mix_weight_up.weight"), hw, lr)?;
    // Permuted twin for the FUSED mix epilogue (slots 530-531). Built once at
    // load; declines to None when the pack lacks the slots or the shape does
    // not qualify, and the forward keeps the two-launch path in that case.
    // the Dual class keeps its bf16 half, so the fused mix epilogue survives
    let up_hcmix = match &up {
        DensePlane::Bf16(w) | DensePlane::Dual { w, .. } => exec
            .bf16_hcmix_permute(w, hw / hc, hc)
            .map_err(GpuModelError::from)?,
        _ => None,
    };
    if fold {
        let down_raw = bf16_bytes(st, &down_name, lr * hw)?;
        // the NVFP4 class images the low-rank rows: the decode band reads the
        // image (`HcW::down4`), the folded plane holds its numbers for every
        // other kernel, and the inject rows stay the checkpoint's
        let (mut raw, down4, down8) =
            if dense_class_for(&down_name) == DenseClass::Nvf4 && nv4_takes(&down_name, lr, hw) {
                let (packed, scales, scale2) = nv4_triple(down_raw, &down_name, lr, hw)?;
                let image = exec
                    .nvf4_upload(&packed, &scales, scale2, lr, hw)
                    .map_err(GpuModelError::from)?;
                (
                    crate::gpu::nvf4_to_bf16(&packed, &scales, scale2),
                    Some(Box::new(image)),
                    None,
                )
            } else if b8 {
                let (raw, image) = b8_image(exec, down_raw, &down_name, lr, hw)?;
                (raw, None, Some(image))
            } else {
                (down_raw.to_vec(), None, None)
            };
        raw.extend_from_slice(bf16_bytes(st, &inj_name, hc * hw)?);
        let plane = QuantTensor {
            bytes: exec.to_device_u8(&raw).map_err(GpuModelError::from)?,
            ty: GgmlType::Bf16,
            dims: vec![hw, lr + hc],
        };
        let inject = bf16_bytes(st, &inj_name, hc * hw)?;
        let images = match (&down8, &up8) {
            (Some(down), Some(up)) => Some((down.words(), up.words())),
            _ => nv4_words(down4.as_deref()).zip(nv4_words(up.nv4())),
        };
        let chain4 = hc_chain4(exec, c, images, Some((inject, &inj_name)), &norm)?;
        // the folded rows again for the prompt walks' one launch
        let chain16 = match &up {
            DensePlane::Dual { w16: Some(w16), .. } if exec.f16_hc_chain_takes(hc_shape(c)) => {
                let norm_w = f32_tensor(st, &format!("{pfx}.hc_norm.weight"), hw)?;
                let mix = exec
                    .f16_hc_mix(&bf16_to_f32(&raw), w16, &norm_w, hc_shape(c))
                    .map_err(GpuModelError::from)?;
                if mix.is_none() {
                    tracing::warn!(
                        "qwen4exp: {pfx}: no planes for the mix in one launch (a folded weight \
                         is not finite in f16, or the pack declined the up's row order): prompt \
                         walks keep this mix's passes"
                    );
                }
                mix
            }
            _ => None,
        };
        // the folded hc down plane is a byte concatenation, so it is bf16-only;
        // under Dual it keeps the bf16 half and simply never takes the f16
        // twin (it is a 2-segment store, which has no f16 entry anyway)
        // LOW-M ISLAND (slots 571/572), folded lane only: the inject rows
        // must live in the same plane so the island can read them as their
        // own aligned gemm window.
        // the down-only arm needs down_p42 too, so build when either is armed
        let (down_p42, up_p42) = if super::hc_island_on() || super::hc_down_p42_on() {
            build_hc_island(exec, &plane, &up, lr, hc, hw)?
        } else {
            (None, None)
        };
        return Ok(HcW {
            norm,
            down: DensePlane::Bf16(plane),
            down4,
            lowrank: lr,
            inject_rows: hc,
            up,
            up_hcmix,
            down_p42,
            up_p42,
            inject: None,
            inject_q8: None,
            chain4,
            chain16,
        });
    }
    let inject = inject
        .then(|| f32_dt(exec, st, &inj_name, vec![hc, hw]))
        .transpose()?;
    let (down, down8) = mix_plane(&down_name, lr, hw)?;
    let images = match (&down8, &up8) {
        // (an unfolded block mix reads its inject rows by themselves)
        _ if inject.is_some() => None,
        (Some(down), Some(up)) => Some((down.words(), up.words())),
        _ => nv4_words(down.nv4()).zip(nv4_words(up.nv4())),
    };
    let chain4 = hc_chain4(exec, c, images, None, &norm)?;
    Ok(HcW {
        norm,
        down,
        down4: None,
        lowrank: lr,
        inject_rows: 0,
        up,
        up_hcmix,
        // island needs the folded inject rows; unfolded lanes keep the chain
        down_p42: None,
        up_p42: None,
        inject,
        inject_q8: None,
        chain4,
        chain16: None,
    })
}

fn nv4_words(p: Option<&crate::gpu::Nvf4Plane>) -> Option<crate::gpu::PlaneWords<'_>> {
    p.and_then(|p| p.words())
}

/// A mix's planes for the decode walk's one launch (`HcW::chain4`): its down's
/// and its up's images, its inject rows (bf16 bytes and their name; `None` for
/// a mixer that injects nothing) and its norm weight. `None` where there are
/// no images or the device does not elect the launch. The launch reads the
/// inject rows in f16: one past f16's range refuses the load by name, as the
/// class's planes do.
fn hc_chain4(
    exec: &GpuExecutor,
    c: &Qwen4ExpConfig,
    images: Option<(crate::gpu::PlaneWords<'_>, crate::gpu::PlaneWords<'_>)>,
    inject: Option<(&[u8], &str)>,
    norm: &DeviceTensor,
) -> Result<Option<crate::gpu::Nvf4HcMix>, GpuModelError> {
    let Some((down, up)) = images else {
        return Ok(None);
    };
    let inject = match inject {
        Some((raw, name)) => {
            let rows = bf16_to_f16_exact(raw, name)?;
            Some(exec.f16_to_device(&rows).map_err(GpuModelError::from)?)
        }
        None => None,
    };
    let mix = exec.nvf4_hc_chain_pack(down, inject.as_ref(), up, &norm.buf, hc_shape(c))?;
    // the launch reads `inject`, which goes away here
    exec.synchronize()?;
    Ok(mix)
}

fn moe_plane(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    pfx: &str,
    role: &str,
    rows: usize,
    in_dim: usize,
) -> Result<Nvf4MoePlane, GpuModelError> {
    nvf4_expert_stack(
        exec,
        st,
        |e| format!("{pfx}.mlp.experts.{e}.{role}"),
        c.n_expert,
        rows,
        in_dim,
    )
}

/// A layer's W4A4 activation calibration (see [`super::Nvf4MoeCal`]), from
/// every expert's ModelOpt `input_scale`; None when any is missing - a W4A16
/// export, which then serves W4A16 at every width (`moe_pass`).
fn moe_cal(
    exec: &GpuExecutor,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    pfx: &str,
) -> Result<Option<Box<super::Nvf4MoeCal>>, GpuModelError> {
    let scalar = |name: String| -> Option<f32> {
        let (t, b) = st.bytes(&name)?;
        (t.dtype == StDtype::F32 && b.len() == 4)
            .then(|| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .filter(|v| *v > 0.0 && v.is_finite())
    };
    let mut in_max = 0.0f32;
    let (mut gs2, mut us2, mut ds2, mut mid) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for e in 0..c.n_expert {
        let x = format!("{pfx}.mlp.experts.{e}");
        let (Some(gi), Some(ui), Some(di)) = (
            scalar(format!("{x}.gate_proj.input_scale")),
            scalar(format!("{x}.up_proj.input_scale")),
            scalar(format!("{x}.down_proj.input_scale")),
        ) else {
            return Ok(None);
        };
        let s2 = |role: &str| {
            paddock_models::modelopt::nvfp4_view(st, &format!("{x}.{role}")).map(|v| v.scale2)
        };
        let (Ok(g2), Ok(u2), Ok(d2)) = (s2("gate_proj"), s2("up_proj"), s2("down_proj")) else {
            return Ok(None);
        };
        in_max = in_max.max(gi).max(ui);
        gs2.push(g2);
        us2.push(u2);
        ds2.push(d2 * di);
        mid.push(1.0 / di);
    }
    let up =
        |v: &[f32]| -> Result<_, GpuModelError> { exec.to_device(v).map_err(GpuModelError::from) };
    let fold = |v: Vec<f32>| -> Vec<f32> { v.iter().map(|s| s * in_max).collect() };
    Ok(Some(Box::new(super::Nvf4MoeCal {
        gs_in: 1.0 / in_max,
        gs_mid: up(&mid)?,
        gate_s2: up(&fold(gs2))?,
        up_s2: up(&fold(us2))?,
        down_s2: up(&ds2)?,
    })))
}

/// bf16 twin of a host f32 plane for the TGV lane (slot 547): built only
/// when the lane is armed, uploaded as raw bf16 bytes (the TGV wrapper
/// takes CudaSlice<u8>, mirroring QuantTensor::bytes).
/// bf16 twin with the ROW COUNT padded up to `align` (zero rows). The
/// vendored low-M dense GEMM carries the output width in its MMA-M tile, so a
/// 513-row router has to reach 576 before it can run at all; the padding rows
/// are zeros and the consumers read the real rows by stride.
/// Build the LOW-M HC island's two planes (slots 571/572):
///   down_p42 = `down` ([lr+hc, hw] bf16) padded to a multiple of 64 rows, so
///              the inject block at rows [lr, lr+hc) can be read as its own
///              gemm window (the gemm carries N in its MMA-M tile).
///   up_p42   = `up` ([hw, lr] bf16) in the GATE epilogue's row order - branch
///              s of hidden d at row d*hc+s - padded to kpad columns.
fn build_hc_island(
    exec: &GpuExecutor,
    down: &QuantTensor,
    up: &DensePlane,
    lr: usize,
    hc: usize,
    hw: usize,
) -> Result<
    (
        Option<cudarc::driver::CudaSlice<u8>>,
        Option<cudarc::driver::CudaSlice<u8>>,
    ),
    GpuModelError,
> {
    let Some(upq) = super::plane_bytes(up) else {
        return Ok((None, None));
    };
    let kpad = lr.div_ceil(128) * 128;
    let rows_dst = (lr + hc).div_ceil(64) * 64;
    let mut dp = exec
        .alloc_u8(rows_dst * hw * 2)
        .map_err(GpuModelError::from)?;
    exec.bf16_pad_rows(&down.bytes, &mut dp, lr + hc, rows_dst, hw)
        .map_err(GpuModelError::from)?;
    let mut upp = exec.alloc_u8(hw * kpad * 2).map_err(GpuModelError::from)?;
    exec.bf16_hc_perm_pad(&upq.bytes, &mut upp, hw / hc, hc, lr, kpad)
        .map_err(GpuModelError::from)?;
    // one-shot self-check of both prep kernels: the island's kernels verify
    // clean on synthetic data, so a divergence in the walk points here.
    if super::dense_witness_on() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            let bf = |b: &[u8], i: usize| {
                half::bf16::from_bits(u16::from_le_bytes([b[i * 2], b[i * 2 + 1]])).to_f32()
            };
            let src_d = exec
                .to_host_u8_len(&down.bytes, 16)
                .map_err(GpuModelError::from)?;
            let got_d = exec.to_host_u8_len(&dp, 16).map_err(GpuModelError::from)?;
            // inject row lr must land at row lr of the padded plane
            let si = exec
                .to_host_u8_len(&down.bytes, (lr * hw + 4) * 2)
                .map_err(GpuModelError::from)?;
            let gi = exec
                .to_host_u8_len(&dp, (lr * hw + 4) * 2)
                .map_err(GpuModelError::from)?;
            // up: dst row d*hc+s col j == src row s*hidden+d col j
            let (hs, d, sbr, j) = (hw / hc, 3usize, 2usize, 5usize);
            let su = exec
                .to_host_u8_len(&upq.bytes, ((sbr * hs + d) * lr + j + 1) * 2)
                .map_err(GpuModelError::from)?;
            let gu = exec
                .to_host_u8_len(&upp, ((d * hc + sbr) * kpad + j + 1) * 2)
                .map_err(GpuModelError::from)?;
            eprintln!(
                "[hc-island] down[0]={:.5}/{:.5} inject[lr]={:.5}/{:.5} up[{}]={:.5}/{:.5} \
                 (src/built)",
                bf(&src_d, 0),
                bf(&got_d, 0),
                bf(&si, lr * hw),
                bf(&gi, lr * hw),
                d * hc + sbr,
                bf(&su, (sbr * hs + d) * lr + j),
                bf(&gu, (d * hc + sbr) * kpad + j),
            );
        }
    }
    Ok((Some(dp), Some(upp)))
}

/// Load one decoder layer (everything except the PLE table - see `load_ple`).
pub fn load_layer(
    exec: &Arc<GpuExecutor>,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    li: usize,
) -> Result<Qwen4ExpLayer, GpuModelError> {
    load_layer_named(
        exec,
        st,
        c,
        &format!("model.language_model.layers.{li}"),
        c.blocks[li],
    )
}

/// One routed-expert plane of a 128x128 BLOCK-SCALED FP8 checkpoint, as the
/// Q8_0 block stream (`[f16 scale | 32 int8]`) that `repack_q8_blocks` takes.
///
/// LAYOUT. The checkpoint stores each expert separately as `[out, in]` e4m3
/// with a BF16 `weight_scale_inv` of `[out/128, in/128]`, and dequant is
/// `fp8 * scale_inv` (the name is the inverse of the quantize divisor;
/// verified against this checkpoint - multiply gives trained-weight range,
/// divide gives 1e6). GGUF expert planes are `[in, out, n_expert]` walked as a
/// flat stream of `(e * out + o)` rows, and a safetensors expert's row `o` is
/// already `in` contiguous values, so concatenating experts in order is that
/// stream. A 32-element Q8_0 block never straddles a 128-column scale block
/// (128 is a multiple of 32), so every block carries exactly one FP8 scale.
///
/// Why a transcode, and what the SOTA target is. The pack has no MoE GEMM for
/// this format: `f8bs_*` is e4m3 activations over MXFP4 weights and `f8row_*`
/// is FP8 with PER-ROW scales, neither of which is 128x128-block-scaled FP8
/// weights. Serving these experts natively means a new kernel. That is the
/// SOTA answer and it is the follow-up; it is not what this head needs first,
/// because this head is a drafter - the verify walks every drafted row through
/// the full-precision target and judges it, so the head's numerics move the
/// acceptance rate and can never move the emitted text (see the module note on
/// `base`, same argument). The Q8_0 expert seat this feeds is the one the GGUF
/// MTP head already rides (`ExpertSeats::Q8`), measured at 74% acceptance on
/// this family, so it is a proven seat rather than an untested shortcut.
/// Re-measure acceptance on this lane; if it lands materially under the GGUF
/// head's, the native-format kernel is what buys it back.
/// One FP8 expert's `weight_scale_inv` as f32 (NVIDIA's export ships BF16
/// scales, Qwen's own FP8 release F32).
fn f8bs_scale(st: &ShardedSafetensors, sn: &str) -> Result<Vec<f32>, GpuModelError> {
    let bad = |what: &str| GpuModelError::Unsupported(format!("{sn}: {what}"));
    let (stt, sb) = st.bytes(sn).ok_or_else(|| bad("missing"))?;
    Ok(match stt.dtype {
        StDtype::Bf16 => crate::gpu_model::st_load::bf16_to_f32(sb),
        StDtype::F32 => sb
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        other => return Err(bad(&format!("{other:?}, want Bf16 or F32"))),
    })
}

/// One routed-expert plane set of a 128x128 block-scaled FP8 checkpoint, as
/// it ships: every expert's `[rows, in]` e4m3 bytes and its `[rows/128,
/// in/128]` scales, concatenated in expert order (the `F8gPlane` layout).
fn f8bs_experts_raw(
    st: &ShardedSafetensors,
    pfx: &str,
    role: &str,
    n_expert: usize,
    rows: usize,
    in_dim: usize,
) -> Result<(Vec<u8>, Vec<f32>), GpuModelError> {
    let sc_n = rows.div_ceil(128) * in_dim.div_ceil(128);
    let mut data = Vec::with_capacity(n_expert * rows * in_dim);
    let mut scale = Vec::with_capacity(n_expert * sc_n);
    for e in 0..n_expert {
        let wn = format!("{pfx}.mlp.experts.{e}.{role}.weight");
        let bad = |what: &str| GpuModelError::Unsupported(format!("{wn}: {what}"));
        let (wt, wb) = st.bytes(&wn).ok_or_else(|| bad("missing"))?;
        if wt.dtype != StDtype::F8E4m3 || wt.shape != [rows, in_dim] {
            return Err(bad(&format!(
                "want F8E4m3 [{rows}, {in_dim}], got {:?} {:?}",
                wt.dtype, wt.shape
            )));
        }
        let sc = f8bs_scale(st, &format!("{wn}_scale_inv"))?;
        if sc.len() != sc_n {
            return Err(bad(&format!(
                "scale_inv has {} entries, want {sc_n}",
                sc.len()
            )));
        }
        data.extend_from_slice(wb);
        scale.extend(sc);
    }
    Ok((data, scale))
}

/// A layer's fused BF16 expert tensors - `{pfx}.mlp.experts.gate_up_proj`
/// [E, 2ff, H] (gate rows, then up) and `down_proj` [E, H, ff] - when the
/// checkpoint ships its experts that way.
fn bf16_fused_experts<'a>(st: &'a ShardedSafetensors, pfx: &str) -> Option<(&'a [u8], &'a [u8])> {
    let gu = st.bytes(&format!("{pfx}.mlp.experts.gate_up_proj"))?;
    let dn = st.bytes(&format!("{pfx}.mlp.experts.down_proj"))?;
    (gu.0.dtype == StDtype::Bf16 && dn.0.dtype == StDtype::Bf16).then_some((gu.1, dn.1))
}

/// BF16 rows [E][rows][in_dim] to Q8_0 blocks in the same order (d = amax /
/// 127, qs = round(x / d) - ggml's quantize). `split`: emit rows [0, split)
/// and [split, rows) of each expert as two planes (gate | up).
fn bf16_fused_to_q8(
    raw: &[u8],
    n_expert: usize,
    rows: usize,
    in_dim: usize,
    split: Option<usize>,
) -> Result<(Vec<u8>, Option<Vec<u8>>), GpuModelError> {
    const QK: usize = 32;
    if !in_dim.is_multiple_of(QK) || raw.len() != n_expert * rows * in_dim * 2 {
        return Err(GpuModelError::Unsupported(format!(
            "fused bf16 experts: {} bytes, want [{n_expert}, {rows}, {in_dim}] (in_dim % 32)",
            raw.len()
        )));
    }
    let row_q8 = |e: usize, o: usize, out: &mut Vec<u8>| {
        let base = (e * rows + o) * in_dim * 2;
        for b in 0..in_dim / QK {
            let mut v = [0f32; QK];
            let mut amax = 0f32;
            for (j, v) in v.iter_mut().enumerate() {
                let i = base + (b * QK + j) * 2;
                *v = half::bf16::from_le_bytes([raw[i], raw[i + 1]]).to_f32();
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            for v in v {
                out.push(((v * inv).round().clamp(-127.0, 127.0) as i8) as u8);
            }
        }
    };
    let cut = split.unwrap_or(rows);
    let mut a = Vec::with_capacity(n_expert * cut * in_dim / QK * 34);
    let mut b = split.map(|_| Vec::with_capacity(n_expert * (rows - cut) * in_dim / QK * 34));
    for e in 0..n_expert {
        for o in 0..cut {
            row_q8(e, o, &mut a);
        }
        if let Some(b) = b.as_mut() {
            for o in cut..rows {
                row_q8(e, o, b);
            }
        }
    }
    Ok((a, b))
}

/// Dev switch `PADDOCK_Q4X_F8_AS_Q8=1`: transcode a 128x128 FP8 checkpoint's
/// experts to the Q8_0 seat instead of serving them as they ship (A/B).
fn f8g_pinned_off() -> bool {
    paddock_models::dev_var_os!("PADDOCK_Q4X_F8_AS_Q8").is_some()
}

/// The pack serves 128x128 FP8 experts as they ship (the F8g seat), and the
/// A/B switch above does not pin them off.
pub(super) fn f8g_elected(exec: &GpuExecutor) -> bool {
    exec.has_f8g_moe() && !f8g_pinned_off()
}

/// The seat the routed experts of the layer at `pfx` take, as the checkpoint
/// ships them and with the F8g seat elected or not (`f8g_elected`): the one
/// election `load_layer` seats by and the scratch is sized by
/// (`experts_take_q8_seat`).
enum ShippedExperts<'a> {
    /// 128x128 FP8, served as it ships
    F8g,
    /// fused BF16 (`gate_up_proj`, `down_proj`), transcoded to Q8_0
    Q8FromBf16(&'a [u8], &'a [u8]),
    /// 128x128 FP8 transcoded to Q8_0 (no F8g seat, or pinned off)
    Q8FromF8,
    /// NVFP4, a plane an expert (`moe_plane`)
    Nvf4,
}

fn experts_seat<'a>(st: &'a ShardedSafetensors, f8g: bool, pfx: &str) -> ShippedExperts<'a> {
    let f8 = st
        .bytes(&format!("{pfx}.mlp.experts.0.gate_proj.weight"))
        .is_some_and(|(t, _)| t.dtype == StDtype::F8E4m3);
    if f8 && f8g {
        ShippedExperts::F8g
    } else if let Some((gu, dn)) = bf16_fused_experts(st, pfx) {
        ShippedExperts::Q8FromBf16(gu, dn)
    } else if f8 {
        ShippedExperts::Q8FromF8
    } else {
        ShippedExperts::Nvf4
    }
}

/// Whether the routed experts of the layer at `pfx` will be transcoded to the
/// Q8_0 seat (`experts_seat`). That seat's walks quantize their activations
/// into the scratch's int8 planes, and the scratch is sized before the MTP
/// head is seated, so it asks this of the head.
pub(super) fn experts_take_q8_seat(st: &ShardedSafetensors, f8g: bool, pfx: &str) -> bool {
    matches!(
        experts_seat(st, f8g, pfx),
        ShippedExperts::Q8FromBf16(..) | ShippedExperts::Q8FromF8
    )
}

fn f8bs_experts_to_q8(
    st: &ShardedSafetensors,
    pfx: &str,
    role: &str,
    n_expert: usize,
    rows: usize,
    in_dim: usize,
) -> Result<Vec<u8>, GpuModelError> {
    const BS: usize = 128;
    const QK: usize = 32;
    if !in_dim.is_multiple_of(QK) {
        return Err(GpuModelError::Unsupported(format!(
            "{pfx} {role}: in_dim {in_dim} is not a multiple of the Q8_0 block"
        )));
    }
    let sc_cols = in_dim.div_ceil(BS);
    let mut out = Vec::with_capacity(n_expert * rows * in_dim / QK * 34);
    for e in 0..n_expert {
        let wn = format!("{pfx}.mlp.experts.{e}.{role}.weight");
        let sn = format!("{wn}_scale_inv");
        let bad = |what: &str| GpuModelError::Unsupported(format!("{wn}: {what}"));
        let (wt, wb) = st.bytes(&wn).ok_or_else(|| bad("missing"))?;
        if wt.dtype != StDtype::F8E4m3 || wt.shape != [rows, in_dim] {
            return Err(bad(&format!(
                "want F8E4m3 [{rows}, {in_dim}], got {:?} {:?}",
                wt.dtype, wt.shape
            )));
        }
        let sc = f8bs_scale(st, &sn)?;
        if sc.len() != rows.div_ceil(BS) * sc_cols {
            return Err(bad(&format!(
                "scale_inv has {} entries, want {}",
                sc.len(),
                rows.div_ceil(BS) * sc_cols
            )));
        }
        for o in 0..rows {
            let row = &wb[o * in_dim..(o + 1) * in_dim];
            let srow = (o / BS) * sc_cols;
            for b in 0..in_dim / QK {
                let i0 = b * QK;
                // one scale for the whole block - see the layout note
                let s = sc[srow + i0 / BS];
                let mut v = [0f32; QK];
                let mut amax = 0f32;
                for (j, v) in v.iter_mut().enumerate() {
                    *v = paddock_models::modelopt::e4m3_to_f32(row[i0 + j]) * s;
                    amax = amax.max(v.abs());
                }
                // Q8_0: d = amax/127, qs = round(x/d); an all-zero block keeps
                // d = 0 and zero quants, which is what ggml writes too
                let d = amax / 127.0;
                out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                for v in v {
                    out.push(((v * inv).round().clamp(-127.0, 127.0) as i8) as u8);
                }
            }
        }
    }
    Ok(out)
}

/// The IN-FILE MTP head, from the safetensors checkpoint itself.
///
/// The GGUF lane sideloads a head (`--mtp`) because unsloth's UD export strips
/// the block; a safetensors checkpoint that declares `text_config.mtp` ships it
/// under `mtp.*` and needs no second file. NVIDIA's official NVFP4 export is
/// the worked case: `mtp` + `mtp_num_hidden_layers` in the config, the weights
/// in `model-fp8-mtp-ple.safetensors`, and before this the lane loaded them
/// not at all - `spec_capable()` answered false and every token decoded at the
/// no-spec rate while the bytes sat in the file (measured 2026-09-19 on a
/// GB10: 18.58 tok/s with only the n-gram fallback drafting).
///
/// The layout is the GGUF's, spelled out instead of packed: `nextn.eh_proj`
/// arrives pre-split as `fc_embedding` / `fc_hidden`, so the load-time column
/// split the GGUF path performs has nothing to do here. The head block is one
/// full-attention decoder layer, which is why it goes through
/// `load_layer_named` rather than a copy.
pub fn load_mtp_st(
    exec: &Arc<GpuExecutor>,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
) -> Result<super::load_gguf::MtpWeights, GpuModelError> {
    let h = c.hidden;
    Ok(super::load_gguf::MtpWeights {
        // always full attention - `mtp` is a block, not an entry in
        // `layer_types`, so the kind cannot be read from the config's list
        layer: load_layer_named(exec, st, c, "mtp.layers.0", Qwen4ExpBlock::Attention)?,
        eh_e: dense(exec, st, "mtp.fc_embedding.weight", h, h)?,
        eh_h: dense(exec, st, "mtp.fc_hidden.weight", h, h)?,
        // `1p`, like the attention q/k norms and unlike the hyper-connection
        // ones. This family's norms are zero-centered: the checkpoint stores
        // `w` and the scale is `(1 + w)`. The pack adds the 1 itself for the
        // hyper-connection / PLE / indexer norms, so those load raw - but the
        // nextn glue's two norms go to a plain `rmsnorm_batch`, which does
        // not, so raw `w` scales the head's state by ~0 and its logits come
        // out near-uniform. That is what "128 drafted, 0 accepted, proposals
        // scattered over the whole 248k vocab" was (2026-09-19). The GGUF head
        // reads `f32_dt` because llama.cpp's conversion bakes the +1 in.
        enorm: f32_dt_1p(exec, st, "mtp.pre_fc_norm_embedding.weight", vec![h])?,
        // One statistic over the whole 4-stream row (hc_width), ungrouped -
        // the same reading the GGUF head takes
        hnorm: f32_dt_1p(
            exec,
            st,
            "mtp.pre_fc_norm_hidden.weight",
            vec![c.hc_width()],
        )?,
        hnorm_raw: f32_dt(
            exec,
            st,
            "mtp.pre_fc_norm_hidden.weight",
            vec![c.hc_width()],
        )?,
        // the final mixer's shape, no inject
        head_mix: hc_weights(exec, st, c, "mtp.hyper_connection_mixer", false)?,
    })
}

/// `planes` in s8, where the model's prompt walks read them so
/// ([`super::walks_in_s8`]) and each has the f16 twin it is made of, whose
/// place the s8 takes: what asks for the twin alone finds none from here on. A
/// layer (`name`) one of whose planes has no twin walks over f32 rows, and says
/// so.
fn planes_in_s8<const N: usize>(
    exec: &GpuExecutor,
    c: &Qwen4ExpConfig,
    name: &str,
    planes: [&mut DensePlane; N],
) -> Result<Option<[crate::gpu::S8Plane; N]>, GpuModelError> {
    // (the draft head's layer has no prompt walks)
    if name.starts_with("mtp.") || !super::walks_in_s8(exec, c) {
        return Ok(None);
    }
    let all: Option<Vec<_>> = planes
        .iter()
        .map(|p| p.in_s8(exec))
        .collect::<Result<_, _>>()?;
    if all.is_none() {
        tracing::warn!(
            "qwen4exp: {name}: a dense plane has no f16 twin to make its s8 of: this layer's \
             prompt walks run over f32 rows"
        );
        return Ok(None);
    }
    for p in planes {
        p.drop_f16();
    }
    Ok(all.and_then(|v| v.try_into().ok()))
}

/// What the prompt walks over halves read of a GDN layer (`GdnW::walk`): where
/// the pack's launch takes the layer's shape and its three wide projections land
/// f16 rows. `ab` is its folded a||b, `norm` its norm's weight. A bf16
/// checkpoint's values are f16 values wherever f16 has their exponent; a layer
/// (`name`) with one that is not keeps the walk by tokens, and says so.
fn gdn_walk_planes(
    exec: &GpuExecutor,
    c: &Qwen4ExpConfig,
    name: &str,
    planes: [&mut DensePlane; 3],
    ab: &[f32],
    norm: &[f32],
) -> Result<Option<super::GdnWalkW>, GpuModelError> {
    let h16: Vec<half::f16> = ab.iter().map(|&v| half::f16::from_f32(v)).collect();
    let shaped = exec.gdn_walk_takes(super::gdn_shape(c, false))
        // (a walk over halves has its room beside the mixes' one launch)
        && exec.f16_hc_chain_takes(super::hc_shape(c))
        && planes.iter().all(|p| p.lands_f16(exec))
        // (the qkv rows land in the staging plane, as wide as the state)
        && c.gdn_qkv_rows() <= c.hc_width();
    let taken = shaped && h16.iter().all(|v| v.is_finite());
    if shaped && !taken {
        tracing::warn!(
            "qwen4exp: {name}: a folded gate weight is not finite in f16: this layer's prompt \
             walks keep the walk by tokens"
        );
    }
    if !taken {
        return Ok(None);
    }
    let ab = exec.f16_to_device(&h16)?;
    Ok(Some(match planes_in_s8(exec, c, name, planes)? {
        Some([z, qkv, out]) => super::GdnWalkW::S8 {
            z,
            qkv,
            ab: exec.f16_to_s8_plane(&ab, (2 * c.gdn_v_heads, c.hidden))?,
            out,
            top: super::gdn_norm_top(norm),
        },
        None => super::GdnWalkW::Halves { ab },
    }))
}

/// What the prompt walks over halves read of a MoE layer beside its experts
/// and the shared one's down (`MoeW::walk`): where the pack's launches take
/// the experts, calibrated NVFP4 ones, and every plane's values are halves.
/// Only where a walk's mixes run in one launch too: the walk has its room
/// beside theirs and nowhere else (`Scratch::moe_walk`), and a device without
/// it needs neither the twins nor the L2's share that follows them. A router
/// (`name`) with a weight that is not finite in f16 keeps the passes, and says
/// so.
fn moe_walk_planes(
    exec: &GpuExecutor,
    c: &Qwen4ExpConfig,
    name: &str,
    (experts, sh_down): (&super::ExpertSeats, &DensePlane),
    [gate, up]: [&mut DensePlane; 2],
    router: &[f32],
) -> Result<Option<super::MoeWalkW>, GpuModelError> {
    /// the rows of one of the two in a turn
    const TURN: usize = 8;
    let (h, ff) = (c.hidden, c.shared_ff);
    // (the draft head's layer has no prompt walks, and the A/B that leaves the
    // experts' calibration out is the passes')
    if name.starts_with("mtp.")
        || paddock_models::dev_var_os!("PADDOCK_Q4X_NVF4_NO_CAL").is_some()
        || !matches!(experts, super::ExpertSeats::Nvf4 { cal: Some(_), .. })
        || !exec.nvf4_moe_walk_takes(super::moe_shape(c))
        || !exec.f16_hc_chain_takes(super::hc_shape(c))
        || !exec
            .kernels()
            .is_ok_and(|k| k.f16_gemm_h_swiglu.is_some() && k.f16_gemm_inv.is_some())
        || !sh_down.lands_f16(exec)
        || !ff.is_multiple_of(TURN)
        || ff > c.hc_width()
    {
        return Ok(None);
    }
    let in_f16 = |v: &f32| half::f16::from_f32(*v);
    let router: Vec<half::f16> = router.iter().map(in_f16).collect();
    if !router.iter().all(|v| v.is_finite()) {
        tracing::warn!(
            "qwen4exp: {name}: a router weight is not finite in f16: this layer's prompt walks \
             keep the passes"
        );
        return Ok(None);
    }
    let router = exec.f16_to_device(&router)?;
    if let Some([gate, up]) = planes_in_s8(exec, c, name, [&mut *gate, &mut *up])? {
        let router = exec.f16_to_s8_plane(&router, (c.n_expert + 1, h))?;
        return Ok(Some(super::MoeWalkW::S8 { router, gate, up }));
    }
    // off the planes and not off the checkpoint: a dense class may round them
    let halves = |p: &DensePlane| match p {
        DensePlane::Dual { w16: Some(w), .. } => exec.to_host_f16_len(w, ff * h).map(Some),
        _ => Ok(None),
    };
    let (Some(gate), Some(up)) = (halves(gate)?, halves(up)?) else {
        return Ok(None);
    };
    let turns = gate.chunks(TURN * h).zip(up.chunks(TURN * h));
    let gate_up: Vec<half::f16> = turns.flat_map(|(g, u)| [g, u].concat()).collect();
    Ok(Some(super::MoeWalkW::Halves {
        router,
        gate_up: crate::gpu::HalfTensor {
            buf: exec.f16_to_device(&gate_up)?,
            dims: vec![h, 2 * ff],
        },
    }))
}

/// `load_layer` with the tensor prefix and the mixer kind given explicitly.
///
/// The decoder's own layers are `model.language_model.layers.{i}` and take
/// their kind from `layer_types`; the MTP head is the same block shape under
/// `mtp.layers.0` and is always full attention (`text_config.mtp`), so it
/// cannot read either from `li`. Splitting the prefix out is what lets the
/// safetensors MTP reuse this loader instead of growing a second copy of it -
/// the head is a decoder block, and a divergent copy would drift the moment
/// one of them gained a seat.
pub fn load_layer_named(
    exec: &Arc<GpuExecutor>,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    p: &str,
    kind: Qwen4ExpBlock,
) -> Result<Qwen4ExpLayer, GpuModelError> {
    let h = c.hidden;
    let mixer = match kind {
        Qwen4ExpBlock::Gdn => {
            let g = format!("{p}.linear_attn");
            // a then b, which is delta_gate_ab's fused layout; hoisted so
            // the bf16 twin (TGV lane) is built from the same host bytes.
            let mut ab_v = f32_tensor(st, &format!("{g}.in_proj_a.weight"), c.gdn_v_heads * h)?;
            ab_v.extend(f32_tensor(
                st,
                &format!("{g}.in_proj_b.weight"),
                c.gdn_v_heads * h,
            )?);
            let ab16 = None;
            let mut qkv = dense(
                exec,
                st,
                &format!("{g}.in_proj_qkv.weight"),
                c.gdn_qkv_rows(),
                h,
            )?;
            let mut z = dense(
                exec,
                st,
                &format!("{g}.in_proj_z.weight"),
                c.gdn_z_rows(),
                h,
            )?;
            let mut out = dense(exec, st, &format!("{g}.out_proj.weight"), h, c.gdn_z_rows())?;
            let norm_v = f32_tensor(st, &format!("{g}.norm.weight"), c.gdn_v_dim)?;
            let planes = [&mut z, &mut qkv, &mut out];
            let walk = gdn_walk_planes(exec, c, &g, planes, &ab_v, &norm_v)?;
            MixerW::Gdn(GdnW {
                qkv,
                z,
                // byte concat - refused on MXFP8, see `is_mxfp8`
                zqkv: if super::fuse_gdn_zq_on()
                    && bf16_concat_ok(exec, st, &format!("{g}.in_proj_z.weight"))
                {
                    Some(bf16_concat_plane(
                        exec,
                        st,
                        &[
                            (&format!("{g}.in_proj_z.weight"), c.gdn_z_rows()),
                            (&format!("{g}.in_proj_qkv.weight"), c.gdn_qkv_rows()),
                        ],
                        h,
                    )?)
                } else {
                    None
                },
                ab: dt(exec, ab_v, vec![2 * c.gdn_v_heads, h])?,
                ab16,
                walk,
                conv: conv_plane(
                    exec,
                    st,
                    &format!("{g}.conv1d.weight"),
                    c.gdn_qkv_rows(),
                    c.gdn_conv,
                )?,
                a_log: f32_dt(exec, st, &format!("{g}.A_log"), vec![c.gdn_v_heads])?,
                // pd_delta_gate computes g = ssm_a * softplus(a + dt_bias), so
                // it wants the -exp(A_log) fold the reference does inline. Kept
                // BESIDE the raw A_log (which stays byte-exact residency) -
                // 48 floats, and a derived plane is cheaper than a kernel arm.
                ssm_a: dt(
                    exec,
                    f32_tensor(st, &format!("{g}.A_log"), c.gdn_v_heads)?
                        .into_iter()
                        .map(|a| -a.exp())
                        .collect(),
                    vec![c.gdn_v_heads],
                )?,
                dt_bias: f32_dt(exec, st, &format!("{g}.dt_bias"), vec![c.gdn_v_heads])?,
                norm: dt(exec, norm_v, vec![c.gdn_v_dim])?,
                out,
                tiled_heads: false,
            })
        }
        Qwen4ExpBlock::Attention => {
            let a = format!("{p}.self_attn");
            let kv = c.n_kv_heads * c.head_dim;
            let mut q = dense(exec, st, &format!("{a}.q_proj.weight"), c.attn_q_rows(), h)?;
            let mut k = dense(exec, st, &format!("{a}.k_proj.weight"), kv, h)?;
            let mut v = dense(exec, st, &format!("{a}.v_proj.weight"), kv, h)?;
            let mut idx_qk = dense(
                exec,
                st,
                &format!("{a}.indexer.index_qk_proj.weight"),
                (c.idx_heads + c.idx_kv_heads) * c.idx_head_dim,
                h,
            )?;
            let mut o = dense(exec, st, &format!("{a}.o_proj.weight"), h, c.attn_o_in())?;
            let s8 = if super::forward::attends_by_groups(exec, c) {
                let planes = [&mut q, &mut k, &mut v, &mut idx_qk, &mut o];
                planes_in_s8(exec, c, &a, planes)?
            } else {
                None
            };
            MixerW::Attn(AttnW {
                q,
                k,
                v,
                // byte concat - refused on MXFP8, see `is_mxfp8`
                qkv_f: if super::fuse_attn_qkv_on()
                    && bf16_concat_ok(exec, st, &format!("{a}.q_proj.weight"))
                {
                    Some(bf16_concat_plane(
                        exec,
                        st,
                        &[
                            (&format!("{a}.q_proj.weight"), c.attn_q_rows()),
                            (&format!("{a}.k_proj.weight"), kv),
                            (&format!("{a}.v_proj.weight"), kv),
                        ],
                        h,
                    )?)
                } else {
                    None
                },
                o,
                q_norm: f32_dt_1p(exec, st, &format!("{a}.q_norm.weight"), vec![c.head_dim])?,
                k_norm: f32_dt_1p(exec, st, &format!("{a}.k_norm.weight"), vec![c.head_dim])?,
                idx_qk,
                idx_q_norm: f32_dt(
                    exec,
                    st,
                    &format!("{a}.indexer.q_layernorm.weight"),
                    vec![c.idx_head_dim],
                )?,
                idx_k_norm: f32_dt(
                    exec,
                    st,
                    &format!("{a}.indexer.k_layernorm.weight"),
                    vec![c.idx_head_dim],
                )?,
                s8: s8.map(|[q, k, v, idx_qk, o]| super::AttnS8W { q, k, v, idx_qk, o }),
            })
        }
    };
    // router + shared gate row hoisted so the bf16 twin (TGV lane) is
    // built from the same host bytes.
    let mut router_v = f32_tensor(st, &format!("{p}.mlp.gate.weight"), c.n_expert * h)?;
    router_v.extend(f32_tensor(
        st,
        &format!("{p}.mlp.shared_expert_gate.weight"),
        h,
    )?);
    // padded to 64 rows so the low-M dense GEMM (slot 566) can take it; the
    // batch-1 gemv reads the real 513 rows by stride.
    let router16 = None;
    // The seat follows what the checkpoint actually ships, not what the caller
    // expects. NVIDIA's NVFP4 export quantizes the DECODER's routed experts to
    // NVFP4 but leaves the MTP head's at block-scaled FP8 (they live in
    // `model-fp8-mtp-ple.safetensors`), so one layer loader has to seat both -
    // and probing beats a parameter, because a future checkpoint that moves
    // either way then needs no caller change.
    let seat = experts_seat(st, f8g_elected(exec), p);
    let seats = if matches!(seat, ShippedExperts::F8g) {
        // 128x128 block-scaled FP8 served as it ships (slots 1056-1058)
        let f8 = |role: &str, rows: usize, in_dim: usize| -> Result<_, GpuModelError> {
            let (data, scale) = f8bs_experts_raw(st, p, role, c.n_expert, rows, in_dim)?;
            exec.upload_f8g_plane(&data, &scale, c.n_expert, rows, in_dim)
                .map_err(GpuModelError::from)
        };
        super::ExpertSeats::F8g {
            gate: f8("gate_proj", c.moe_ff, h)?,
            up: f8("up_proj", c.moe_ff, h)?,
            down: f8("down_proj", h, c.moe_ff)?,
        }
    } else if let ShippedExperts::Q8FromBf16(gu, dn) = seat {
        // fused BF16 experts (`experts.gate_up_proj` / `down_proj`, the
        // transformers layout) - what the NVFP4 exports keep for the MTP
        // head's block - transcoded to the Q8_0 seat
        let q8 = |v: Vec<u8>, rows: usize, in_dim: usize| {
            exec.repack_q8_blocks(&v, vec![in_dim, rows, c.n_expert])
                .map_err(GpuModelError::from)
        };
        let (g, u) = bf16_fused_to_q8(gu, c.n_expert, 2 * c.moe_ff, h, Some(c.moe_ff))?;
        super::ExpertSeats::Q8 {
            gate: q8(g, c.moe_ff, h)?,
            up: q8(u.unwrap_or_default(), c.moe_ff, h)?,
            down: q8(
                bf16_fused_to_q8(dn, c.n_expert, h, c.moe_ff, None)?.0,
                h,
                c.moe_ff,
            )?,
        }
    } else if matches!(seat, ShippedExperts::Q8FromF8) {
        // 128x128 block-scaled FP8 -> the Q8_0 expert seat (see
        // `f8bs_experts_to_q8` for the transcode and why it is one)
        let q8 = |role: &str, rows: usize, in_dim: usize| {
            let raw = f8bs_experts_to_q8(st, p, role, c.n_expert, rows, in_dim)?;
            exec.repack_q8_blocks(&raw, vec![in_dim, rows, c.n_expert])
                .map_err(GpuModelError::from)
        };
        super::ExpertSeats::Q8 {
            gate: q8("gate_proj", c.moe_ff, h)?,
            up: q8("up_proj", c.moe_ff, h)?,
            down: q8("down_proj", h, c.moe_ff)?,
        }
    } else {
        let (gate, up, down) = (
            moe_plane(exec, st, c, p, "gate_proj", c.moe_ff, h)?,
            moe_plane(exec, st, c, p, "up_proj", c.moe_ff, h)?,
            moe_plane(exec, st, c, p, "down_proj", h, c.moe_ff)?,
        );
        let cal = moe_cal(exec, st, c, p)?;
        if p.ends_with(".layers.0") {
            eprintln!(
                "[q4x-nvf4] {p}.. experts: {}",
                if cal.is_some() {
                    "W4A4 against the checkpoint's static input_scales (prompt walks), W4A16 below"
                } else {
                    "declared W4A16 (no input_scale) - W4A16 at every width"
                }
            );
        }
        super::ExpertSeats::Nvf4 {
            gate,
            up,
            down,
            cal,
        }
    };
    let router_b16 = router_bf16_image(exec, c, &router_v)?;
    let router_b8 = router_image(
        exec,
        &format!("{p}.mlp.gate.weight"),
        &router_v,
        (h, 2 * c.shared_ff),
    )?;
    let sh_down = dense(
        exec,
        st,
        &format!("{p}.mlp.shared_expert.down_proj.weight"),
        h,
        c.shared_ff,
    )?;
    let shared = |role: &str| {
        let name = format!("{p}.mlp.shared_expert.{role}.weight");
        dense(exec, st, &name, c.shared_ff, h)
    };
    let (mut sh_gate, mut sh_up) = (shared("gate_proj")?, shared("up_proj")?);
    let planes = [&mut sh_gate, &mut sh_up];
    let router_name = format!("{p}.mlp.gate.weight");
    let walk = moe_walk_planes(exec, c, &router_name, (&seats, &sh_down), planes, &router_v)?;
    let moe = MoeW {
        // the shared expert's scalar gate rides as row n_expert
        router: dt(exec, router_v, vec![c.n_expert + 1, h])?,
        router16,
        router_b16,
        router_b8,
        seats,
        sh_gate,
        // the gate|up row concat is a byte concat of two bf16 planes; an
        // MXFP8 pair has a scale plane beside each payload, so there is
        // nothing to concatenate and the two-call path is correct
        sh_gu: if super::fuse_sh_on()
            && bf16_concat_ok(exec, st, &format!("{p}.mlp.shared_expert.gate_proj.weight"))
        {
            Some(bf16_concat_plane(
                exec,
                st,
                &[
                    (
                        &format!("{p}.mlp.shared_expert.gate_proj.weight"),
                        c.shared_ff,
                    ),
                    (
                        &format!("{p}.mlp.shared_expert.up_proj.weight"),
                        c.shared_ff,
                    ),
                ],
                h,
            )?)
        } else {
            None
        },
        sh_up,
        sh_down,
        walk,
    };
    Ok(Qwen4ExpLayer {
        attn_hc: hc_weights(exec, st, c, &format!("{p}.attn_hyper_connection"), true)?,
        mlp_hc: hc_weights(exec, st, c, &format!("{p}.mlp_hyper_connection"), true)?,
        mixer,
        moe,
        ple: None, // filled by load_ple on PLE layers (51 GB table)
    })
}

/// PLE projections + hash buffers (no table - see `load_ple_table`).
pub fn load_ple_projections(
    exec: &Arc<GpuExecutor>,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    li: usize,
) -> Result<PleW, GpuModelError> {
    let p = format!("model.language_model.layers.{li}.ple");
    let hw = c.hc_width();
    let emb = format!("{p}.ple_embedding");
    let i64s = |name: &str, want: usize| -> Result<Vec<i64>, GpuModelError> {
        let (t, b) = st
            .bytes(name)
            .ok_or_else(|| GpuModelError::Unsupported(format!("{name}: missing")))?;
        if t.dtype != StDtype::I64 || b.len() != want * 8 {
            return Err(GpuModelError::Unsupported(format!(
                "{name}: want I64 x{want}"
            )));
        }
        Ok(b.as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    };
    // Table scale. Two shapes in the wild, and which one is present also says
    // what the table's payload is:
    //   * `ngram_embedding.weight_scale`, one scalar - the FP8 table (e4m3
    //     bytes, NVIDIA's export). bf16 in this repo, F32 in the FP8 repo.
    //   * `ngram_embedding.weight_scale_2`, one f32 - the NVFP4 table
    //     (e2m1 nibbles with per-16 e4m3 group scales beside each shard;
    //     Mia-AiLab's export). This is the global factor of a two-level
    //     scale, so it is not interchangeable with the scalar above - the
    //     gather multiplies it by the row's own group scale.
    // The gather branches on the shard dtype, so it needs no flag from here.
    let table_scale = {
        let scalar = format!("{emb}.ngram_embedding.weight_scale");
        let global = format!("{emb}.ngram_embedding.weight_scale_2");
        let (t, b) = st
            .bytes(&scalar)
            .or_else(|| st.bytes(&global))
            .ok_or_else(|| {
                GpuModelError::Unsupported(format!("{scalar} / {global}: neither present"))
            })?;
        match t.dtype {
            StDtype::Bf16 => bf16_to_f32(b)[0],
            StDtype::F32 => f32::from_le_bytes(b[..4].try_into().expect("f32 scalar")),
            other => {
                return Err(GpuModelError::Unsupported(format!(
                    "{scalar} / {global}: dtype {other:?}, want bf16/f32 scalar"
                )));
            }
        }
    };
    let mut key = dense(exec, st, &format!("{p}.key_proj.weight"), hw, c.hidden)?;
    let mut value = dense(
        exec,
        st,
        &format!("{p}.value_proj.weight"),
        c.hidden,
        c.hidden,
    )?;
    Ok(PleW {
        s8: planes_in_s8(exec, c, &p, [&mut key, &mut value])?,
        key,
        value,
        conv: conv_plane(exec, st, &format!("{p}.conv1d.weight"), hw, c.ple_conv)?,
        norm_key: f32_dt(exec, st, &format!("{p}.norm_key.weight"), vec![hw])?,
        norm_query: f32_dt(exec, st, &format!("{p}.norm_query.weight"), vec![hw])?,
        norm_conv: f32_dt(exec, st, &format!("{p}.norm_conv.weight"), vec![hw])?,
        table: None,
        table_rows: 0,
        table_scale,
        multipliers: i64s(&format!("{emb}.layer_multipliers"), c.ngram_size)?,
        head_vocab: i64s(&format!("{emb}.ngram_heads_vocab_sizes"), c.ple_heads())?,
        head_offset: i64s(&format!("{emb}.ngram_heads_offsets"), c.ple_heads())?,
    })
}

/// Upload the 51.2 GB n-gram table (128 fp8 shards, concatenated in order).
///
/// Streamed shard by shard straight out of the mmap into one device
/// allocation: the obvious `Vec<u8>` concat would want 51.2 GB of host RAM
/// on top of the 51.2 GB on device, and it buys nothing - each shard is
/// already contiguous and 128-row aligned by construction.
///
/// This is what makes the PLE gather a device op. vLLM has always held the
/// table this way (`NgramEmbedding.oe_embedder` is a
/// `VocabParallelEmbedding`, i.e. a device Parameter, gathered with an
/// index_select in `embed_batched`); our host-mmap gather was the anomaly,
/// and it cost 0.9-48 s prefill ticks on the serve ladder.
pub fn load_ple_table(
    exec: &Arc<GpuExecutor>,
    st: &ShardedSafetensors,
    c: &Qwen4ExpConfig,
    li: usize,
    ple: &mut PleW,
) -> Result<(), GpuModelError> {
    let emb = format!("model.language_model.layers.{li}.ple.ple_embedding");
    let width = c.ple_embed / c.ple_heads();
    // one pass for the geometry (and to refuse a re-sharded checkpoint before
    // committing 51 GB of device memory), one to copy
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for sh in 0..c.ngram_split {
        let name = format!("{emb}.ngram_embedding.shard_{sh}.weight");
        let (t, b) = st
            .bytes(&name)
            .ok_or_else(|| GpuModelError::Unsupported(format!("{name}: missing")))?;
        if t.dtype != StDtype::F8E4m3 || t.shape.len() != 2 || t.shape[1] != width {
            return Err(GpuModelError::Unsupported(format!(
                "{name}: want F8 [*, {width}], got {:?} {:?}",
                t.dtype, t.shape
            )));
        }
        if b.len() != t.shape[0] * width {
            return Err(GpuModelError::Unsupported(format!(
                "{name}: {} bytes for [{}, {width}]",
                b.len(),
                t.shape[0]
            )));
        }
        rows += t.shape[0];
        bytes += b.len();
    }
    let mut dev = exec.alloc_u8(bytes).map_err(GpuModelError::from)?;
    let mut off = 0usize;
    for sh in 0..c.ngram_split {
        let name = format!("{emb}.ngram_embedding.shard_{sh}.weight");
        let (_, b) = st
            .bytes(&name)
            .ok_or_else(|| GpuModelError::Unsupported(format!("{name}: missing")))?;
        exec.upload_u8_at(b, &mut dev, off)
            .map_err(GpuModelError::from)?;
        off += b.len();
    }
    exec.synchronize().map_err(GpuModelError::from)?;
    ple.table = Some(dev);
    ple.table_rows = rows;
    Ok(())
}

/// [`MoeW::router_b16`]: the router plane's bf16 image ([`bf16_exact_plane`])
/// where the verify walk's routing front reads it - a pack and a router it
/// serves, an arm that reads the image - else None, and nothing uploaded.
pub(super) fn router_bf16_image(
    exec: &GpuExecutor,
    c: &Qwen4ExpConfig,
    v: &[f32],
) -> Result<Option<cudarc::driver::CudaSlice<u16>>, GpuModelError> {
    let arm = super::route_front_arm();
    if !exec.q4x_route_front_takes(c.n_expert, c.n_active)
        || !super::route_front_on(exec, arm)
        || arm == super::RouteFront::F32
    {
        return Ok(None);
    }
    bf16_exact_plane(exec, v)
}

/// The bf16 image of an f32 plane whose every value is a bf16 value (its low
/// 16 bits zero, as a bf16 checkpoint loads), else None: a walk reading it
/// widens each weight back to the f32 plane's value, off half the bytes.
pub(super) fn bf16_exact_plane(
    exec: &GpuExecutor,
    v: &[f32],
) -> Result<Option<cudarc::driver::CudaSlice<u16>>, GpuModelError> {
    if v.iter().any(|x| x.to_bits() & 0xFFFF != 0) {
        return Ok(None);
    }
    let b16: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    Ok(Some(exec.to_device_u16(&b16)?))
}

/// The folded router plane `v` over `in_dim` columns in B8 (`MoeW::router_b8`),
/// where the decode band streams the shared expert's gate and up in that
/// format, `beside` outputs, and the checkpoint has it in bf16. (Alone it is
/// too small for such a launch.)
fn router_image(
    exec: &GpuExecutor,
    name: &str,
    v: &[f32],
    (in_dim, beside): (usize, usize),
) -> Result<Option<crate::gpu::B8Plane>, GpuModelError> {
    /// the outputs of one of the stream's tiles
    const TILE: usize = 16;
    let n = (v.len() / in_dim).next_multiple_of(TILE);
    if dense_class_for(name) != DenseClass::B8
        || super::route_front_arm() != super::RouteFront::Auto
        || !b8_takes(exec, n + beside, in_dim)
        || v.iter().any(|x| x.to_bits() & 0xFFFF != 0)
    {
        return Ok(None);
    }
    let bytes = |x: &f32| ((x.to_bits() >> 16) as u16).to_le_bytes();
    let mut raw: Vec<u8> = v.iter().flat_map(bytes).collect();
    raw.resize(n * in_dim * 2, 0);
    let image = b8_image(exec, &raw, name, n, in_dim)?.1;
    B8_ROUTERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Some(image))
}

#[cfg(test)]
mod tests {
    use super::*;
    use paddock_models::safetensors::SafetensorsFile;

    /// Whether the MTP head's experts take the Q8_0 seat, in a checkpoint of these
    /// tensors of one element: with the F8g seat elected, and without.
    fn q8_seat(tensors: &[(&str, &str, usize)]) -> [bool; 2] {
        let mut header = Vec::new();
        let mut end = 0;
        for (name, dtype, bytes) in tensors {
            header.push(format!(
                r#""mtp.layers.0.mlp.experts.{name}":{{"dtype":"{dtype}","shape":[1],"data_offsets":[{end},{}]}}"#,
                end + bytes
            ));
            end += bytes;
        }
        let header = format!("{{{}}}", header.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        file.resize(file.len() + end, 0);
        let path = std::env::temp_dir().join(format!("pd-q4x-seat-{}", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let st = ShardedSafetensors::from_file(SafetensorsFile::open(&path).unwrap());
        let q8 = [true, false].map(|f8g| experts_take_q8_seat(&st, f8g, "mtp.layers.0"));
        drop(st);
        std::fs::remove_file(path).unwrap();
        q8
    }

    /// What the scratch is sized by, before the head is seated. RadixArk's NVFP4
    /// export ships the head's experts as fused BF16, the form that was not asked
    /// for.
    #[test]
    fn the_scratch_knows_which_experts_take_the_q8_seat() {
        let bf16 = [("gate_up_proj", "BF16", 2), ("down_proj", "BF16", 2)];
        assert_eq!(q8_seat(&bf16), [true, true]);
        let f8 = [("0.gate_proj.weight", "F8_E4M3", 1)];
        assert_eq!(q8_seat(&f8), [false, true], "as it ships where it can be");
        let nvf4 = [("0.gate_proj.weight", "U8", 1)];
        assert_eq!(q8_seat(&nvf4), [false, false]);
    }
}
