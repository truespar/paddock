//! MLX-LM's Qwen4 layout: direct norm gamma, fused HC down/injection rows,
//! one compressed PLE table per n-gram head, and an unquantized router.
//! Splitting packed rows is byte-only; no inference runs on the host.
use super::*;

pub(super) const PLE_ROWS: [usize; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223,
    10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
];

fn physical(name: &str) -> String {
    name.replacen("language_model.", "", 1)
        .replace(".ngram_embedding.shards.", ".ngram_embedding.")
}

fn planes<'a>(map: &'a ShardedSafetensors, name: &str, spec: &Spec) -> Result<Vec<&'a [u8]>> {
    let fused = name.contains("_hyper_connection.")
        && (name.ends_with(".input_mix_weight_down") || name.ends_with(".block_inject_weight"));
    let inject = name.ends_with(".block_inject_weight");
    let base = physical(name).replace(".block_inject_weight", ".input_mix_weight_down");
    let mut shape = spec.shape.clone();
    if fused {
        shape[0] = Geometry::QWEN4.low + 4;
    }
    let parts = affine::parts(map, &base, &shape, A4G64)?;
    if !fused {
        return Ok(parts);
    }
    let start = if inject { Geometry::QWEN4.low } else { 0 };
    Ok(parts
        .into_iter()
        .map(|bytes| {
            let stride = bytes.len() / shape[0];
            &bytes[start * stride..(start + spec.shape[0]) * stride]
        })
        .collect())
}

pub(super) fn open(path: &Path, cfg: &Value) -> Result<Source> {
    let quant = json!({"bits":4,"group_size":64,"mode":"affine"});
    if cfg.get("quantization") != Some(&quant)
        || cfg.get("quantization_config").is_some_and(|q| q != &quant)
    {
        return Err(MetalError::Model("Qwen4 MLX requires the affine4/group64 layout; mixed-quantization checkpoints need their own validated tensor plan".into()));
    }
    let geometry = Geometry::QWEN4;
    let specs = specs_for(geometry);
    let map = ShardedSafetensors::open_dir(path).map_err(|e| MetalError::Model(e.to_string()))?;
    let mut names = HashSet::new();
    let mut raw = 0u64;
    let mut resident = 0u64;
    let mut ple = 0u64;
    for (name, spec) in &specs {
        let size = if affine::is_affine(spec.ty) {
            let parts = planes(&map, name, spec)?;
            let base = physical(name).replace(".block_inject_weight", ".input_mix_weight_down");
            for suffix in ["weight", "scales", "biases"] {
                names.insert(format!("{base}.{suffix}"));
            }
            parts.iter().map(|p| p.len() as u64).sum()
        } else {
            let key = physical(name);
            let (info, bytes) = map
                .bytes(&key)
                .ok_or_else(|| MetalError::Model(format!("missing {key}")))?;
            if info.dtype != StDtype::Bf16
                || info.shape != spec.shape
                || bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|b| u16::from_le_bytes(*b) & 0x7f80 == 0x7f80)
            {
                return Err(MetalError::Model(format!(
                    "invalid Qwen4 BF16 parameter {key}"
                )));
            }
            names.insert(key);
            resident += bytes.len() as u64; // small parameters expand to F32 on Metal
            bytes.len() as u64
        };
        raw += size;
        resident += size;
        if name.contains(".ngram_embedding.") {
            ple += size;
        }
    }
    for name in map.names() {
        if !names.contains(name) && !name.starts_with("model.vision_tower.") {
            return Err(MetalError::Model(format!("unconsumed Qwen4 tensor {name}")));
        }
    }
    Ok(Source {
        map,
        specs,
        geometry,
        plan: FlashNextMlxPlan {
            tensor_count: names.len(),
            checkpoint_text_bytes: raw,
            resident_weight_bytes: resident,
            ple_bytes: ple,
        },
    })
}

pub(super) fn weight(source: &Source, d: &MetalDevice, name: &str, spec: &Spec) -> Result<Weight> {
    if affine::is_affine(spec.ty) {
        let parts = planes(&source.map, name, spec)?;
        return Ok(Weight {
            buffer: d.upload_parts(&parts)?,
            ty: A4G64,
            k: *spec.shape.last().expect("validated shape"),
            n: spec.shape[..spec.shape.len() - 1].iter().product(),
        });
    }
    let bytes = source
        .map
        .bytes(&physical(name))
        .expect("validated immutable checkpoint")
        .1;
    let input = d.upload(bytes)?;
    let count = bytes.len() / 2;
    let buffer = d.alloc(count * 4)?;
    let mode = u32::from(name.ends_with(".A_log"));
    let norm = name.ends_with(".weight")
        && (name.contains(".hc_norm.")
            || name.contains(".norm_")
            || name.contains("_norm.")
            || name.contains("_layernorm."));
    let cmd = d.begin()?;
    cmd.dispatch(
        "q4a_small",
        &[&input, &buffer],
        &[count as u32, mode],
        [count.div_ceil(256), 1, 1],
        256,
    );
    cmd.finish()?;
    Ok(Weight {
        buffer,
        ty: if norm { FOLDED_NORM } else { spec.ty },
        k: *spec.shape.last().expect("validated shape"),
        n: if spec.ty == BF16_MATRIX {
            spec.shape[0]
        } else {
            1
        },
    })
}

pub(super) fn table(source: &Source, d: &MetalDevice) -> Result<Weight> {
    let mut parts = Vec::new();
    for (head, &rows) in PLE_ROWS.iter().enumerate() {
        let base = format!("model.layers.1.ple.ple_embedding.ngram_embedding.{head}");
        let slices = affine::parts(&source.map, &base, &[rows, 128], A4G64)?;
        for (slice, suffix) in slices.iter().zip(["weight", "scales", "biases"]) {
            parts.push((format!("{base}.{suffix}"), slice.len()));
        }
    }
    let buffer = d.upload_with(parts.iter().map(|p| p.1).sum(), |out| {
        let mut offset = 0;
        for (name, size) in &parts {
            source
                .map
                .read_into(name, &mut out[offset..offset + size])
                .map_err(|e| MetalError::Model(e.to_string()))?;
            offset += size;
        }
        Ok(())
    })?;
    Ok(Weight {
        buffer,
        ty: A4G64,
        k: 128,
        n: PLE_ROWS.iter().sum(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "PADDOCK_QWEN4_MLX_MODEL: checkpoint headers and small parameters"]
    fn qwen4_mlx_checkpoint_inventory() {
        let path = std::env::var("PADDOCK_QWEN4_MLX_MODEL").unwrap();
        let s = Source::open(Path::new(&path)).unwrap();
        assert_eq!(s.geometry, Geometry::QWEN4);
        assert_eq!(s.plan.ple_bytes, PLE_ROWS.iter().sum::<usize>() as u64 * 72);
        assert_eq!(
            s.specs["language_model.model.layers.0.linear_attn.in_proj_qkv"].shape,
            [8192, 2048]
        );
        assert_eq!(
            s.specs["language_model.model.layers.3.self_attn.q_proj"].shape,
            [8192, 2048]
        );
        for suffix in ["input_mix_weight_down", "block_inject_weight"] {
            let name = format!("language_model.model.layers.0.attn_hyper_connection.{suffix}");
            let slices = planes(&s.map, &name, &s.specs[&name]).unwrap();
            let rows = if suffix == "block_inject_weight" {
                4
            } else {
                256
            };
            assert_eq!(
                slices.iter().map(|s| s.len()).sum::<usize>(),
                rows * 8192 * 9 / 16
            );
        }
        eprintln!("QWEN4_MLX_PLAN {:?}", s.plan);
    }
}
