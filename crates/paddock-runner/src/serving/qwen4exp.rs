//! Qwen4 / Qwen3.8-Flash-Next from a safetensors directory.

use std::path::Path;
use std::sync::Arc;

use paddock_engine::generator::Generator;
use paddock_models::mapped::MappedGguf;

use super::qwen4_checkpoint_tower;

/// Qwen4 / Qwen3.8-Flash-Next off its safetensors directory, whole or - on an
/// executor that is a rank of a group - that rank's part.
pub(super) fn load_dir(
    exec: &Arc<paddock_engine::gpu::GpuExecutor>,
    path: &Path,
    mmproj: Option<&Path>,
    max_ctx: usize,
    max_batch: usize,
) -> Result<Box<dyn Generator>, String> {
    let mut model = paddock_engine::gpu_model::qwen4exp::Qwen4ExpGpu::load_with_slots(
        exec,
        path,
        max_ctx,
        max_batch.max(1),
    )
    .map_err(|e| e.to_string())?;
    // The head this checkpoint ships (`mtp.*`). The GGUF lane needs
    // `--mtp` because the UD export strips the block; here the
    // weights are in the shards and an operator should not have to
    // know that. Declining is not fatal - a checkpoint without the
    // block, or a pack missing the chain's entries, still serves,
    // just without speculation - but it is said out loud, because
    // a drafter that is present and unused looks exactly like one
    // that is working badly.
    // Qwen4's checkpoints attach it by default: the verify is the
    // decode tick (the exact band + the bf16 row twins) and on the
    // FP8 release the head accepts ~80% (c1 35 -> 43 tok/s).
    // Elsewhere opt-in (PADDOCK_Q4X_INFILE_MTP=1; `=0` turns it off
    // everywhere): its drafts were noise on NVIDIA's Flash-Next
    // NVFP4 export (2026-09-19: 128 drafted, 0 accepted) because
    // the head's FP8 experts rode a Q8_0 seat whose int8 scratch
    // was a 1-element stub on that lane - sized off the seats now,
    // not re-measured there.
    let infile = std::env::var("PADDOCK_Q4X_INFILE_MTP").ok();
    let want_head = match infile.as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => model.config().qwen4,
    };
    if model.has_in_file_mtp() && want_head {
        match model.attach_mtp_in_file() {
            Ok(()) => {}
            Err(e) => eprintln!(
                "[q4x-mtp] in-file head NOT attached ({e}) - serving without \
                 speculation"
            ),
        }
    }
    // the picture tower: Qwen4's FP8 release keeps `model.visual.*`
    // in BF16, bit for bit the mmproj companion's tensors - a
    // configured mmproj wins, else the checkpoint's own loads
    // unless `vision = false`
    if let Some(mp) = mmproj {
        let mmap = MappedGguf::open(mp).map_err(|e| e.to_string())?;
        model.attach_vision(&mmap).map_err(|e| e.to_string())?;
    } else if model.config().qwen4
        && qwen4_checkpoint_tower(path)
        && std::env::var_os("PADDOCK_NO_VISION").is_none()
    {
        model.attach_vision_hf(path).map_err(|e| e.to_string())?;
    }
    model.settle_host_mapping();
    Ok(Box::new(model) as Box<dyn Generator>)
}
