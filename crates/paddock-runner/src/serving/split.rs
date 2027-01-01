//! One model over several GPUs: a rank a card, each loading its part.

use std::path::Path;
use std::sync::Arc;

use paddock_engine::generator::Generator;
use paddock_engine::gpu::GpuExecutor;

use super::note_device_cc;

/// `load` on every GPU of `gpus`, its executor linked to the others'.
/// `vram_budget` is each card's.
pub(super) fn load_ranks<F>(
    gpus: &[usize],
    pack: Option<&Path>,
    vram_budget: Option<u64>,
    load: F,
) -> Result<Box<dyn Generator>, String>
where
    F: Fn(&Arc<GpuExecutor>) -> Result<Box<dyn Generator>, String> + Send + Sync + 'static,
{
    // the caller holds the first card's load gate, if it takes one
    let _gates = gpus[1..]
        .iter()
        .map(|&g| crate::device_admission::load_lock("cuda", g))
        .collect::<Result<Vec<_>, _>>()?;
    let group = paddock_engine::tp_group::TpGroup::load(gpus, pack, move |exec| {
        note_device_cc(&exec);
        if let Some(b) = vram_budget {
            exec.set_vram_budget(b);
        }
        load(&exec)
    })?;
    tracing::info!(
        ranks = group.ranks(),
        ?gpus,
        "serving one model split over several GPUs"
    );
    Ok(Box::new(group))
}
