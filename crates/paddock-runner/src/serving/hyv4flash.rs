//! Hy4.1-flash from its NVFP4 release directory: on one card that holds it, or
//! split over several.

use std::path::Path;
use std::sync::Arc;

use paddock_engine::generator::Generator;
use paddock_engine::gpu::GpuExecutor;
use paddock_engine::gpu_model::hyv4flash::{HyV4FlashGpu, LoadOpts};

/// Rows of a prompt pass: a pass visits every expert's planes once, so wide
/// ones share them over more rows.
const ROWS: usize = 2048;

/// The template's placeholder of a picture, one each; the engine puts the
/// picture's rows there.
pub(super) const IMAGE_PAD: &str = "<｜hy_image▁pad:opensource｜>";

/// The model whole, or on a rank of a group that rank's part.
pub(super) fn load_dir(
    exec: &Arc<GpuExecutor>,
    path: &Path,
    max_ctx: usize,
) -> Result<Box<dyn Generator>, String> {
    let opts = LoadOpts {
        max_ctx,
        rows: ROWS,
        layers: None,
        pictures: std::env::var_os("PADDOCK_NO_VISION").is_none(),
    };
    let model = HyV4FlashGpu::load(exec.clone(), path, &opts).map_err(|e| e.to_string())?;
    Ok(Box::new(model))
}
