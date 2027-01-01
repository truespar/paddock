use super::*;

/// A CUDA out-of-memory - whatever forward pass raised it - must never reach
/// the client as a raw 500 `api_error`. `internal()` reclassifies it to a
/// retryable capacity error naming the levers the caller controls, and does
/// not leak the raw driver text.
#[test]
fn cuda_oom_is_reclassified_as_a_graceful_capacity_error() {
    let e = EngineError::internal(
        "generation failed: CUDA driver call failed: \
         DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")",
    );
    assert_eq!(
        e.class,
        ErrorClass::Overloaded,
        "an OOM is capacity, not our 500"
    );
    assert_eq!(e.code, Some("insufficient_memory"));
    assert!(
        e.message.contains("fewer or smaller pages"),
        "names the caller's lever: {}",
        e.message
    );
    assert!(
        !e.message.to_uppercase().contains("CUDA"),
        "raw driver text not leaked: {}",
        e.message
    );
}

/// Everything else stays a genuine internal fault (-> 500), verbatim.
#[test]
fn a_normal_engine_fault_stays_internal() {
    let e = EngineError::internal("tensor shape mismatch in layer 3");
    assert_eq!(e.class, ErrorClass::Internal);
    assert!(e.code.is_none());
    assert_eq!(e.message, "tensor shape mismatch in layer 3");
}

/// The PRIMARY (typed) path: a `GenError::OutOfMemory` - classified by the
/// driver's numeric result code back at the boundary, not by text - maps to
/// the same graceful capacity error through `from_gen`, with no string
/// matching involved.
#[test]
fn typed_gen_oom_maps_to_capacity_error() {
    let e = EngineError::from_gen(&crate::generator::GenError::OutOfMemory);
    assert_eq!(e.class, ErrorClass::Overloaded);
    assert_eq!(e.code, Some("insufficient_memory"));
    assert!(
        e.message.contains("fewer or smaller pages"),
        "{}",
        e.message
    );
}

/// The FALLBACK path through `from_gen`: an OOM that stayed untyped (a
/// `Backend(_)` still carrying the driver's rendered signature - e.g. a
/// cuBLAS alloc) is still caught, via `internal`'s text match.
#[test]
fn untyped_backend_oom_still_caught_via_from_gen() {
    let e = EngineError::from_gen(&crate::generator::GenError::Backend(
        "cublas alloc: DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into(),
    ));
    assert_eq!(
        e.class,
        ErrorClass::Overloaded,
        "untyped OOM still reclassified"
    );
    assert_eq!(e.code, Some("insufficient_memory"));
}

/// A non-OOM backend fault routed through `from_gen` stays a 500.
#[test]
fn typed_backend_fault_stays_internal() {
    let e = EngineError::from_gen(&crate::generator::GenError::Backend(
        "illegal address in attention kernel".into(),
    ));
    assert_eq!(e.class, ErrorClass::Internal);
}

/// The boundary classifier reads the driver's numeric result code: an
/// out-of-memory `DriverError` becomes the typed `GpuError::OutOfMemory`,
/// and any other code keeps its rendered text under `Driver`.
#[test]
#[cfg(feature = "cuda")]
fn from_driver_classifies_oom_by_code() {
    use cudarc::driver::{DriverError, sys::CUresult};
    let oom = crate::gpu::from_driver(DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY));
    assert!(
        matches!(oom, crate::gpu::GpuError::OutOfMemory),
        "code 2 -> typed OOM"
    );
    // Rendering any other code goes through cuGetErrorString, which needs
    // the driver library. The OOM arm above is decided by the code alone,
    // so that half holds on a box without a GPU; only this half skips.
    if !crate::cuda::driver_present() {
        eprintln!("SKIP: no CUDA driver here, the Driver(text) arm needs cuGetErrorString");
        return;
    }
    let other = crate::gpu::from_driver(DriverError(CUresult::CUDA_ERROR_INVALID_VALUE));
    assert!(
        matches!(other, crate::gpu::GpuError::Driver(_)),
        "other codes stay Driver(text)"
    );
}
