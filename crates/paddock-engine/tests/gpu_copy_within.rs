//! `GpuExecutor::copy_within`: a copy between two ranges of one allocation,
//! either range the lower one, lands the source's elements there and changes
//! nothing else; ranges that overlap or run past the allocation are an error
//! that leaves the buffer as it was. The MTP head's fork copies take it.
//!
//! Gated on: a CUDA device.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

#[test]
fn a_copy_within_one_buffer_lands_its_range_alone() {
    let Some(e) = common::gpu() else {
        return;
    };
    let host: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let mut buf = e.to_device(&host).expect("upload");
    let mut want = host.clone();
    // the source below the destination, above it, and the two side by side
    for (src, dst, len) in [
        (10usize, 50usize, 20usize),
        (60, 5, 20),
        (30, 40, 10),
        (40, 30, 10),
    ] {
        e.copy_within(&mut buf, src, dst, len).expect("copy");
        want.copy_within(src..src + len, dst);
        assert_eq!(
            e.to_host(&buf).expect("read back"),
            want,
            "{len} from {src} to {dst}"
        );
    }
    e.copy_within(&mut buf, 0, 99, 0).expect("an empty copy");
    // overlapping either way, the same range, past the end either way
    for (src, dst, len) in [
        (10usize, 20usize, 20usize),
        (20, 10, 20),
        (5, 5, 5),
        (90, 0, 20),
        (0, 90, 20),
    ] {
        assert!(
            e.copy_within(&mut buf, src, dst, len).is_err(),
            "{len} from {src} to {dst} is no copy within the buffer"
        );
    }
    assert_eq!(
        e.to_host(&buf).expect("read back"),
        want,
        "a refused copy changed the buffer"
    );
}
