//! Unit tests of the walk's host-side sizing helpers.

use super::{grp_align_blocks, moe_sorted_capacity};

/// The sorted arrays hold every group size the election can pick, at
/// every walk height - and the old 8 x 8 sizing did not (the 4096-row
/// walk that overran it on the Flash-Next lane, 10 routed of 512).
#[test]
fn moe_sorted_capacity_covers_every_group() {
    let (k, e) = (10usize, 512usize);
    for rows in [1usize, 7, 64, 511, 1024, 2048, 4095, 4096, 8192] {
        let pairs = rows * k;
        for bm in [8usize, 16] {
            let need = grp_align_blocks(pairs, e, bm) * bm;
            assert!(
                moe_sorted_capacity(pairs, e) >= need,
                "{rows} rows at bm {bm}"
            );
        }
    }
    let pairs = 4096 * k;
    assert!(grp_align_blocks(pairs, e, 8) * 8 < grp_align_blocks(pairs, e, 16) * 16);
}
