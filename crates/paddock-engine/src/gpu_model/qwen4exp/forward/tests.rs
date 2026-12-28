//! Unit tests of the walk's host-side sizing helpers.

use super::{grp_align_blocks, load_walk_rows, moe_sorted_capacity, piece_bound};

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

/// The pieces a read of rows `from..to` walks in.
fn pieces(walk_rows: usize, from: usize, to: usize) -> Vec<(usize, usize)> {
    let (mut a, mut out) = (from, Vec::new());
    while a < to {
        let b = to.min(piece_bound(walk_rows, a));
        assert!(b > a && b - a <= walk_rows, "a piece of {a}..{b}");
        out.push((a, b));
        a = b;
    }
    out
}

/// A read walks in pieces of a walk from its own first row: a cold prompt
/// at the absolute multiples it always split at, a resumed read that fits a
/// walk as one walk wherever it lies, and every piece boundary a KV page's.
#[test]
fn a_read_walks_in_pieces_from_its_first_row() {
    let w = 8192;
    // a cold prompt: the absolute multiples
    assert_eq!(
        pieces(w, 0, 20000),
        [(0, 8192), (8192, 16384), (16384, 20000)]
    );
    // and its re-send, resumed where its last walk began
    assert_eq!(pieces(w, 16384, 20000), [(16384, 20000)]);
    // a conversation's next turn resumes at a cut inside the last walk
    assert_eq!(pieces(w, 8176, 9446), [(8176, 9446)]);
    assert_eq!(pieces(w, 76736, 90403), [(76736, 84928), (84928, 90403)]);
    // a read from a row inside a page ends its pieces on page boundaries
    assert_eq!(pieces(w, 8183, 20000), [(8183, 16368), (16368, 20000)]);
    // a context under the lane's walk is one walk, whether or not it ends on
    // a page, and one under a page still is a page's rows
    assert_eq!(load_walk_rows(262144, 4096), 4096);
    assert_eq!(load_walk_rows(3000, 4096), 3008);
    assert_eq!(pieces(load_walk_rows(3000, 4096), 0, 3000), [(0, 3000)]);
    assert_eq!(load_walk_rows(8, 4096), 16);
    assert_eq!(pieces(load_walk_rows(8, 4096), 0, 8), [(0, 8)]);
    // the reads of a recorded agent session (opencode, 21 requests): resume
    // point and prompt length
    let session = [
        (0, 513),
        (0, 4005),
        (4000, 7051),
        (7040, 7830),
        (7824, 8189),
        (8176, 9446),
        (9440, 9610),
        (9600, 15482),
        (15472, 16244),
        (16240, 17014),
        (17008, 23393),
        (23392, 30697),
        (30688, 35573),
        (35568, 40099),
        (40096, 46255),
        (46240, 54845),
        (54832, 64796),
        (64784, 66275),
        (66272, 76743),
        (76736, 90403),
        (90400, 102664),
    ];
    let walks = |w: usize| -> usize {
        session
            .iter()
            .map(|&(from, to)| pieces(w, from, to).len())
            .sum()
    };
    // (split at the absolute multiples: 46 walks of 4096 rows, 33 of 8192)
    assert_eq!(walks(4096), 38);
    assert_eq!(walks(8192), 26);
}
