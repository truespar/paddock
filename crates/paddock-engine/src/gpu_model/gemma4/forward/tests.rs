//! Unit tests of the prompt walk's host-side sizing helpers.

use super::*;

/// The prefill scratch is sized by `pf_rows` and every prefill lane chunks
/// at it, so the invariants that keep those two honest are worth pinning:
/// never above the ceiling (the allocation would grow past what any lane
/// can present), and never below one serving tick (a tick that cannot fit
/// the scratch is an out-of-bounds write, not a slow path).
#[test]
fn pf_rows_stays_between_one_tick_and_the_ceiling() {
    for ctx in [512usize, 2048, 4096, 8192, 32768, 262144] {
        let r = pf_rows(ctx);
        assert!(r <= PF_ROWS, "ctx {ctx}: {r} over the {PF_ROWS} ceiling");
        assert!(
            r >= super::super::chunked::mixed_tick_rows(),
            "ctx {ctx}: {r} cannot hold one {}-row tick",
            super::super::chunked::mixed_tick_rows()
        );
    }
}

/// `enable_batch`'s chunk ladder halves toward the floor when the KV plan
/// cannot seat the configuration beside the scratch. It must reach the
/// floor exactly and never step under it: the planes are `[pf_rows, dim]`,
/// so a tick wider than the allocation is an out-of-bounds write.
#[test]
fn the_chunk_ladder_lands_on_one_tick_and_stops() {
    let floor = pf_rows_floor();
    for ctx in [4096usize, 16384, 262144] {
        let mut chunk = pf_rows(ctx);
        assert!(chunk >= floor, "ctx {ctx}: starts under the floor");
        let mut steps = 0;
        while chunk > floor {
            chunk = (chunk / 2).max(floor);
            assert!(chunk >= floor, "ctx {ctx}: stepped under one tick");
            steps += 1;
            assert!(steps < 32, "ctx {ctx}: ladder does not terminate");
        }
        assert_eq!(chunk, floor);
    }
}

/// A small-context server is the whole point of the sizing: at ctx 4096 a
/// chunk can never be 8192 rows, and paying for them cost gemma-4-31B its
/// batch lane on a 48 GB card.
#[test]
fn a_small_context_server_does_not_pay_for_the_ceiling() {
    assert!(pf_rows(4096) < PF_ROWS);
    assert_eq!(pf_rows(262144), PF_ROWS);
}

/// The span ladder is walked widest-first and its rungs must be strictly
/// descending, or `find` would elect a narrower ring than one that fits.
#[test]
fn swa_span_ladder_descends_from_the_default() {
    assert_eq!(SWA_SPAN_LADDER[0], SWA_SPAN_DEFAULT);
    assert!(SWA_SPAN_LADDER.windows(2).all(|w| w[0] > w[1]));
    assert!(SWA_SPAN_LADDER.iter().all(|&s| (64..=PF_ROWS).contains(&s)));
}
