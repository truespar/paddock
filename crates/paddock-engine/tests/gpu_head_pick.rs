//! The best tokens of a walk's rows off the output head's copy in two bits
//! (slots 1227 and 1228) against the logits of the whole head: the same ids
//! and the same bits, in both formats a decode band streams a head in. And
//! what a speculative round leans on: a row's best are the same whatever rows
//! run beside it, each at a margin of its own, and a row the copy cannot tell
//! says so - also one whose margin asks for more ids than are read, which is
//! never trimmed.
//!
//! Gated on: CUDA device + a pack that elects the launch there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::{
    GpuExecutor, HEAD_PICKS, HeadCopy, PlaneWords, StreamPlane, bf16_to_b8, bf16_to_head_copy,
    bf16_to_nvf4,
};

/// The one width of a row the launch takes.
const K: usize = 2048;
const VOCAB: usize = 8192;
/// Rows of the checks: more than a launch's 32.
const N: usize = 40;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 33) as f64 / (1u64 << 31) as f64
}

/// `n` numbers of a normal distribution of deviation `sd`.
fn normal(seed: u64, n: usize, sd: f64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n)
        .map(|_| {
            let (u, v) = (lcg(&mut s).max(1e-12), lcg(&mut s));
            ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos() * sd) as f32
        })
        .collect()
}

/// An output head's bf16 bytes: every output off zero by the same vector, as a
/// trained head's are.
fn head() -> Vec<u8> {
    head_with(|_| false)
}

/// [`head`] with the outputs `near` names off zero by a second vector too,
/// [`DIRECTION`]: a row along it finds them all close to its best.
fn head_with(near: impl Fn(usize) -> bool) -> Vec<u8> {
    let (mean, along) = (normal(3, K, 0.02), normal(DIRECTION, K, 0.02));
    normal(5, VOCAB * K, 0.02)
        .iter()
        .enumerate()
        .flat_map(|(i, w)| {
            let w = w + mean[i % K] + if near(i / K) { along[i % K] } else { 0.0 };
            half::bf16::from_f32(w).to_le_bytes()
        })
        .collect()
}

/// The seed of the vector [`head_with`] sets its outputs off by.
const DIRECTION: u64 = 7;

/// Rows whose logits stand about the mean output's by a deviation of 4.
fn rows() -> Vec<f32> {
    normal(9, N * K, 4.0 / (0.02 * (K as f64).sqrt()))
}

/// The best of the rows `x` over the first `vocab` outputs, a row's 64 as (id,
/// logit bits), all at one margin.
fn best(
    e: &GpuExecutor,
    copy: &HeadCopy,
    words: PlaneWords<'_>,
    x: &[f32],
    (vocab, margin): (usize, u8),
) -> Vec<Vec<(u32, u32)>> {
    best_at(e, copy, words, x, (vocab, &vec![margin; x.len() / K]))
}

/// [`best`] at a margin a row.
fn best_at(
    e: &GpuExecutor,
    copy: &HeadCopy,
    words: PlaneWords<'_>,
    x: &[f32],
    (vocab, margins): (usize, &[u8]),
) -> Vec<Vec<(u32, u32)>> {
    let n = margins.len();
    let mut room = e.head_pick_room(copy).unwrap();
    let mut out = e.to_device_u32(&vec![7; n * HEAD_PICKS * 2]).unwrap();
    let x = e.to_device(x).unwrap();
    // twice: the second finds the room as the first left it
    for _ in 0..2 {
        e.head_pick(copy, words, &x, vocab, margins, &mut out, &mut room)
            .unwrap();
    }
    e.to_host_u32_len(&out, n * HEAD_PICKS * 2)
        .unwrap()
        .chunks(HEAD_PICKS * 2)
        .map(|row| {
            row.as_chunks::<2>()
                .0
                .iter()
                .map(|p| (p[0], p[1]))
                .collect()
        })
        .collect()
}

/// Each row's (id, logit) off the whole head's logits, best first, ids up
/// among equals.
fn ranked(e: &GpuExecutor, words: PlaneWords<'_>, x: &[f32], vocab: usize) -> Vec<Vec<(u32, f32)>> {
    let n = x.len() / K;
    let mut y = e.to_device(&vec![0.0f32; n * vocab]).unwrap();
    let x = e.to_device(x).unwrap();
    let mut rooms = e.stream_rooms().unwrap();
    let planes = &mut [StreamPlane {
        plane: words,
        rows: vocab,
        y: &mut y,
    }];
    e.nvf4_gemm_stream(planes, &x, n, &mut rooms).unwrap();
    e.to_host(&y)
        .unwrap()
        .chunks(vocab)
        .map(|row| {
            let mut v: Vec<(u32, f32)> = (0..).zip(row.iter().copied()).collect();
            v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            v
        })
        .collect()
}

/// `check` over the head in each of its two formats.
fn in_both_formats(check: impl Fn(&GpuExecutor, &HeadCopy, PlaneWords<'_>, &str)) {
    in_both_formats_of(&head(), check);
}

/// `check` over the head `raw` in each of its two formats.
fn in_both_formats_of(raw: &[u8], check: impl Fn(&GpuExecutor, &HeadCopy, PlaneWords<'_>, &str)) {
    let Some(e) = common::gpu() else {
        return;
    };
    if !e.head_pick_takes(K, VOCAB) {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the launch
        if e.has_head_pick() {
            common::gb10_only(&e, "the head's best rows (slot 1228)");
        } else {
            common::missing("pack has no head's best rows (slots 1227 - 1228; rebuild packs/cuda)");
        }
        return;
    }
    let image = bf16_to_head_copy(raw, K).unwrap();
    let copy = e.head_copy_upload(&image, K, VOCAB).unwrap();
    let (codes, exps, scale2) = bf16_to_b8(raw, K).unwrap();
    let b8 = e.b8_upload(&codes, &exps, scale2, VOCAB, K).unwrap();
    check(&e, &copy, b8.words(), "b8");
    let (packed, scales, scale2) = bf16_to_nvf4(raw, K, true).unwrap();
    let nv4 = e.nvf4_upload(&packed, &scales, scale2, VOCAB, K).unwrap();
    check(&e, &copy, nv4.words().unwrap(), "nvfp4");
}

/// What a row the copy cannot tell gets: no id, and -inf.
fn none() -> Vec<(u32, u32)> {
    vec![(u32::MAX, f32::NEG_INFINITY.to_bits()); HEAD_PICKS]
}

/// Each row's best at the widest margin the copy tells it at, and that margin.
fn widest(
    e: &GpuExecutor,
    copy: &HeadCopy,
    words: PlaneWords<'_>,
    x: &[f32],
    vocab: usize,
) -> Vec<(u8, Vec<(u32, u32)>)> {
    let mut found = vec![None; x.len() / K];
    for margin in (1..=31).rev() {
        let got = best(e, copy, words, x, (vocab, margin));
        for (f, g) in found.iter_mut().zip(got) {
            if f.is_none() && g != none() {
                *f = Some((margin, g));
            }
        }
        if found.iter().all(Option::is_some) {
            break;
        }
    }
    (0..)
        .zip(found)
        .map(|(r, f)| f.unwrap_or_else(|| panic!("{vocab} outputs: row {r} told at no margin")))
        .collect()
}

#[test]
fn a_rows_best_are_the_whole_heads() {
    in_both_formats(|e, copy, words, name| {
        let x = rows();
        // the copy puts these rows' logits a tenth low, give or take a logit
        // or more, and a row's 64th stands four to ten under its best: at the
        // widest margin the copy tells a row at, up to 1024 ids, a row of 4096
        // outputs has all 64 read with room to spare, one of 8192 its 16
        // best (a host model of the copy and the screen)
        for (vocab, sure) in [(VOCAB, 16), (4096, HEAD_PICKS)] {
            let all = ranked(e, words, &x, vocab);
            for (r, ((margin, got), all)) in widest(e, copy, words, &x, vocab)
                .iter()
                .zip(&all)
                .enumerate()
            {
                let at = format!("{name}, {vocab} outputs, row {r} at a margin of {margin}");
                let want: Vec<(u32, u32)> = all.iter().map(|p| (p.0, p.1.to_bits())).collect();
                assert_eq!(got[..sure], want[..sure], "{at}");
                // and whatever else is read has the head's own bits, in order
                let mut bits = vec![0; vocab];
                for p in &want {
                    bits[p.0 as usize] = p.1;
                }
                for (i, p) in got.iter().enumerate() {
                    assert_eq!(p.1, bits[p.0 as usize], "{at}: id {} at {i}", p.0);
                }
                assert!(
                    got.is_sorted_by(|a, b| {
                        let (a1, b1) = (f32::from_bits(a.1), f32::from_bits(b.1));
                        a1 > b1 || (a1 == b1 && a.0 < b.0)
                    }),
                    "{at}: out of order"
                );
            }
        }
    });
}

/// A row the copy would have to read more ids of than it reads - more than
/// 1024 within its margin, or a margin that reaches under the ids it keeps
/// apart - says it cannot tell: the copy never trims what was asked for.
#[test]
fn a_row_with_more_in_its_margin_than_are_read_says_so() {
    // a quarter of the outputs along one direction: rows along it find 2048
    // ids some sixteen logits over the mean and within four of each other,
    // the others five under it
    let along = normal(DIRECTION, K, 0.02);
    let x: Vec<f32> = (0..5)
        .flat_map(|r| {
            let off = normal(11 + r, K, 0.5);
            along
                .iter()
                .zip(off)
                .map(|(a, o)| 26.0 * a + o)
                .collect::<Vec<_>>()
        })
        .collect();
    in_both_formats_of(
        &head_with(|o| o.is_multiple_of(4)),
        |e, copy, words, name| {
            // a logit under the best holds a few hundred: the copy tells these rows
            let close = best(e, copy, words, &x, (VOCAB, 1));
            for (r, g) in close.iter().enumerate() {
                assert!(*g != none(), "{name}: row {r} at a margin of 1");
            }
            // eight hold all 2048, while the 64th's bin fits
            let wide = best(e, copy, words, &x, (VOCAB, 8));
            for (r, g) in wide.iter().enumerate() {
                assert!(*g == none(), "{name}: row {r} at a margin of 8");
            }
        },
    );
    in_both_formats(|e, copy, words, name| {
        // a best some sixteen over the mean: 31 logits reach far under LOW
        let got = best(e, copy, words, &rows(), (VOCAB, 31));
        for (r, g) in got.iter().enumerate() {
            assert!(*g == none(), "{name}: row {r} at a margin of 31");
        }
    });
}

#[test]
fn a_rows_best_do_not_depend_on_the_rows_beside_it() {
    in_both_formats(|e, copy, words, name| {
        let x = rows();
        let all = best(e, copy, words, &x, (VOCAB, 8));
        for (r0, n) in [
            (0, 1),
            (39, 1),
            (3, 2),
            (5, 8),
            (11, 9),
            (2, 17),
            (7, 25),
            (1, 31),
        ] {
            let got = best(e, copy, words, &x[r0 * K..][..n * K], (VOCAB, 8));
            assert!(got == all[r0..][..n], "{name}: {n} rows from {r0} on");
        }
        for sms in [1, 5, 24] {
            e.lane_share(sms, 0, false).unwrap();
            let got = best(e, copy, words, &x, (VOCAB, 8));
            e.lane_share(0, 0, false).unwrap();
            assert!(got == all, "{name}: {sms} SMs pick others");
        }
    });
}

/// Rows of two margins in turns, the other way round from a launch's 32 on: each
/// has the best that its own margin finds.
#[test]
fn each_row_has_a_margin_of_its_own() {
    in_both_formats(|e, copy, words, name| {
        let x = rows();
        let of = [1, 8].map(|margin| best(e, copy, words, &x, (VOCAB, margin)));
        // eight logits read some ids of most rows' 64 that one leaves out, so
        // rows of either margin tell the two apart in the first launch, and
        // some do in the second
        let apart = |rows: std::ops::Range<usize>| rows.filter(|&r| of[0][r] != of[1][r]).count();
        let (first, second) = (apart(0..32), apart(32..N));
        assert!(
            first > 16 && second > 0,
            "{name}: {first} and {second} rows differ by their margin"
        );
        let at = |r: usize| (r + r / 32) % 2;
        let margins: Vec<u8> = (0..N).map(|r| [1, 8][at(r)]).collect();
        let got = best_at(e, copy, words, &x, (VOCAB, &margins));
        for (r, g) in got.iter().enumerate() {
            assert!(*g == of[at(r)][r], "{name}: row {r} at {}", margins[r]);
        }
    });
}

#[test]
fn a_row_the_copy_cannot_tell_says_so() {
    in_both_formats(|e, copy, words, name| {
        // no output stands above the mean one for a row of zeros
        let mut x = rows()[..3 * K].to_vec();
        let alone = best(e, copy, words, &x, (VOCAB, 8));
        x[K..2 * K].fill(0.0);
        let got = best(e, copy, words, &x, (VOCAB, 8));
        assert!(got[1] == none(), "{name}: the row of zeros");
        assert!(
            got[0] == alone[0] && got[2] == alone[2],
            "{name}: its neighbours"
        );
    });
}
