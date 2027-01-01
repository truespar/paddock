//! The tensor-parallel link (slots 1178 to 1181) between two GPUs: sums,
//! gathers and the row-dealt halves of a sum against the host's own
//! arithmetic, bit for bit and on both ranks, over sizes that change from call
//! to call; and a rank whose peer is gone.
//!
//! Needs two GPUs of one kind that reach each other's memory.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Arc, Mutex, MutexGuard};

use paddock_engine::gpu::{GpuExecutor, TpWire, tp_link, tp_rows};

/// The two cards, linked. One test at a time: of two links between the same
/// cards, each could hold one card waiting for a rank that is queued behind
/// the other.
fn pair() -> Option<(Vec<Arc<GpuExecutor>>, MutexGuard<'static, ()>)> {
    static CARDS: Mutex<()> = Mutex::new(());
    let pack = common::pack()?;
    let held = CARDS.lock().unwrap_or_else(|e| e.into_inner());
    let two: Result<Vec<_>, _> = (0..2)
        .map(|o| GpuExecutor::with_pack(o, Some(&pack)))
        .collect();
    let Ok(two) = two else {
        common::not_on_this_device("a second GPU");
        return None;
    };
    tp_link(&two.iter().collect::<Vec<_>>()).unwrap();
    Some((two.into_iter().map(Arc::new).collect(), held))
}

/// Values whose sum rounds, some of them denormal, zero or negative zero.
fn value(rank: usize, call: usize, i: usize) -> f32 {
    let x = (i.wrapping_mul(2_654_435_761) ^ (call * 977 + rank * 31)) as u32;
    match x % 97 {
        0 => -0.0,
        1 => 1.0e-41,
        _ => f32::from_bits((x & 0x807f_ffff) | ((110 + x % 30) << 23)),
    }
}

fn on_ranks(two: &[Arc<GpuExecutor>], f: impl Fn(usize, &GpuExecutor) + Sync) {
    std::thread::scope(|s| {
        for (r, e) in two.iter().enumerate() {
            let f = &f;
            s.spawn(move || f(r, e));
        }
    });
}

#[test]
fn sums_and_gathers_are_the_hosts_bits_on_both_ranks() {
    let Some((two, _held)) = pair() else { return };
    on_ranks(&two, |rank, e| {
        // one value, a unit's edges, a hidden row, a walk, several pieces
        let sizes = [
            1, 2, 3, 4, 767, 768, 769, 2048, 3072, 50_000, 98_300, 98_304, 196_608, 786_432,
            786_433, 2_100_001,
        ];
        for call in 0..sizes.len() * 24 {
            let n = sizes[(call * 5) % sizes.len()];
            let part: Vec<f32> = (0..n).map(|i| value(rank, call, i)).collect();
            let mut y = e.to_device(&part).unwrap();
            let half = call % 2 == 1;
            let wire = if half { TpWire::F16 } else { TpWire::F32 };
            let sent = |v: f32| {
                if half {
                    half::f16::from_f32(v).to_f32()
                } else {
                    v
                }
            };
            e.tp_reduce(&mut y, n, wire).unwrap();
            let got = e.to_host(&y).unwrap();
            for (i, g) in got.iter().enumerate() {
                let want = sent(value(0, call, i)) + sent(value(1, call, i));
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "rank {rank} call {call} n {n} [{i}]"
                );
            }
            if call % 3 == 0 {
                let (rows, w) = (1 + call % 7, [1 + n % 4099, 1 + n % 3001]);
                let part: Vec<f32> = (0..rows * w[rank]).map(|i| value(rank, call, i)).collect();
                let part = e.to_device(&part).unwrap();
                let total = w[0] + w[1];
                let mut y = e.alloc(rows * total).unwrap();
                e.tp_gather(&part, &mut y, rows, &w.map(|v| v as u32))
                    .unwrap();
                for (i, g) in e.to_host(&y).unwrap().iter().enumerate() {
                    let (row, col) = (i / total, i % total);
                    let want = if col < w[0] {
                        value(0, call, row * w[0] + col)
                    } else {
                        value(1, call, row * w[1] + col - w[0])
                    };
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "rank {rank} gather {call} [{i}]"
                    );
                }
            }
        }
        let l = e.tp().unwrap();
        l.check().unwrap();
        for i in 0..100u64 {
            let mine = 1000 + i * 7 + rank as u64 * (i % 5);
            assert_eq!(e.tp_agree_min(mine).unwrap(), 1000 + i * 7);
        }
    });
}

#[test]
fn dealt_rows_are_the_hosts_bits_on_both_ranks() {
    let Some((two, _held)) = pair() else { return };
    on_ranks(&two, |rank, e| {
        for call in 0..160 {
            // from one row (the second rank has none) to several pieces
            let n = [1, 2, 3, 255, 256, 257, 777, 2049][(call * 3) % 8];
            let width = [2, 6, 1024, 2048][(call / 8) % 4];
            let rows = if call % 5 == 4 {
                // any two runs that cover the rows, not only an even deal
                vec![0..n / 3, n / 3..n]
            } else {
                tp_rows(n, 2)
            };
            let (mine, half) = (rows[rank].clone(), call % 2 == 1);
            let wire = if half { TpWire::F16 } else { TpWire::F32 };
            let sent = |v: f32| match half {
                true => half::f16::from_f32(v).to_f32(),
                false => v,
            };
            let part: Vec<f32> = (0..n * width).map(|i| value(rank, call, i)).collect();
            let x = e.to_device(&part).unwrap();
            // the ends of the planes must stay as they were
            let mut sum = e.to_device(&vec![7.5; mine.len() * width + 5]).unwrap();
            e.tp_scatter(&x, &mut sum, &rows, width, wire).unwrap();
            let got = e.to_host(&sum).unwrap();
            let (got, tail) = got.split_at(mine.len() * width);
            assert_eq!(tail, [7.5; 5]);
            for (j, g) in got.iter().enumerate() {
                let i = mine.start * width + j;
                let want = sent(value(0, call, i)) + sent(value(1, call, i));
                assert_eq!(g.to_bits(), want.to_bits(), "rank {rank} deal {call} [{i}]");
            }
            // back together: what each rank kept, at its place on both
            let kept: Vec<f32> = part[mine.start * width..mine.end * width].to_vec();
            let mut all = e.to_device(&vec![7.5; n * width + 5]).unwrap();
            if kept.is_empty() {
                let none = e.alloc(1).unwrap();
                e.tp_spread(&none, &mut all, &rows, width, wire).unwrap();
            } else {
                let kept = e.to_device(&kept).unwrap();
                e.tp_spread(&kept, &mut all, &rows, width, wire).unwrap();
            }
            let owner = |i: usize| usize::from(i / width >= rows[1].start);
            let got = e.to_host(&all).unwrap();
            let (got, tail) = got.split_at(n * width);
            assert_eq!(tail, [7.5; 5]);
            for (i, g) in got.iter().enumerate() {
                let want = sent(value(owner(i), call, i));
                assert_eq!(g.to_bits(), want.to_bits(), "rank {rank} join {call} [{i}]");
            }
            // in place and bit for bit, a rank's rows starting at the front
            let mut plane = vec![7.5; n * width];
            plane[..mine.len() * width]
                .copy_from_slice(&part[mine.start * width..mine.end * width]);
            let mut plane = e.to_device(&plane).unwrap();
            let mut spare = e.alloc((mine.len() * width).max(1)).unwrap();
            e.tp_spread_within(&mut plane, &mut spare, &rows, width)
                .unwrap();
            for (i, g) in e.to_host(&plane).unwrap().iter().enumerate() {
                let want = value(owner(i), call, i);
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "rank {rank} within {call} [{i}]"
                );
            }
        }
        e.tp().unwrap().check().unwrap();
    });
}

/// The rows a walk hands on in groups, over the copy engines, are those its
/// link's own kernels land: every group's sum, each rank's rows and their
/// bf16 copy, whatever the split of the rows and with work between that
/// depends on the row.
#[test]
fn rows_that_cross_in_groups_are_the_links_bits() {
    let Some((two, _held)) = pair() else { return };
    const W: usize = 2048;
    if two[0].tp_deal(&tp_rows(2, 2), W, 1).is_none() {
        common::not_on_this_device("rows over the copy engines");
        return;
    }
    on_ranks(&two, |rank, e| {
        for (call, &n) in [2048, 1, 3, 257, 700, 2047, 4096, 512, 2, 1024]
            .iter()
            .cycle()
            .take(60)
            .enumerate()
        {
            let (rows, groups) = (tp_rows(n, 2), 1 + call % 4);
            let mine = rows[rank].clone();
            let part: Vec<f32> = (0..n * W).map(|i| value(rank, call, i)).collect();
            let mut x = e.to_device(&part).unwrap();
            let blank = |rows: usize| e.to_device(&vec![7.0f32; rows * W]).unwrap();
            let own = mine.len().max(1);

            // the link's own kernels, the "work" one scale a row group cannot see
            let (mut sum, mut want) = (blank(own), blank(n));
            e.tp_scatter(&x, &mut sum, &rows, W, TpWire::F16).unwrap();
            let work = |rows: &mut _, n: usize| match n {
                0 => (), // a launch of nothing is refused
                n => e.scale(rows, 1.5, n * W).unwrap(),
            };
            work(&mut sum, mine.len());
            e.tp_spread(&sum, &mut want, &rows, W, TpWire::F16).unwrap();

            let d = e.tp_deal(&rows, W, groups).unwrap();
            let (mut got_sum, mut got) = (blank(own), blank(n));
            let mut got16 = e.stream_alloc_bf16(n * W).unwrap();
            e.tp_send_sums(&d, &x).unwrap();
            for g in 0..groups {
                e.tp_fold(&d, g, &x, &mut got_sum).unwrap();
                let of = d.of(rank, g);
                let mut rows = e.plane_part(&mut got_sum, of.start * W);
                work(&mut rows, of.len());
                if !of.is_empty() {
                    let mut out = e.tp_rows_out(&d, g).unwrap();
                    e.convert_f32_f16(&rows, &mut out, of.len() * W).unwrap();
                }
                drop(rows);
                e.tp_send_rows(&d, g).unwrap();
            }
            e.tp_land(&d, Some(&mut got), Some(&mut got16)).unwrap();
            // the sums' plane is free once the rows have landed
            e.scale(&mut x, 0.0, n * W).unwrap();
            let mut want16 = e.stream_alloc_bf16(n * W).unwrap();
            e.convert_f32_bf16(&want, &mut want16, n * W).unwrap();

            let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let what = format!("rank {rank}, call {call}: {n} rows in {groups} groups");
            let sums = |s| bits(e.to_host_len(s, mine.len() * W).unwrap());
            assert!(sums(&got_sum) == sums(&sum), "{what}: the sums");
            // my own rows are the caller's to place: left as they were
            let (a, mut b) = (e.to_host(&got).unwrap(), e.to_host(&want).unwrap());
            b[mine.start * W..mine.end * W].fill(7.0);
            assert!(bits(a) == bits(b), "{what}: the rows");
            let (mut a, mut b) = (
                e.stream.clone_dtoh(&got16).unwrap(),
                e.stream.clone_dtoh(&want16).unwrap(),
            );
            for v in [&mut a, &mut b] {
                v[mine.start * W..mine.end * W].fill(half::bf16::ONE);
            }
            assert!(a == b, "{what}: their bf16 copy");
        }
    });
}

#[test]
fn a_rank_whose_peer_is_gone_is_released_and_says_so() {
    let Some((two, _held)) = pair() else { return };
    let e = &two[0];
    let mut y = e.to_device(&[1.0f32; 3000]).unwrap();
    let t0 = std::time::Instant::now();
    e.tp_reduce(&mut y, 3000, TpWire::F32).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    two[1].tp().unwrap().abandon();
    e.synchronize().unwrap();
    assert!(
        t0.elapsed().as_secs() < 5,
        "the wait outlived the stop request"
    );
    assert!(e.tp().unwrap().check().is_err());
    assert!(e.tp_agree_min(1).is_err());
}
