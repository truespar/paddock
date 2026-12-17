//! A prompt walk's routed experts and the tail of their layer in one call
//! (slots 1206 and 1207, `GpuExecutor::nvf4_moe_walk`):
//!
//! - its rows are the sums of what the calibrated pair (slots 1084 and 408)
//!   makes of a token's picks, taken here in f64, and the shared expert's rows
//!   under their gate, to within the rows' halves and the sums' own grid;
//! - a token's row has the same bits in every walk: of one token, of
//!   thousands, its blocks of tokens holding others in another order, the
//!   launch's blocks staying or giving way, the room used before.
//!
//! Synthetic planes at Qwen4-35B-A3B's expert shape (2048 -> 512 -> 2048,
//! top-8), trimmed in expert count; the routing is skewed, so that some experts
//! fill several blocks of 64 and some hardly one.

mod common;

use half::f16;
use paddock_engine::gpu::{GpuExecutor, MoeWalkRows, Nvf4MoePlane};
use std::ops::Range;

const EXPERTS: usize = 48;
const H: usize = 2048;
const FF: usize = 512;
const PICKS: usize = 8;
/// The walk all others are held against: long enough for its blocks to ask for
/// as many chunks ahead as their ring holds, which walks of half the rows and
/// of fewer do not.
const TOKENS: usize = 6400;
/// Those of it the pair runs, whose picks' outputs are 64 KB a token.
const PAIRED: usize = 900;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

/// in 0..1
fn unit(s: &mut u64) -> f32 {
    lcg(s) as f32 / (1u64 << 31) as f32
}

fn plane(exec: &GpuExecutor, mut seed: u64, out: usize, inputs: usize) -> Nvf4MoePlane {
    let words: Vec<u8> = (0..EXPERTS * out * inputs / 2)
        .map(|_| lcg(&mut seed) as u8)
        .collect();
    // e4m3 scales from 1/2 to 1
    let scales: Vec<u8> = (0..EXPERTS * out * inputs / 16)
        .map(|_| 0x30 | (lcg(&mut seed) as u8 & 7))
        .collect();
    exec.nvf4_moe_upload(&words, &scales, &[1.0; EXPERTS], EXPERTS, out, inputs)
        .expect("plane")
}

/// The layer's inputs, on the host.
struct Given {
    idx: Vec<u32>,
    weight: Vec<f32>,
    x: Vec<f32>,
    shared: Vec<f16>,
    gates: Vec<f32>,
}

fn given() -> Given {
    let mut s = 41u64;
    let (mut idx, mut weight) = (Vec::new(), Vec::new());
    for _ in 0..TOKENS {
        let mut picked: Vec<u32> = Vec::with_capacity(PICKS);
        while picked.len() < PICKS {
            let u = unit(&mut s);
            let e = ((u * u * EXPERTS as f32) as u32).min(EXPERTS as u32 - 1);
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        idx.extend(picked);
        let w: Vec<f32> = (0..PICKS).map(|_| 0.05 + unit(&mut s)).collect();
        let all: f32 = w.iter().sum();
        weight.extend(w.iter().map(|v| v / all));
    }
    Given {
        idx,
        weight,
        x: (0..TOKENS * H).map(|_| unit(&mut s) - 0.5).collect(),
        shared: (0..TOKENS * H)
            .map(|_| f16::from_f32(8.0 * unit(&mut s) - 4.0))
            .collect(),
        gates: (0..TOKENS).map(|_| 6.0 * unit(&mut s) - 3.0).collect(),
    }
}

#[test]
fn a_walks_rows_are_the_pairs_sums_in_any_walk() {
    let Some(exec) = common::gpu() else {
        return;
    };
    let shape = (H, FF, EXPERTS, PICKS);
    let room = exec.nvf4_moe_walk_room(TOKENS, shape).expect("room");
    let Some(mut room) = room.filter(|_| exec.has_nvf4_moe_gu_swiglu_bs_gs()) else {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the walk
        let in_pack = exec.has_nvf4_moe_gu_swiglu_bs_gs()
            && exec.kernels().is_ok_and(|k| {
                k.nvf4_moe_walk.is_some()
                    && k.moe_align_bm.is_some()
                    && k.nvf4_moe_walk_room.is_some()
            });
        if in_pack {
            common::gb10_only(&exec, "experts by blocks that stay (slots 1206 / 1207)");
        } else {
            common::missing(
                "pack has no experts by blocks that stay (slots 1206 / 1207; rebuild packs/cuda)",
            );
        }
        return;
    };
    exec.l2_stay_half();
    let planes = [
        plane(&exec, 11, FF, H),
        plane(&exec, 13, FF, H),
        plane(&exec, 17, H, FF),
    ];
    let [gate, up, down] = &planes;
    let gs_in = 2000.0f32;
    let per = |f: &dyn Fn(f32) -> f32| {
        let v: Vec<f32> = (0..EXPERTS).map(|e| f(e as f32)).collect();
        exec.to_device(&v).expect("globals")
    };
    let gate_s2 = per(&|e| (0.04 + 0.002 * e) / gs_in);
    let up_s2 = per(&|e| (0.09 - 0.001 * e) / gs_in);
    let mid = per(&|e| 40.0 + 3.0 * e);
    let down_s2 = per(&|e| (0.3 + 0.01 * e) / (40.0 + 3.0 * e));
    let g = given();
    let nvfp4 = |x: &[f32]| {
        let mut codes = exec.alloc_i8(x.len() / 2).expect("codes");
        let mut scales = exec.alloc_u8(x.len() / 16).expect("scales");
        let x16 = exec.to_device(x).expect("x");
        exec.quantize_nvf4_gs(&x16, &mut codes, &mut scales, x.len(), gs_in)
            .expect("quantize_nvf4_gs");
        (codes, scales)
    };

    // the walk of the tokens `at`, its blocks leaving after `stay` tasks (0:
    // none does), into a plane that has a row more
    let mut walk = |at: Range<usize>, stay: usize| -> Vec<f16> {
        let n = at.len();
        exec.lane_share(0, stay, false).expect("lane_share");
        let picks = at.start * PICKS..at.end * PICKS;
        let idx = exec.to_device_u32(&g.idx[picks.clone()]).expect("idx");
        let weight = exec.to_device(&g.weight[picks]).expect("weight");
        let (codes, scales) = nvfp4(&g.x[at.start * H..at.end * H]);
        let shared = exec
            .f16_to_device(&g.shared[at.start * H..at.end * H])
            .expect("shared");
        // the gates as the last of a router's three rows
        let gates: Vec<f32> = g.gates[at.clone()]
            .iter()
            .flat_map(|&v| [f32::NAN, f32::NAN, v])
            .collect();
        let gates = exec.to_device(&gates).expect("gates");
        let mut out = exec
            .f16_to_device(&vec![f16::NAN; (n + 1) * H])
            .expect("out");
        let rows = MoeWalkRows {
            picks: (&idx, &weight),
            x: (&codes, &scales),
            shared: &shared,
            gates: (&gates, 2, 3),
        };
        exec.nvf4_moe_walk(
            [(gate, &gate_s2), (up, &up_s2), (down, &down_s2)],
            &mid,
            &rows,
            &mut out,
            &mut room,
            n,
        )
        .expect("nvf4_moe_walk");
        let mut out = exec.to_host_f16_len(&out, (n + 1) * H).expect("rows");
        let behind = out.split_off(n * H);
        assert!(behind.iter().all(|v| v.is_nan()), "{at:?}: wrote past it");
        out
    };
    let whole = walk(0..TOKENS, 0);

    // the pair, in blocks of 32: `part[token][pick][H]`
    let pairs = PAIRED * PICKS;
    let nb = (pairs + EXPERTS * 31).div_ceil(32).min(pairs);
    let idx = exec.to_device_u32(&g.idx[..pairs]).expect("idx");
    let weight = exec.to_device(&g.weight[..pairs]).expect("weight");
    let (codes, scales) = nvfp4(&g.x[..PAIRED * H]);
    let mut row = exec.alloc_u32(nb * 32).expect("row");
    let mut slot = exec.alloc_u32(nb * 32).expect("slot");
    let mut expert = exec.alloc_u32(nb).expect("expert");
    exec.moe_align(
        &idx,
        &mut row,
        &mut slot,
        &mut expert,
        PAIRED,
        PICKS,
        EXPERTS,
        nb,
    )
    .expect("moe_align");
    let mut fq = exec.alloc_u8(nb * 32 * FF / 2).expect("fq");
    let mut fs = exec.alloc_u8(nb * 32 * FF / 16).expect("fs");
    exec.nvf4_moe_gu_swiglu_bs_gs(
        gate,
        up,
        (&gate_s2, &up_s2, &mid),
        &row,
        &expert,
        (&codes, &scales),
        (&mut fq, &mut fs),
        nb,
        0,
    )
    .expect("gate|up");
    let mut part = exec.alloc(pairs * H).expect("part");
    exec.nvf4_moe_down_bs_cal_at(
        down,
        &down_s2,
        (&row, &slot, &expert),
        &weight,
        (&fq, &fs),
        &mut part,
        (PICKS, PICKS, 0),
        nb,
        0,
    )
    .expect("down");
    let part = exec.to_host_len(&part, pairs * H).expect("part");
    let mut worst = 0.0f64;
    for t in 0..PAIRED {
        let sig = 1.0 / (1.0 + (-f64::from(g.gates[t])).exp());
        let (mut off, mut all) = (0.0f64, 0.0f64);
        for o in 0..H {
            let picks = (0..PICKS).map(|j| f64::from(part[(t * PICKS + j) * H + o]));
            let want = picks.sum::<f64>() + f64::from(g.shared[t * H + o].to_f32()) * sig;
            let got = f64::from(whole[t * H + o].to_f32());
            off += (got - want).powi(2);
            all += want * want;
        }
        // one code of one activation a step off would be some 4e-3 of a row
        let off = (off / all).sqrt();
        assert!(off < 8e-4, "token {t}: {off:.1e} of its rms off the sums");
        worst = worst.max(off);
    }

    for (at, stay) in [
        (0..1, 0),
        (5..12, 1),
        (100..164, 0),
        (64..576, 2),
        (7..3597, 9),
        (150..3583, 0),
        (2000..2001, 1),
        (2700..TOKENS, 0),
        (0..TOKENS, 1),
        // bands of five, six, seven and three tiles (the sums have room for
        // 16384 rows of one tile): the first band then has fewer than the
        // others
        (0..3000, 0),
        (500..3000, 2),
        (1216..3500, 1),
        (1000..6000, 1),
    ] {
        let (n, t0) = (at.len(), at.start);
        for (i, v) in walk(at, stay).iter().enumerate() {
            assert_eq!(
                v.to_bits(),
                whole[t0 * H + i].to_bits(),
                "{n} rows from token {t0}, {stay} tasks a block: token {}, output {}",
                t0 + i / H,
                i % H
            );
        }
    }
    exec.lane_share(0, 0, false).expect("lane_share");
    eprintln!(
        "{PAIRED} rows at most {worst:.1e} of their rms off the pair's sums; the same bits in \
         fourteen walks of up to {TOKENS}"
    );
}
