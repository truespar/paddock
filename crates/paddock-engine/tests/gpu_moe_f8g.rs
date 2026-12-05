//! Routed experts of a 128x128 block-scaled FP8 checkpoint (pack slots
//! 1056-1058, `moe/f8g.cuh`): W8A8 with per-token 128-wide activation groups.
//!
//! - The routed output against a host double reference over the device's own
//!   e4m3 records (x quantized by slot 1056, the SwiGLU by slot 1057): the
//!   tensor cores' f32-accumulate class.
//! - Invariance, bit for bit: the first tokens of a 300-token walk at bm 64
//!   against the same tokens alone and in 8, at bm 8 (the decode streamers),
//!   16, 32 and 64 - the property that makes a speculative verify row the
//!   decode tick's without a row-exact arm.
//!
//! Small synthetic shapes (16 experts, embd 256, ff 256, top-3): seconds.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::{F8gPlane, GpuExecutor};

const H: usize = 256;
const FF: usize = 256;
const NE: usize = 16;
const K: usize = 3;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn e4m3_f(b: u8) -> f64 {
    let (e, m) = ((b >> 3) & 15, b & 7);
    let v = if e == 0 {
        m as f64 * 2f64.powi(-9)
    } else {
        (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7)
    };
    if b & 0x80 != 0 { -v } else { v }
}

struct Host {
    data: Vec<u8>,
    scale: Vec<f32>,
}

/// e4m3 bytes with exponents 3..9 (a trained plane's spread), f32 block
/// scales around 1e-3.
fn plane(e: &GpuExecutor, rows: usize, in_dim: usize, seed: u64) -> (F8gPlane, Host) {
    let mut s = seed;
    let data: Vec<u8> = (0..NE * rows * in_dim)
        .map(|_| {
            let r = lcg(&mut s);
            (((r & 1) as u8) << 7) | (((3 + (r >> 1) % 7) as u8) << 3) | ((r >> 4) & 7) as u8
        })
        .collect();
    let scale: Vec<f32> = (0..NE * rows.div_ceil(128) * in_dim / 128)
        .map(|_| 0.0005 + (lcg(&mut s) % 1000) as f32 * 2e-6)
        .collect();
    let p = e.upload_f8g_plane(&data, &scale, NE, rows, in_dim).unwrap();
    (p, Host { data, scale })
}

struct Planes {
    gate: F8gPlane,
    up: F8gPlane,
    down: F8gPlane,
    hg: Host,
    hu: Host,
    hd: Host,
}

/// The routed output of `n` tokens at block size `bm`, plus the x and
/// SwiGLU records and the sort tables a host reference needs.
struct Out {
    y: Vec<f32>,
    yq: Vec<u8>,
    yo: Vec<u8>,
    srow: Vec<u32>,
    sslot: Vec<u32>,
    bexp: Vec<u32>,
    rows_pad: usize,
}

fn run(
    e: &GpuExecutor,
    p: &Planes,
    x: &[f32],
    idx: &[u32],
    tw: &[f32],
    n: usize,
    bm: usize,
) -> Out {
    let nb = (n * K + NE * (bm - 1)).div_ceil(bm).min(n * K);
    let d_x = e.to_device(&x[..n * H]).unwrap();
    let d_idx = e.to_device_u32(&idx[..n * K]).unwrap();
    let d_tw = e.to_device(&tw[..n * K]).unwrap();
    let mut yq = e.alloc_u8(H / 128 * n * 144).unwrap();
    let mut yo = e.alloc_u8(FF / 128 * nb * bm * 144).unwrap();
    let mut act = e.alloc(nb * bm * FF).unwrap();
    let mut srow = e.alloc_u32(nb * bm).unwrap();
    let mut sslot = e.alloc_u32(nb * bm).unwrap();
    let mut bexp = e.alloc_u32(nb).unwrap();
    let mut part = e.to_device(&vec![f32::NAN; n * K * H]).unwrap();
    let mut y = e.to_device(&vec![0f32; n * H]).unwrap();
    e.f8g_quant(&d_x, &mut yq, n, H).unwrap();
    e.moe_align_bm(&d_idx, &mut srow, &mut sslot, &mut bexp, n, K, NE, bm, nb)
        .unwrap();
    e.f8g_moe_gate_up(
        &p.gate, &p.up, &srow, &bexp, &yq, &mut yo, &mut act, n, bm, nb,
    )
    .unwrap();
    e.f8g_moe_down(
        &p.down, &srow, &sslot, &bexp, &d_tw, &yo, &mut part, K, bm, nb,
    )
    .unwrap();
    e.moe_slot_combine(&part, &mut y, H, K, n).unwrap();
    Out {
        y: e.to_host(&y).unwrap(),
        yq: e.to_host_u8_len(&yq, yq.len()).unwrap(),
        yo: e.to_host_u8_len(&yo, yo.len()).unwrap(),
        srow: e.to_host_u32(&srow).unwrap(),
        sslot: e.to_host_u32(&sslot).unwrap(),
        bexp: e.to_host_u32(&bexp).unwrap(),
        rows_pad: nb * bm,
    }
}

fn rec(buf: &[u8], chunk: usize, rows: usize, row: usize) -> (f64, &[u8]) {
    let r = &buf[(chunk * rows + row) * 144..(chunk * rows + row + 1) * 144];
    (
        f32::from_le_bytes([r[0], r[1], r[2], r[3]]) as f64,
        &r[16..144],
    )
}

#[test]
fn fp8_experts_match_the_reference_at_every_width() {
    let Some(e) = common::gpu() else { return };
    if !e.has_f8g_moe() {
        common::missing("pack has no FP8 expert family (slots 1056-1058; rebuild packs/cuda)");
        return;
    }
    let (gate, hg) = plane(&e, FF, H, 11);
    let (up, hu) = plane(&e, FF, H, 12);
    let (down, hd) = plane(&e, H, FF, 13);
    let p = Planes {
        gate,
        up,
        down,
        hg,
        hu,
        hd,
    };
    let n_max = 300;
    let mut s = 99u64;
    let x: Vec<f32> = (0..n_max * H)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32 - 0.5) * 4.0)
        .collect();
    let mut idx = Vec::with_capacity(n_max * K);
    let mut tw = Vec::with_capacity(n_max * K);
    for _ in 0..n_max {
        let mut pick: Vec<u32> = Vec::new();
        while pick.len() < K {
            let ex = (lcg(&mut s) % NE as u64) as u32;
            if !pick.contains(&ex) {
                pick.push(ex);
            }
        }
        for ex in pick {
            idx.push(ex);
            tw.push(0.1 + (lcg(&mut s) % 100) as f32 / 300.0);
        }
    }

    // the reference: every 7th token of a 300-token walk at bm 32
    let o = run(&e, &p, &x, &idx, &tw, n_max, 32);
    let mut where_ = vec![usize::MAX; n_max * K];
    for i in 0..o.rows_pad {
        if o.bexp[i / 32] != u32::MAX && o.srow[i] != u32::MAX {
            where_[o.srow[i] as usize * K + o.sslot[i] as usize] = i;
        }
    }
    let (mut worst, mut scale) = (0f64, 0f64);
    for t in (0..n_max).step_by(7) {
        let mut want = vec![0f64; H];
        for sl in 0..K {
            let pos = where_[t * K + sl];
            assert!(pos != usize::MAX, "token {t} slot {sl} was never placed");
            let ex = idx[t * K + sl] as usize;
            for (r, wr) in want.iter_mut().enumerate() {
                let mut acc = 0f64;
                for g in 0..FF / 128 {
                    let (sa, qa) = rec(&o.yo, g, o.rows_pad, pos);
                    let pg: f64 = (0..128)
                        .map(|k| e4m3_f(qa[k]) * e4m3_f(p.hd.data[(ex * H + r) * FF + g * 128 + k]))
                        .sum();
                    acc += pg
                        * sa
                        * p.hd.scale[(ex * H.div_ceil(128) + r / 128) * (FF / 128) + g] as f64;
                }
                *wr += tw[t * K + sl] as f64 * acc;
            }
            // and the SwiGLU records against the device's x records
            for f in (0..FF).step_by(5) {
                let (mut gv, mut uv) = (0f64, 0f64);
                for g in 0..H / 128 {
                    let (sx, qx) = rec(&o.yq, g, n_max, t);
                    let (mut pg, mut pu) = (0f64, 0f64);
                    for (k, &qb) in qx.iter().enumerate() {
                        let xv = e4m3_f(qb);
                        pg += xv * e4m3_f(p.hg.data[(ex * FF + f) * H + g * 128 + k]);
                        pu += xv * e4m3_f(p.hu.data[(ex * FF + f) * H + g * 128 + k]);
                    }
                    let si = (ex * (FF / 128) + f / 128) * (H / 128) + g;
                    gv += pg * sx * p.hg.scale[si] as f64;
                    uv += pu * sx * p.hu.scale[si] as f64;
                }
                let act = gv / (1.0 + (-gv).exp()) * uv;
                let (sa, qa) = rec(&o.yo, f / 128, o.rows_pad, pos);
                let dq = e4m3_f(qa[f % 128]) * sa;
                // e4m3 keeps 3 mantissa bits: half an ulp is 1/16 relative,
                // plus the subnormal step of the group's scale
                let tol = act.abs() * 0.0626 + sa * 2f64.powi(-9) * 1.01 + 1e-4 * sa * 448.0;
                assert!(
                    (dq - act).abs() <= tol,
                    "token {t} expert {ex} ff {f}: SwiGLU record {dq} vs {act}"
                );
            }
        }
        for (r, w) in want.iter().enumerate() {
            worst = worst.max((o.y[t * H + r] as f64 - w).abs());
            scale = scale.max(w.abs());
        }
    }
    eprintln!("f8g routed out vs f64: {worst:.2e} of {scale:.2e}");
    assert!(
        worst <= 1e-5 * scale,
        "routed output {worst} off a {scale} reference"
    );

    // invariance: tokens 0.. of a 300-token bm-64 walk, bit for bit
    let big = run(&e, &p, &x, &idx, &tw, n_max, 64);
    for n in [1usize, 8] {
        for bm in [8usize, 16, 32, 64] {
            let o = run(&e, &p, &x, &idx, &tw, n, bm);
            assert!(
                o.y.iter()
                    .zip(&big.y)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{n} tokens at bm {bm} parted from the same tokens in a 300-token walk"
            );
        }
    }
}
