//! The NVFP4 KV class (pack slots 1048-1049, `attn/kv_nvf4.cuh`): Qwen4's
//! trained K/V format - per 16 values e2m1 codes and one e4m3 scale, a
//! 256-wide head row 144 bytes.
//!
//! - The writer must store exactly the format's bytes: a host encoder of the
//!   format's rule (scale = e4m3(clamp(amax / 6, 2^-9, 448)) ties to even,
//!   codes = e2m1(x / scale) ties to even, Inf / NaN blocks at scale byte
//!   0x7F) against every byte the kernel writes, over rows built to sit on
//!   the rounding ties, past the scale clamp, below the scale floor, all
//!   zero, and holding Inf / NaN - through a scrambled page table, with the
//!   pool's other rows left untouched.
//! - QSA attention over an NVFP4 pool must be BIT-IDENTICAL to the same
//!   kernel over an f16 pool holding the decoded values: every NVFP4 value
//!   is an f16 value, so after the widening both kernels read the same
//!   halves (the tensor-core route) or the same floats (the SIMT anchor).
//!   Rows past a slot's live keys hold NaN in both pools, so a kernel that
//!   reads past what it may reach fails the finiteness check.
//!
//! Synthetic data, no model: these run in seconds.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;
use paddock_engine::gpu::qsa::QsaRoute;
use paddock_engine::gpu::{GpuExecutor, KvDtype};

const PAGE: usize = 16;
const HD: usize = 256;
const ROW: usize = 144;
const CR: usize = 4;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32) - 0.5)
        .collect()
}

/// The positive e4m3 values by byte (0x00..=0x7E; 0x7F is NaN).
fn e4m3_val(b: u8) -> f32 {
    let (e, m) = ((b >> 3) & 15, b & 7);
    if e == 0 {
        m as f32 * 2f32.powi(-9)
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    }
}

/// Nearest e4m3 byte of t in [2^-9, 448], ties to the even byte (the even
/// mantissa).
fn e4m3_rne(t: f32) -> u8 {
    let mut best = 1u8;
    for b in 1u8..=0x7E {
        let (d, db) = ((e4m3_val(b) - t).abs(), (e4m3_val(best) - t).abs());
        if d < db || (d == db && b % 2 == 0) {
            best = b;
        }
    }
    best
}

/// e2m1 magnitudes by code (the decoder's table).
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The format's bytes for one head row of 256 values.
fn encode_row(x: &[f32]) -> [u8; ROW] {
    let mut out = [0u8; ROW];
    for blk in 0..16 {
        let v = &x[blk * 16..blk * 16 + 16];
        let amax = v
            .iter()
            .map(|&a| if a.is_nan() { f32::INFINITY } else { a.abs() })
            .fold(0.0f32, f32::max);
        let t = (amax * (1.0f32 / 6.0)).clamp(2f32.powi(-9), 448.0);
        let sb = e4m3_rne(t);
        let s = e4m3_val(sb);
        out[128 + blk] = if amax < f32::INFINITY { sb } else { 0x7F };
        for (j, &a) in v.iter().enumerate() {
            // the grid midpoints times the scale (exact), ties to the even
            // code: 0.25 -> 0, 0.75 -> 1.0, 1.25 -> 1.0, 1.75 -> 2.0, ..
            let m = a.abs();
            let mut code = [
                m > 0.25 * s,
                m >= 0.75 * s,
                m > 1.25 * s,
                m >= 1.75 * s,
                m > 2.5 * s,
                m >= 3.5 * s,
                m > 5.0 * s,
            ]
            .iter()
            .filter(|&&b| b)
            .count() as u8;
            code |= ((a.to_bits() >> 31) as u8) << 3;
            let i = blk * 16 + j;
            out[i / 2] |= code << ((i % 2) * 4);
        }
    }
    out
}

/// One decoded value of a head row.
fn decode(row: &[u8], d: usize) -> f32 {
    let c = (row[d / 2] >> ((d % 2) * 4)) & 15;
    let s = if row[128 + d / 16] == 0x7F {
        f32::NAN
    } else {
        e4m3_val(row[128 + d / 16])
    };
    let m = E2M1[(c & 7) as usize] * s;
    if c & 8 != 0 { -m } else { m }
}

/// Head rows built to exercise the rounding: ties at every grid midpoint,
/// values past the 448 * 6 clamp, blocks below the 2^-9 floor, an all-zero
/// block, -0, and blocks holding Inf / NaN.
fn edge_rows(n_heads: usize, seed: u64) -> Vec<f32> {
    let mut x = det(n_heads * HD, seed);
    let mut s = seed ^ 0x55;
    for h in 0..n_heads {
        let row = &mut x[h * HD..(h + 1) * HD];
        match h % 6 {
            0 => {
                // block maxima at 6 * an exact e4m3 scale, the rest on the
                // midpoints (0.25, 0.75, .., 5) times it
                for blk in 0..16 {
                    let sc = e4m3_val(8 + (lcg(&mut s) % 100) as u8);
                    let b = &mut row[blk * 16..blk * 16 + 16];
                    b[0] = 6.0 * sc;
                    for (j, m) in [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
                        .iter()
                        .enumerate()
                    {
                        b[1 + j] = m * sc;
                        b[8 + j] = -m * sc;
                    }
                    b[15] = -0.0;
                }
            }
            1 => row.iter_mut().for_each(|v| *v *= 1.0e5),
            2 => row.iter_mut().for_each(|v| *v *= 1.0e-5),
            3 => row[..16].iter_mut().for_each(|v| *v = 0.0),
            4 => {
                row[3] = f32::INFINITY;
                row[20] = f32::NAN;
                row[40] = f32::NEG_INFINITY;
            }
            _ => {}
        }
    }
    x
}

/// One scrambled page table: slot s's page i -> a shuffled pool block,
/// pages past `live` -> `poison`.
struct Layout {
    bps: usize,
    live: Vec<usize>,
    table: Vec<u32>,
    pool_blocks: usize,
}

impl Layout {
    fn new(max_ctx: usize, live: Vec<usize>, seed: u64) -> Self {
        let bps = max_ctx / PAGE;
        let pages: Vec<usize> = live.iter().map(|l| l.div_ceil(PAGE)).collect();
        let mapped: usize = pages.iter().sum();
        let pool_blocks = mapped + 5;
        let mut ids: Vec<u32> = (0..pool_blocks as u32).collect();
        let mut s = seed;
        for i in (1..ids.len()).rev() {
            ids.swap(i, lcg(&mut s) as usize % (i + 1));
        }
        let poison = ids[mapped + 2];
        let mut table = vec![poison; live.len() * bps];
        let mut next = 0;
        for i in 0..bps {
            for (sl, &np) in pages.iter().enumerate() {
                if i < np {
                    table[sl * bps + i] = ids[next];
                    next += 1;
                }
            }
        }
        Layout {
            bps,
            live,
            table,
            pool_blocks,
        }
    }

    /// The pool row of (slot, token).
    fn row(&self, slot: usize, t: usize) -> usize {
        self.table[slot * self.bps + t / PAGE] as usize * PAGE + t % PAGE
    }
}

fn exec_nvf4() -> Option<GpuExecutor> {
    let e = common::gpu()?;
    if !e.has_kv_nvf4() || !e.has_qsa_paged() {
        common::missing("pack has no NVFP4 KV kernels (slots 1048-1049; rebuild packs/cuda)");
        return None;
    }
    Some(e)
}

/// Write every live token of every slot through the kernel; returns the
/// pool bytes. Pool rows the table never names stay at `fill`.
fn write_pool(e: &GpuExecutor, lay: &Layout, nkv: usize, x: &[f32], fill: u8) -> Vec<u8> {
    let tok_bytes = nkv * ROW;
    let mut pool = e
        .to_device_u8(&vec![fill; lay.pool_blocks * PAGE * tok_bytes])
        .unwrap();
    let (mut pos, mut slots) = (Vec::new(), Vec::new());
    for (s, &l) in lay.live.iter().enumerate() {
        for t in 0..l {
            pos.push(t as u32);
            slots.push(s as u32);
        }
    }
    let n = pos.len();
    let d_x = e.to_device(&x[..n * nkv * HD]).unwrap();
    let d_pos = e.to_device_u32(&pos).unwrap();
    let d_sl = e.to_device_u32(&slots).unwrap();
    let d_bt = e.to_device_u32(&lay.table).unwrap();
    e.kv_append_nvf4_paged(
        &d_x,
        &mut pool,
        &d_pos,
        Some(&d_sl),
        &d_bt,
        lay.bps,
        nkv,
        HD,
        n,
    )
    .unwrap();
    e.to_host_u8_len(&pool, pool.len()).unwrap()
}

#[test]
fn nvf4_writer_matches_the_format() {
    let Some(e) = exec_nvf4() else { return };
    let nkv = 2;
    let lay = Layout::new(256, vec![200, 37, 256], 0x4f4);
    let n: usize = lay.live.iter().sum();
    let x = edge_rows(n * nkv, 7);
    let pool = write_pool(&e, &lay, nkv, &x, 0xA5);
    let tok_bytes = nkv * ROW;
    let mut written = vec![false; lay.pool_blocks * PAGE];
    let mut r = 0;
    let mut checked = 0;
    for (s, &l) in lay.live.iter().enumerate() {
        for t in 0..l {
            let pr = lay.row(s, t);
            written[pr] = true;
            for h in 0..nkv {
                let want = encode_row(&x[(r * nkv + h) * HD..(r * nkv + h + 1) * HD]);
                let o = pr * tok_bytes + h * ROW;
                assert_eq!(
                    &pool[o..o + ROW],
                    &want[..],
                    "slot {s} token {t} head {h}: stored bytes differ from the format"
                );
                checked += 1;
            }
            r += 1;
        }
    }
    for (pr, w) in written.iter().enumerate() {
        if !w {
            let o = pr * tok_bytes;
            assert!(
                pool[o..o + tok_bytes].iter().all(|&b| b == 0xA5),
                "pool row {pr} is not in the table but was written"
            );
        }
    }
    eprintln!("nvf4 writer: {checked} head rows byte-identical to the format");
}

#[test]
fn nvf4_qsa_attention_matches_f16_over_the_decoded_values() {
    let Some(e) = exec_nvf4() else { return };
    let lay = Layout::new(2048, vec![1501, 2048, 903, 64], 0xa77e);
    let d_bt = e.to_device_u32(&lay.table).unwrap();
    let k = 64usize;
    let pick = |seed: u64, nb: usize| -> Vec<u32> {
        let mut ids: Vec<u32> = (0..nb as u32).collect();
        let mut s = seed;
        for i in (1..ids.len()).rev() {
            ids.swap(i, lcg(&mut s) as usize % (i + 1));
        }
        ids.truncate(k);
        ids.sort_unstable();
        ids
    };
    // (slot, position, selected blocks): no tail, a 3-token tail, every
    // block (nb <= k), a 1-token tail
    let rows: Vec<(u32, u32, Vec<u32>)> = vec![
        (0, 1499, pick(1, 375)),
        (1, 2046, pick(2, 511)),
        (3, 63, (0..16).collect()),
        (2, 900, pick(3, 225)),
        (1, 2047, pick(4, 512)),
    ];
    let n = rows.len();
    let mut sel = vec![0u32; n * k];
    let mut cnt = vec![0u32; n];
    for (r, (_, _, s)) in rows.iter().enumerate() {
        sel[r * k..r * k + s.len()].copy_from_slice(s);
        cnt[r] = s.len() as u32;
    }
    let d_pos = e
        .to_device_u32(&rows.iter().map(|r| r.1).collect::<Vec<_>>())
        .unwrap();
    let d_sl = e
        .to_device_u32(&rows.iter().map(|r| r.0).collect::<Vec<_>>())
        .unwrap();
    let d_sel = e.to_device_u32(&sel).unwrap();
    let d_cnt = e.to_device_u32(&cnt).unwrap();
    let live: usize = lay.live.iter().sum();
    // Qwen4's 16 / 2 and Flash-Next's 24 / 2, both 256 wide
    for (nh, nkv) in [(16usize, 2usize), (24, 2)] {
        let g = nh / nkv;
        let scale = 1.0 / (HD as f32).sqrt();
        let d_q = e.to_device(&det(n * nh * HD, 41)).unwrap();
        // K and V through the writer (0x7F fill: an unmapped row decodes to
        // NaN), then the f16 twins of both pools
        let pools: Vec<Vec<u8>> = [43u64, 44]
            .iter()
            .map(|&seed| write_pool(&e, &lay, nkv, &det(live * nkv * HD, seed), 0x7F))
            .collect();
        let to_f16 = |nv: &[u8]| -> Vec<u8> {
            let rows = lay.pool_blocks * PAGE;
            let mut out = Vec::with_capacity(rows * nkv * HD * 2);
            for pr in 0..rows {
                for h in 0..nkv {
                    let o = (pr * nkv + h) * ROW;
                    for d in 0..HD {
                        out.extend_from_slice(
                            &f16::from_f32(decode(&nv[o..o + ROW], d)).to_le_bytes(),
                        );
                    }
                }
            }
            out
        };
        let (d_k4, d_v4) = (
            e.to_device_u8(&pools[0]).unwrap(),
            e.to_device_u8(&pools[1]).unwrap(),
        );
        let (d_kh, d_vh) = (
            e.to_device_u8(&to_f16(&pools[0])).unwrap(),
            e.to_device_u8(&to_f16(&pools[1])).unwrap(),
        );
        let mut routes = vec![QsaRoute::Simt];
        if e.has_qsa_attn_mma() {
            routes.push(QsaRoute::Mma);
        }
        for route in routes {
            for splits in [1usize, 5] {
                let part = |w: usize| {
                    e.to_device(&vec![f32::NAN; n * nkv * splits * g * w])
                        .unwrap()
                };
                let (mut h_po, mut h_pml) = (part(HD), part(2));
                let (mut q_po, mut q_pml) = (part(HD), part(2));
                e.q4x_qsa_attn_paged(
                    route,
                    &d_q,
                    &d_kh,
                    &d_vh,
                    &d_pos,
                    &d_sl,
                    &d_bt,
                    lay.bps,
                    &d_sel,
                    &d_cnt,
                    &mut h_po,
                    &mut h_pml,
                    n,
                    nh,
                    nkv,
                    HD,
                    k,
                    CR,
                    splits,
                    scale,
                    KvDtype::Fp16,
                )
                .unwrap();
                e.q4x_qsa_attn_nvf4_paged(
                    route, &d_q, &d_k4, &d_v4, &d_pos, &d_sl, &d_bt, lay.bps, &d_sel, &d_cnt,
                    &mut q_po, &mut q_pml, n, nh, nkv, HD, k, CR, splits, scale,
                )
                .unwrap();
                let what = format!("nvf4 qsa {route:?} {nh}/{nkv} splits{splits}");
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&e.to_host(&h_pml).unwrap()),
                    bits(&e.to_host(&q_pml).unwrap()),
                    "{what}: (m, l) partials differ"
                );
                let mut outs = Vec::new();
                for (po, pml) in [(&h_po, &h_pml), (&q_po, &q_pml)] {
                    let mut out = e.to_device(&vec![f32::NAN; n * nh * HD]).unwrap();
                    e.q4x_qsa_combine(po, pml, &mut out, n, nh, nkv, HD, splits)
                        .unwrap();
                    outs.push(e.to_host(&out).unwrap());
                }
                assert!(
                    outs[1].iter().all(|v| v.is_finite()),
                    "{what}: non-finite output (a read past the live keys?)"
                );
                assert_eq!(bits(&outs[0]), bits(&outs[1]), "{what}: outputs differ");
                eprintln!("{what}: bit-identical");
            }
        }
    }
}
