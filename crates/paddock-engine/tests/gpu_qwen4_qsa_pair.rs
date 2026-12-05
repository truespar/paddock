//! QSA prefill attention on row pairs (pack slot 1055, `attn/qsa_pair.cuh`):
//! two consecutive positions of a slot share one 16-row tile over the union
//! of their selections, each token masked per row, over an e4m3 paged pool.
//!
//! - Every row against an f64 softmax over exactly its own token set (its
//!   selected blocks and its tail) and against the per-row tensor-core
//!   kernel + combine (slots 696 + 667): the same f16 class, one bar.
//! - The walk covers what pairing has to get right: runs starting on an odd
//!   position (a lone first row) and ending on an even one (a lone last
//!   row), the block an odd row closes while it is still its even partner's
//!   tail (selected by the odd row or not), rows that see every block and
//!   rows with only a tail, several slots in one walk (no pair across a
//!   slot) and a lone decode-like row.
//! - A row's output depends on itself and its fixed partner only: bit for bit
//!   the same when the walk starts two rows later or lists its slots in
//!   another order.
//! - The pool is poisoned with e4m3 NaN everywhere no token was written, so a
//!   kernel reading a token a row may not see fails the finiteness check.
//!
//! Synthetic data, no model: runs in seconds.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::qsa::QsaRoute;
use paddock_engine::gpu::{GpuExecutor, KvDtype};

const PAGE: usize = 16;
const CR: usize = 4;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const K: usize = 64;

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

fn e4m3_f(b: u8) -> f64 {
    let (e, m) = ((b >> 3) & 15, b & 7);
    let v = if e == 0 {
        m as f64 * 2f64.powi(-9)
    } else {
        (1.0 + m as f64 / 8.0) * 2f64.powi(e as i32 - 7)
    };
    if b & 0x80 != 0 { -v } else { v }
}

/// One scrambled page table over `live` tokens a slot.
struct Layout {
    bps: usize,
    table: Vec<u32>,
    pool_blocks: usize,
}

impl Layout {
    fn new(max_ctx: usize, live: &[usize], seed: u64) -> Self {
        let bps = max_ctx / PAGE;
        let pages: Vec<usize> = live.iter().map(|l| l.div_ceil(PAGE)).collect();
        let mapped: usize = pages.iter().sum();
        let pool_blocks = mapped + 3;
        let mut ids: Vec<u32> = (0..pool_blocks as u32).collect();
        let mut s = seed;
        for i in (1..ids.len()).rev() {
            ids.swap(i, lcg(&mut s) as usize % (i + 1));
        }
        let poison = ids[mapped + 1];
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
            table,
            pool_blocks,
        }
    }

    fn row(&self, slot: usize, t: usize) -> usize {
        self.table[slot * self.bps + t / PAGE] as usize * PAGE + t % PAGE
    }
}

/// A row's selection: k of its nb blocks from a field shared by its slot
/// plus per-row noise (neighbours overlap, as real prompts' do), every
/// block when nb <= k, sorted. `newest`: Some(take) forces the newest
/// block in or out.
fn select(nb: usize, field: &[f32], seed: u64, newest: Option<bool>) -> Vec<u32> {
    if nb <= K {
        return (0..nb as u32).collect();
    }
    let noise = det(nb, seed);
    let mut sc: Vec<(f32, u32)> = (0..nb)
        .map(|b| (field[b] + 0.6 * noise[b], b as u32))
        .collect();
    match newest {
        Some(true) => sc[nb - 1].0 = 1e9,
        Some(false) => sc[nb - 1].0 = -1e9,
        None => {}
    }
    sc.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut ids: Vec<u32> = sc[..K].iter().map(|x| x.1).collect();
    ids.sort_unstable();
    ids
}

struct Walk {
    rows: Vec<(usize, usize)>, // (slot, position)
}

struct Fixture {
    lay: Layout,
    pool_k: Vec<u8>,
    pool_v: Vec<u8>,
    d_k: cudarc::driver::CudaSlice<u8>,
    d_v: cudarc::driver::CudaSlice<u8>,
    d_bt: cudarc::driver::CudaSlice<u32>,
    fields: Vec<Vec<f32>>,
}

/// Selections and queries are keyed by (slot, position), so the same row
/// carries the same inputs in every walk that holds it.
fn row_inputs(f: &Fixture, slot: usize, p: usize) -> (Vec<u32>, Vec<f32>) {
    let nb = (p + 1) / CR;
    // the odd row of a pair that closes a block: alternate taking it
    let newest = ((p + 1).is_multiple_of(CR) && p % 2 == 1).then_some(p % 8 == 3);
    let sel = select(nb, &f.fields[slot], (slot * 100_000 + p) as u64, newest);
    let q = det(NH * HD, 7_000_000 + (slot * 100_000 + p) as u64);
    (sel, q)
}

fn run(e: &GpuExecutor, f: &Fixture, w: &Walk, pair: bool) -> Vec<f32> {
    let n = w.rows.len();
    let mut sel = vec![0u32; n * K];
    let mut cnt = vec![0u32; n];
    let mut q = Vec::with_capacity(n * NH * HD);
    for (r, &(s, p)) in w.rows.iter().enumerate() {
        let (sl, qr) = row_inputs(f, s, p);
        sel[r * K..r * K + sl.len()].copy_from_slice(&sl);
        cnt[r] = sl.len() as u32;
        q.extend(qr);
    }
    let d_q = e.to_device(&q).unwrap();
    let d_pos = e
        .to_device_u32(&w.rows.iter().map(|r| r.1 as u32).collect::<Vec<_>>())
        .unwrap();
    let d_sl = e
        .to_device_u32(&w.rows.iter().map(|r| r.0 as u32).collect::<Vec<_>>())
        .unwrap();
    let d_sel = e.to_device_u32(&sel).unwrap();
    let d_cnt = e.to_device_u32(&cnt).unwrap();
    let mut d_out = e.to_device(&vec![f32::NAN; n * NH * HD]).unwrap();
    let scale = 1.0 / (HD as f32).sqrt();
    if pair {
        assert!(
            e.q4x_qsa_attn_pair_paged(
                &d_q,
                &f.d_k,
                &f.d_v,
                &d_pos,
                &d_sl,
                &f.d_bt,
                f.lay.bps,
                &d_sel,
                &d_cnt,
                &mut d_out,
                n,
                NH,
                NKV,
                HD,
                K,
                CR,
                scale,
                KvDtype::Fp8E4m3,
            )
            .unwrap()
        );
    } else {
        let mut d_po = e.to_device(&vec![f32::NAN; n * NH * HD]).unwrap();
        let mut d_pml = e.to_device(&vec![f32::NAN; n * NH * 2]).unwrap();
        e.q4x_qsa_attn_paged(
            QsaRoute::Mma,
            &d_q,
            &f.d_k,
            &f.d_v,
            &d_pos,
            &d_sl,
            &f.d_bt,
            f.lay.bps,
            &d_sel,
            &d_cnt,
            &mut d_po,
            &mut d_pml,
            n,
            NH,
            NKV,
            HD,
            K,
            CR,
            1,
            scale,
            KvDtype::Fp8E4m3,
        )
        .unwrap();
        e.q4x_qsa_combine(&d_po, &d_pml, &mut d_out, n, NH, NKV, HD, 1)
            .unwrap();
    }
    e.to_host(&d_out).unwrap()
}

/// f64 softmax over exactly the row's tokens, every head.
fn reference(f: &Fixture, slot: usize, p: usize) -> Vec<f64> {
    let (sel, q) = row_inputs(f, slot, p);
    let nb = (p + 1) / CR;
    let mut toks: Vec<usize> = sel
        .iter()
        .flat_map(|&b| (0..CR).map(move |j| b as usize * CR + j))
        .collect();
    toks.extend(nb * CR..=p);
    let scale = 1.0 / (HD as f64).sqrt();
    let mut out = vec![0f64; NH * HD];
    for h in 0..NH {
        let kvh = h / (NH / NKV);
        let at = |pool: &[u8], t: usize, d: usize| {
            e4m3_f(pool[(f.lay.row(slot, t) * NKV + kvh) * HD + d])
        };
        let sc: Vec<f64> = toks
            .iter()
            .map(|&t| {
                (0..HD)
                    .map(|d| q[h * HD + d] as f64 * at(&f.pool_k, t, d))
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let m = sc.iter().copied().fold(f64::MIN, f64::max);
        let ex: Vec<f64> = sc.iter().map(|v| (v - m).exp()).collect();
        let l: f64 = ex.iter().sum();
        for d in 0..HD {
            let o: f64 = toks
                .iter()
                .zip(&ex)
                .map(|(&t, w)| w * at(&f.pool_v, t, d))
                .sum();
            out[h * HD + d] = o / l;
        }
    }
    out
}

#[test]
fn qsa_pairs_match_the_reference_and_their_rows() {
    let Some(e) = common::gpu() else { return };
    if !e.has_qsa_attn_pair() || !e.has_qsa_paged() || !e.has_qsa_attn_mma() {
        common::missing("pack has no QSA row-pair attention (slot 1055; rebuild packs/cuda)");
        return;
    }
    // slot 0: 64 rows from an even start; slot 1: 30 rows from an odd start
    // (ends even); slot 2: positions 0-20 (tails, then every block); slot 3:
    // one decode-like row
    let runs: [(usize, std::ops::Range<usize>); 4] =
        [(0, 600..664), (1, 301..331), (2, 0..21), (3, 999..1000)];
    let live: Vec<usize> = runs.iter().map(|(_, r)| r.end).collect();
    let max_ctx = 1024;
    let lay = Layout::new(max_ctx, &live, 0x9a1);
    let kv_dim = NKV * HD;
    let pool_bytes = lay.pool_blocks * PAGE * kv_dim;
    // every token of every slot through the real append path, onto NaN
    let write = |seed: u64| {
        let mut pool = e.to_device_u8(&vec![0x7Fu8; pool_bytes]).unwrap();
        let (mut pos, mut slots) = (Vec::new(), Vec::new());
        for (s, &l) in live.iter().enumerate() {
            for t in 0..l {
                pos.push(t as u32);
                slots.push(s as u32);
            }
        }
        let x: Vec<f32> = det(pos.len() * kv_dim, seed)
            .iter()
            .map(|v| v * 4.0)
            .collect();
        let d_x = e.to_device(&x).unwrap();
        let d_pos = e.to_device_u32(&pos).unwrap();
        let d_sl = e.to_device_u32(&slots).unwrap();
        let d_bt = e.to_device_u32(&lay.table).unwrap();
        e.kv_append_batch_paged(
            &d_x,
            &mut pool,
            &d_pos,
            Some(&d_sl),
            &d_bt,
            lay.bps,
            kv_dim,
            pos.len(),
            KvDtype::Fp8E4m3,
        )
        .unwrap();
        pool
    };
    let d_k = write(31);
    let d_v = write(32);
    let pool_k = e.to_host_u8_len(&d_k, pool_bytes).unwrap();
    let pool_v = e.to_host_u8_len(&d_v, pool_bytes).unwrap();
    let d_bt = e.to_device_u32(&lay.table).unwrap();
    let fields = (0..live.len())
        .map(|s| {
            det(max_ctx / CR, 500 + s as u64)
                .iter()
                .map(|v| v * 3.0)
                .collect()
        })
        .collect();
    let f = Fixture {
        lay,
        pool_k,
        pool_v,
        d_k,
        d_v,
        d_bt,
        fields,
    };

    let walk = Walk {
        rows: runs
            .iter()
            .flat_map(|(s, r)| r.clone().map(move |p| (*s, p)))
            .collect(),
    };
    let got = run(&e, &f, &walk, true);
    let per_row = run(&e, &f, &walk, false);
    let (mut worst, mut worst_mma) = (0f64, 0f64);
    for (i, &(s, p)) in walk.rows.iter().enumerate() {
        let want = reference(&f, s, p);
        let g = &got[i * NH * HD..(i + 1) * NH * HD];
        let m = &per_row[i * NH * HD..(i + 1) * NH * HD];
        for j in 0..NH * HD {
            assert!(
                g[j].is_finite(),
                "slot {s} pos {p} [{j}] = {} (unwritten or poisoned)",
                g[j]
            );
            worst = worst.max((g[j] as f64 - want[j]).abs());
            worst_mma = worst_mma.max((m[j] as f64 - want[j]).abs());
        }
    }
    eprintln!("qsa pairs vs f64: {worst:.2e} (per-row kernel {worst_mma:.2e})");
    // outputs O(1) (V up to +-2): the f16 class (f16 Q / K / P) costs a few
    // 1e-4 on both kernels - one bar holds both, and the pairs may not do
    // worse than the per-row kernel over the same rows
    assert!(
        worst < 5e-4,
        "row pairs part from the f64 reference: {worst}"
    );
    assert!(
        worst_mma < 5e-4,
        "per-row kernel parts from the f64 reference: {worst_mma}"
    );
    assert!(
        worst <= 1.25 * worst_mma,
        "row pairs {worst} vs the per-row kernel {worst_mma}"
    );

    // the same rows in other walks: two rows later, slots reordered
    let later = Walk {
        rows: walk.rows[2..].to_vec(),
    };
    let mut reordered = Walk { rows: Vec::new() };
    for (s, r) in runs.iter().rev() {
        reordered.rows.extend(r.clone().map(|p| (*s, p)));
    }
    for (name, other) in [("two rows later", &later), ("slots reordered", &reordered)] {
        let out = run(&e, &f, other, true);
        for (j, row) in other.rows.iter().enumerate() {
            let i = walk.rows.iter().position(|r| r == row).unwrap();
            let a = &got[i * NH * HD..(i + 1) * NH * HD];
            let b = &out[j * NH * HD..(j + 1) * NH * HD];
            assert!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{name}: slot {} pos {} moved",
                row.0,
                row.1
            );
        }
    }
}
