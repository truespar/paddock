//! QSA attention from the projection's q | gate rows to the out projection's
//! over an e4m3 paged pool: a decode walk's by rows (pack slots 1225 - 1226,
//! `attn/qsa_row.cuh`), a prompt walk's by groups of eight positions (slots
//! 1239 - 1240, `attn/qsa_group.cuh`).
//!
//! - Every row against an f64 softmax over exactly its own token set, its
//!   queries through the engine's own norm and rotary kernels, its gate in
//!   f64. By rows the query and the softmax weights go in as two e4m3 parts, so
//!   the bar is some eight bits: a hundredth of the rows' rms. By groups they
//!   go in as one, and the bar is that rounding's, a few hundredths.
//! - The walk covers rows with only a tail, rows that see every block, runs
//!   inside a block and over its end, a lone row, several slots in one walk;
//!   by groups also runs that start and end inside a group, the blocks a
//!   group's own rows close, and rows whose blocks lie further apart than the
//!   kernel's ring is long.
//! - By rows an output depends on the row alone: bit for bit the same by
//!   itself, with the slots in another order, and on a share of the device. By
//!   groups it depends on its group alone, and not on the order its picks are
//!   listed in.
//! - The pool is poisoned with e4m3 NaN everywhere no token was written, so a
//!   kernel reading a token a row may not see fails the finiteness check.
//!
//! Synthetic data, no model: runs in seconds.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use paddock_engine::gpu::{GpuError, GpuExecutor, KvDtype, QsaAt, QsaShape};

const PAGE: usize = 16;
const CR: usize = 4;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const ROT: usize = 64;
const SECTIONS: [u32; 4] = [11, 11, 10, 0];
const EPS: f32 = 1e-6;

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
        let mut table = vec![ids[mapped + 1]; live.len() * bps];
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

struct Fixture {
    k: usize,
    theta_scale: f32,
    lay: Layout,
    pool_k: Vec<u8>,
    pool_v: Vec<u8>,
    d_k: CudaSlice<u8>,
    d_v: CudaSlice<u8>,
    d_bt: CudaSlice<u32>,
    d_w: CudaSlice<f32>,
    /// a preference for each block, shared by a slot's rows: neighbours pick
    /// much the same, as real prompts' do
    fields: Vec<Vec<f32>>,
    /// what a row picks instead of that
    picks: Option<fn(Row) -> Vec<u32>>,
}

type Row = (usize, usize); // (slot, position)

/// The rows' rotary positions, `[4, rows]`: each axis at one of its own, as a
/// picture's rows have them.
fn axes(rows: &[Row]) -> Vec<u32> {
    let turn = |a: usize| rows.iter().map(move |&(_, p)| (p + 13 * a * a) as u32);
    (0..4).flat_map(turn).collect()
}

impl Fixture {
    fn new(e: &GpuExecutor, k: usize, max_ctx: usize, live: &[usize]) -> Self {
        let lay = Layout::new(max_ctx, live, 0x9a1);
        let kv_dim = NKV * HD;
        let pool_bytes = lay.pool_blocks * PAGE * kv_dim;
        // every token of every slot through the real append path, onto NaN
        let write = |seed: u64| {
            let mut pool = e.to_device_u8(&vec![0x7Fu8; pool_bytes]).unwrap();
            let (mut pos, mut slots) = (Vec::new(), Vec::new());
            for (s, &l) in live.iter().enumerate() {
                pos.extend(0..l as u32);
                slots.extend(std::iter::repeat_n(s as u32, l));
            }
            let x: Vec<f32> = det(pos.len() * kv_dim, seed)
                .iter()
                .map(|v| v * 4.0)
                .collect();
            e.kv_append_batch_paged(
                &e.to_device(&x).unwrap(),
                &mut pool,
                &e.to_device_u32(&pos).unwrap(),
                Some(&e.to_device_u32(&slots).unwrap()),
                &e.to_device_u32(&lay.table).unwrap(),
                lay.bps,
                kv_dim,
                pos.len(),
                KvDtype::Fp8E4m3,
            )
            .unwrap();
            pool
        };
        let (d_k, d_v) = (write(31), write(32));
        let w: Vec<f32> = det(HD, 77).iter().map(|v| 1.0 + 0.3 * v).collect();
        Fixture {
            k,
            theta_scale: 1e7f32.powf(-2.0 / ROT as f32),
            pool_k: e.to_host_u8_len(&d_k, pool_bytes).unwrap(),
            pool_v: e.to_host_u8_len(&d_v, pool_bytes).unwrap(),
            d_k,
            d_v,
            d_bt: e.to_device_u32(&lay.table).unwrap(),
            d_w: e.to_device(&w).unwrap(),
            fields: (0..live.len())
                .map(|s| {
                    let f = det(max_ctx / CR, 500 + s as u64);
                    f.iter().map(|v| v * 3.0).collect()
                })
                .collect(),
            picks: None,
            lay,
        }
    }

    /// A row's blocks: `k` of those it sees whole, or every one; sorted. The
    /// newest one, which a neighbour may still stand in, now in and now out.
    fn select(&self, (slot, p): Row) -> Vec<u32> {
        let nb = (p + 1) / CR;
        if nb <= self.k {
            return (0..nb as u32).collect();
        }
        if let Some(picks) = self.picks {
            return picks((slot, p));
        }
        let noise = det(nb, (slot * 100_000 + p) as u64);
        let mut sc: Vec<(f32, u32)> = (0..nb)
            .map(|b| (self.fields[slot][b] + 0.6 * noise[b], b as u32))
            .collect();
        for back in 1..3 {
            sc[nb - back].0 = if (p / 3 + back) % 2 == 0 { 1e9 } else { -1e9 };
        }
        sc.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut ids: Vec<u32> = sc[..self.k].iter().map(|x| x.1).collect();
        ids.sort_unstable();
        ids
    }

    /// Rows whose own token draws some two fifths of their attention: its key
    /// is the sum of the row's queries, halved.
    fn look_at_themselves(&mut self, e: &GpuExecutor, rows: &[Row]) {
        let q = queries(e, self, rows);
        let mut keys = vec![0f32; rows.len() * NKV * HD];
        for (i, v) in q.iter().enumerate() {
            let (row, h, d) = (i / (NH * HD), i / HD % NH, i % HD);
            keys[(row * NKV + h / (NH / NKV)) * HD + d] += 0.5 * v;
        }
        let pos: Vec<u32> = rows.iter().map(|r| r.1 as u32).collect();
        let slots: Vec<u32> = rows.iter().map(|r| r.0 as u32).collect();
        e.kv_append_batch_paged(
            &e.to_device(&keys).unwrap(),
            &mut self.d_k,
            &e.to_device_u32(&pos).unwrap(),
            Some(&e.to_device_u32(&slots).unwrap()),
            &self.d_bt,
            self.lay.bps,
            NKV * HD,
            rows.len(),
            KvDtype::Fp8E4m3,
        )
        .unwrap();
        self.pool_k = e.to_host_u8_len(&self.d_k, self.pool_k.len()).unwrap();
    }

    /// A row's q | gate halves, keyed by the row alone.
    fn qg(&self, (slot, p): Row) -> Vec<half::f16> {
        det(NH * 2 * HD, 7_000_000 + (slot * 100_000 + p) as u64)
            .iter()
            .map(|v| half::f16::from_f32(v * 3.0))
            .collect()
    }
}

fn shape(f: &Fixture) -> QsaShape {
    let [t, h, w, _] = SECTIONS;
    QsaShape {
        heads: NH,
        kv_heads: NKV,
        head_dim: HD,
        idx: (4, 128),
        block: CR,
        picks: f.k,
        rotary: (ROT, f.theta_scale, [t, h, w]),
        eps: EPS,
    }
}

/// A prompt walk by groups; a row it did not write keeps its NaN. The rows that
/// see no more blocks than they may pick have no selection, the others' picks
/// come in an order of their own.
fn run_groups(e: &GpuExecutor, f: &Fixture, rows: &[Row]) -> Vec<f32> {
    let (n, k) = (rows.len(), f.k);
    let mut sel = vec![!0u32; n * k];
    let mut cnt = vec![!0u32; n];
    let mut qg = Vec::with_capacity(n * NH * 2 * HD);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (r, &row) in rows.iter().enumerate() {
        if (row.1 + 1) / CR > k {
            let mut sl = f.select(row);
            let by = (n * 7 + r) % sl.len();
            sl.rotate_left(by);
            sel[r * k..r * k + sl.len()].copy_from_slice(&sl);
            cnt[r] = sl.len() as u32;
        }
        qg.extend(f.qg(row));
        match runs.last_mut() {
            Some((_, len)) if row.1 > 0 && rows[r - 1] == (row.0, row.1 - 1) => *len += 1,
            _ => runs.push((row.1, 1)),
        }
    }
    let pos: Vec<u32> = rows.iter().map(|r| r.1 as u32).collect();
    let slots: Vec<u32> = rows.iter().map(|r| r.0 as u32).collect();
    let mut walk = e
        .q4x_qsa_walk_room((n, runs.len()), &shape(f), KvDtype::Fp8E4m3)
        .unwrap()
        .expect("a shape the walk took");
    e.q4x_qsa_walk_stage(&mut walk, runs).unwrap();
    let mut d_out = e.f16_to_device(&vec![half::f16::NAN; n * NH * HD]).unwrap();
    e.q4x_qsa_walk(
        &mut walk,
        QsaAt {
            pos: &e.to_device_u32(&pos).unwrap(),
            rope: &e.to_device_u32(&axes(rows)).unwrap(),
            slots: &e.to_device_u32(&slots).unwrap(),
            pages: &f.d_bt,
            pages_per_slot: f.lay.bps,
            rows: n,
        },
        (
            &e.to_device_u32(&sel).unwrap(),
            &e.to_device_u32(&cnt).unwrap(),
        ),
        (&e.f16_to_device(&qg).unwrap(), &f.d_w),
        (&f.d_k, &f.d_v),
        &mut d_out,
        1.0 / (HD as f32).sqrt(),
    )
    .unwrap();
    let out = e.to_host_f16_len(&d_out, n * NH * HD).unwrap();
    out.iter().map(|v| v.to_f32()).collect()
}

/// A decode walk by rows; a row it did not write keeps its NaN.
fn run_rows(e: &GpuExecutor, f: &Fixture, rows: &[Row], room: &mut CudaSlice<u8>) -> Vec<f32> {
    let mut d_out = e.to_device(&vec![f32::NAN; rows.len() * NH * HD]).unwrap();
    let ran = rows_into(e, f, rows, room, &mut d_out).unwrap();
    assert!(ran, "the attention by rows declined its own shape");
    let out = e.to_host(&d_out).unwrap();
    assert!(
        e.to_host_u8_len(room, room.len())
            .unwrap()
            .iter()
            .all(|&b| b == 0),
        "a launch left its room in use"
    );
    out
}

/// [`run_rows`]' launch into `out`, as the wrapper answers it.
fn rows_into(
    e: &GpuExecutor,
    f: &Fixture,
    rows: &[Row],
    room: &mut CudaSlice<u8>,
    out: &mut CudaSlice<f32>,
) -> Result<bool, GpuError> {
    let (n, k) = (rows.len(), f.k);
    let mut sel = vec![0u32; n * k];
    let mut cnt = vec![0u32; n];
    let mut qg = Vec::with_capacity(n * NH * 2 * HD);
    for (r, &row) in rows.iter().enumerate() {
        let sl = f.select(row);
        sel[r * k..r * k + sl.len()].copy_from_slice(&sl);
        cnt[r] = sl.len() as u32;
        qg.extend(f.qg(row).iter().map(|v| v.to_f32()));
    }
    let pos: Vec<u32> = rows.iter().map(|r| r.1 as u32).collect();
    let slots: Vec<u32> = rows.iter().map(|r| r.0 as u32).collect();
    e.q4x_qsa_row(
        &shape(f),
        QsaAt {
            pos: &e.to_device_u32(&pos).unwrap(),
            rope: &e.to_device_u32(&axes(rows)).unwrap(),
            slots: &e.to_device_u32(&slots).unwrap(),
            pages: &f.d_bt,
            pages_per_slot: f.lay.bps,
            rows: n,
        },
        (&e.to_device(&qg).unwrap(), &f.d_w),
        (&f.d_k, &f.d_v, KvDtype::Fp8E4m3),
        (
            &e.to_device_u32(&sel).unwrap(),
            &e.to_device_u32(&cnt).unwrap(),
        ),
        out,
        room,
        1.0 / (HD as f32).sqrt(),
    )
}

/// The rows' queries as the engine's norm and rotary kernels leave them.
fn queries(e: &GpuExecutor, f: &Fixture, rows: &[Row]) -> Vec<f32> {
    let n = rows.len();
    let mut q = Vec::with_capacity(n * NH * HD);
    for &row in rows {
        for h in f.qg(row).chunks(2 * HD) {
            q.extend(h[..HD].iter().map(|v| v.to_f32()));
        }
    }
    let mut d_q = e.alloc(n * NH * HD).unwrap();
    e.rmsnorm_batch(&e.to_device(&q).unwrap(), &f.d_w, &mut d_q, HD, EPS, n * NH)
        .unwrap();
    e.imrope(
        &mut d_q,
        &e.to_device_u32(&axes(rows)).unwrap(),
        n,
        NH,
        HD,
        ROT,
        (f.theta_scale, 1.0, 0.0, 1.0, 0.0, 1.0),
        SECTIONS,
    )
    .unwrap();
    e.to_host(&d_q).unwrap()
}

/// f64 softmax over exactly the row's tokens, gated; every head.
fn reference(f: &Fixture, row: Row, q: &[f32]) -> Vec<f64> {
    let (slot, p) = row;
    let mut toks: Vec<usize> = f
        .select(row)
        .iter()
        .flat_map(|&b| (0..CR).map(move |j| b as usize * CR + j))
        .collect();
    toks.extend((p + 1) / CR * CR..=p);
    let gate = f.qg(row);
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
                let dot = |d: usize| q[h * HD + d] as f64 * at(&f.pool_k, t, d);
                (0..HD).map(dot).sum::<f64>() * scale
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
            let g = gate[(2 * h + 1) * HD + d].to_f64();
            out[h * HD + d] = o / l / (1.0 + (-g).exp());
        }
    }
    out
}

const W: usize = NH * HD;

fn same_rows(name: &str, rows: &[Row], got: &[f32], other: &[Row], out: &[f32]) {
    for (j, row) in other.iter().enumerate() {
        let i = rows.iter().position(|r| r == row).unwrap();
        let (a, b) = (&got[i * W..(i + 1) * W], &out[j * W..(j + 1) * W]);
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{name}: slot {} pos {} moved",
            row.0,
            row.1
        );
    }
}

/// How far `got` lies off the f64 softmax, of the rows' rms, and at most.
fn off(e: &GpuExecutor, f: &Fixture, rows: &[Row], got: &[f32]) -> (f64, f64) {
    let q = queries(e, f, rows);
    let (mut err, mut all, mut worst) = (0f64, 0f64, 0f64);
    for (i, &row) in rows.iter().enumerate() {
        let want = reference(f, row, &q[i * W..(i + 1) * W]);
        for (j, (&g, w)) in got[i * W..(i + 1) * W].iter().zip(&want).enumerate() {
            let (s, p) = row;
            assert!(g.is_finite(), "slot {s} pos {p} [{j}] = {g}");
            let d = (g as f64 - w).abs();
            err += d * d;
            all += w * w;
            worst = worst.max(d);
        }
    }
    ((err / all).sqrt(), worst)
}

/// What the launches by rows share, for a layer of `heads` query heads that
/// picks up to 512 blocks a row.
fn rows_room(e: &GpuExecutor, heads: usize) -> Option<CudaSlice<u8>> {
    let [t, h, w, _] = SECTIONS;
    let shape = QsaShape {
        heads,
        kv_heads: NKV,
        head_dim: HD,
        idx: (4, 128),
        block: CR,
        picks: 512,
        rotary: (ROT, 1.0, [t, h, w]),
        eps: EPS,
    };
    e.q4x_qsa_row_room(&shape).unwrap()
}

/// Why there is no room for the launches by rows: a pack without slots 1225 -
/// 1226 is missing them; one with them is on a device that does not elect
/// them.
fn declined_by_rows(e: &GpuExecutor) {
    if e.kernels()
        .is_ok_and(|k| k.q4x_qsa_row_room.is_some() && k.q4x_qsa_row.is_some())
    {
        common::gb10_only(
            e,
            "a decode walk's QSA attention by rows (slots 1225 - 1226)",
        );
    } else {
        common::missing(
            "pack has no decode walk's QSA attention by rows (slots 1225 - 1226; rebuild packs/cuda)",
        );
    }
}

#[test]
fn qsa_rows_match_the_reference_and_stand_alone() {
    let Some(e) = common::gpu() else { return };
    let Some(mut room) = rows_room(&e, NH) else {
        declined_by_rows(&e);
        return;
    };
    // (Qwen3.8-Flash-Next has 24 over the same two kv heads)
    assert!(rows_room(&e, 24).is_none(), "room for a shape it declines");
    // positions with no block to pick, with every block, with more than the
    // row may have; runs within a block and over its end; a slot's only row
    let runs: [(usize, std::ops::Range<usize>); 5] = [
        (0, 600..606),
        (1, 301..305),
        (2, 0..9),
        (3, 1003..1004),
        (2, 60..69),
    ];
    let live = [606, 305, 69, 1004];
    for k in [64, 4] {
        let f = Fixture::new(&e, k, 1024, &live);
        let walk: Vec<Row> = runs
            .iter()
            .flat_map(|(s, r)| r.clone().map(move |p| (*s, p)))
            .collect();
        let got = run_rows(&e, &f, &walk, &mut room);
        let (rel, worst) = off(&e, &f, &walk, &got);
        eprintln!("qsa rows vs f64, {k} picks: rms {rel:.2e} of the rows', at most {worst:.2e}");
        // the query and the weights in two e4m3 parts, some eight bits
        assert!(rel < 0.01, "the rows part from the f64 reference: {rel}");
        assert!(worst < 0.05, "an output parts from the reference: {worst}");
        // one by one, the other way round, and on a share of the device
        for &row in &walk {
            let alone = run_rows(&e, &f, &[row], &mut room);
            same_rows("alone", &walk, &got, &[row], &alone);
        }
        let back: Vec<Row> = runs
            .iter()
            .rev()
            .flat_map(|(s, r)| r.clone().map(move |p| (*s, p)))
            .collect();
        for sms in [0, 24, 5, 1] {
            e.lane_share(sms, 0, false).unwrap();
            let out = run_rows(&e, &f, &back, &mut room);
            same_rows("slots reordered", &walk, &got, &back, &out);
        }
        e.lane_share(0, 0, false).unwrap();
        // a room short of what slot 1225 sizes is refused before anything runs
        let mut short = e.alloc_u8(room.len() - 1).unwrap();
        let mut out = e.to_device(&vec![f32::NAN; NH * HD]).unwrap();
        assert!(
            rows_into(&e, &f, &walk[..1], &mut short, &mut out).is_err(),
            "a short room taken"
        );
    }
}

/// The decode band at the model's 512 blocks a row: more steps than the ring
/// has places, rows enough to fill the device, many launches.
#[test]
fn qsa_rows_hold_over_many_launches() {
    let Some(e) = common::gpu() else { return };
    let Some(mut room) = rows_room(&e, NH) else {
        declined_by_rows(&e);
        return;
    };
    let live = [9000, 4100, 12000, 2500];
    let f = Fixture::new(&e, 512, 16384, &live);
    let walk: Vec<Row> = live
        .iter()
        .enumerate()
        .flat_map(|(s, &l)| (l - 8..l).map(move |p| (s, p)))
        .collect();
    let got = run_rows(&e, &f, &walk, &mut room);
    let some: Vec<Row> = walk.iter().copied().step_by(9).collect();
    let alone = run_rows(&e, &f, &some, &mut room);
    let (rel, worst) = off(&e, &f, &some, &alone);
    eprintln!("qsa rows vs f64, 512 picks: rms {rel:.2e} of the rows', at most {worst:.2e}");
    assert!(rel < 0.01 && worst < 0.05, "{rel}, {worst}");
    same_rows("fewer rows", &walk, &got, &some, &alone);
    for _ in 0..40 {
        same_rows(
            "run again",
            &walk,
            &got,
            &walk,
            &run_rows(&e, &f, &walk, &mut room),
        );
    }
}

fn gpu_by_groups() -> Option<GpuExecutor> {
    let e = common::gpu()?;
    let shape = QsaShape {
        heads: NH,
        kv_heads: NKV,
        head_dim: HD,
        idx: (4, 128),
        block: CR,
        picks: 512,
        rotary: (ROT, 1.0, [SECTIONS[0], SECTIONS[1], SECTIONS[2]]),
        eps: EPS,
    };
    let room = e.q4x_qsa_walk_room((8, 1), &shape, KvDtype::Fp8E4m3);
    if room.unwrap().is_none() {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the launch
        if e.kernels()
            .is_ok_and(|k| k.q4x_qsa_walk_room.is_some() && k.q4x_qsa_walk.is_some())
        {
            common::gb10_only(
                &e,
                "a prompt walk's QSA attention by groups (slots 1239 - 1240)",
            );
        } else {
            common::missing(
                "pack has no prompt walk's QSA attention by groups (slots 1239 - 1240; rebuild packs/cuda)",
            );
        }
        return None;
    }
    Some(e)
}

// V up to +-2, gates up to 1: what rounding the queries and the weights to e4m3
// (a sixteenth of a value at most) may move the rows by, and one output
const GROUPS_RMS: f64 = 0.06;
const GROUPS_MOST: f64 = 0.3;

#[test]
fn qsa_groups_match_the_reference_and_stand_alone() {
    let Some(e) = gpu_by_groups() else { return };
    // from a group's start to inside one; from inside a group to its end; the
    // first positions (tails, then every block); one row alone
    let runs: [(usize, std::ops::Range<usize>); 4] =
        [(0, 600..662), (1, 301..328), (2, 0..21), (3, 1003..1004)];
    let live: Vec<usize> = runs.iter().map(|(_, r)| r.end).collect();
    let f = Fixture::new(&e, 64, 1024, &live);
    let rows = |(s, r): &(usize, std::ops::Range<usize>)| -> Vec<Row> {
        r.clone().map(|p| (*s, p)).collect()
    };
    let walk: Vec<Row> = runs.iter().flat_map(rows).collect();
    let got = run_groups(&e, &f, &walk);
    let (rel, worst) = off(&e, &f, &walk, &got);
    eprintln!("qsa groups vs f64: rms {rel:.2e} of the rows', at most {worst:.2e}");
    assert!(
        rel < GROUPS_RMS,
        "the groups part from the reference: {rel}"
    );
    assert!(worst < GROUPS_MOST, "an output parts from it: {worst}");
    // the same groups in other walks
    let later = &walk[8..];
    same_rows(
        "a group later",
        &walk,
        &got,
        later,
        &run_groups(&e, &f, later),
    );
    let back: Vec<Row> = runs.iter().rev().flat_map(rows).collect();
    same_rows(
        "slots reordered",
        &walk,
        &got,
        &back,
        &run_groups(&e, &f, &back),
    );
    for group in walk.chunk_by(|a, b| a.0 == b.0 && a.1 / 8 == b.1 / 8) {
        same_rows("alone", &walk, &got, group, &run_groups(&e, &f, group));
    }
}

/// At the model's 512 blocks a row: more tasks than blocks of warps, lists
/// longer than the ring, blocks that end after a task or three beside another
/// stream's work, walks no wider than the device.
#[test]
fn qsa_groups_hold_over_a_long_walk() {
    let Some(e) = gpu_by_groups() else { return };
    let (first, n) = (8000usize, 1500usize);
    let f = Fixture::new(&e, 512, 16384, &[first + n]);
    let walk: Vec<Row> = (first..first + n).map(|p| (0, p)).collect();
    let got = run_groups(&e, &f, &walk);
    let some: Vec<Row> = walk.iter().copied().step_by(97).collect();
    let mut outs = Vec::new();
    for &row in &some {
        let i = walk.iter().position(|&r| r == row).unwrap();
        outs.extend_from_slice(&got[i * W..(i + 1) * W]);
    }
    let (rel, worst) = off(&e, &f, &some, &outs);
    eprintln!("qsa groups vs f64, 512 picks: rms {rel:.2e} of the rows', at most {worst:.2e}");
    assert!(rel < GROUPS_RMS && worst < GROUPS_MOST, "{rel}, {worst}");
    for stay in [0, 0, 1, 3] {
        e.lane_share(0, stay, false).unwrap();
        same_rows("run again", &walk, &got, &walk, &run_groups(&e, &f, &walk));
    }
    e.lane_share(0, 0, false).unwrap();
    for rows in [8, 24, 184, 192, 384] {
        let few = &walk[n - rows - 4..];
        same_rows("fewer rows", &walk, &got, few, &run_groups(&e, &f, few));
    }
}

/// A group whose rows pick from different parts of the sequence: the first
/// two's 552 blocks lie so far apart among the eight's that the ring cannot
/// hold eight of them at once, and they are taken one by one, to the end of a
/// list that is no whole number of a warp's 32 steps. The block the group
/// stands in, most of what these rows attend to here, counts once.
#[test]
fn qsa_groups_take_blocks_further_apart_than_the_ring() {
    let Some(e) = gpu_by_groups() else { return };
    let walk: Vec<Row> = (16384..16392).map(|p| (0, p)).collect();
    let mut f = Fixture::new(&e, 512, 16640, &[16392]);
    f.picks = Some(|(_, p)| {
        let part = match p as u32 % 8 {
            1 => 40,
            row => row.saturating_sub(1) * 512,
        };
        (part..part + 512).collect()
    });
    f.look_at_themselves(&e, &walk);
    let got = run_groups(&e, &f, &walk);
    for (i, row) in walk.chunks(1).enumerate() {
        let (rel, worst) = off(&e, &f, row, &got[i * W..(i + 1) * W]);
        eprintln!("qsa group apart, row {i}: rms {rel:.2e} of the row's, at most {worst:.2e}");
        assert!(
            rel < GROUPS_RMS && worst < GROUPS_MOST,
            "row {i}: {rel}, {worst}"
        );
    }
}
