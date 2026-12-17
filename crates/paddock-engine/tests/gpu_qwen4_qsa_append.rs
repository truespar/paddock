//! What a decode walk's rows leave in an attention layer's caches and what
//! their indexer asks with, in one launch off the projections (pack slot 1193,
//! `attn/qsa_append.cuh`).
//!
//! - Against the nine launches it stands for - k's norm and turn, the two
//!   appends, the index query's norm and turn, the pooled key, its turn, the
//!   index append: the same values, up to a rounding that a sum taken in
//!   another order tips over.
//! - A walk's rows and the same rows one a launch leave the same bits: pages,
//!   pooled keys, rings, queries.
//! - What no row is for keeps its poison.
//!
//! Synthetic data, no model: runs in seconds.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use paddock_engine::gpu::{GpuExecutor, KvDtype, QsaAt, QsaCaches, QsaShape};

const PAGE: usize = 16;
const CR: usize = 4;
const NKV: usize = 2;
const HD: usize = 256;
const KV: usize = NKV * HD;
const IH: usize = 4;
const IHD: usize = 128;
const LD: usize = (IH + 1) * IHD;
const RING: usize = 16;
const ROT: usize = 64;
const SECTIONS: [u32; 4] = [11, 11, 10, 0];
const EPS: f32 = 1e-6;
const BPS: usize = 64;

fn shape() -> QsaShape {
    QsaShape {
        heads: 16,
        kv_heads: NKV,
        head_dim: HD,
        idx: (IH, IHD),
        block: CR,
        picks: 512,
        rotary: (ROT, theta(), [SECTIONS[0], SECTIONS[1], SECTIONS[2]]),
        eps: EPS,
    }
}

fn theta() -> f32 {
    1e7f32.powf(-2.0 / ROT as f32)
}

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    };
    (0..n).map(|_| next() + next() + next()).collect()
}

/// The walk's rows: `(slot, position)` with all a row has of the projections.
struct Walk {
    rows: Vec<(usize, usize)>,
    k: Vec<f32>,
    v: Vec<f32>,
    iqk: Vec<f32>,
    longest: usize,
}

impl Walk {
    fn new(runs: &[(usize, std::ops::Range<usize>)]) -> Self {
        let rows: Vec<_> = runs
            .iter()
            .flat_map(|(s, r)| r.clone().map(move |p| (*s, p)))
            .collect();
        let n = rows.len();
        Walk {
            k: det(n * KV, 3).iter().map(|v| v * 4.0).collect(),
            v: det(n * KV, 5).iter().map(|v| v * 3.0).collect(),
            iqk: det(n * LD, 7).iter().map(|v| v * 5.0).collect(),
            longest: runs.iter().map(|(_, r)| r.len()).max().unwrap(),
            rows,
        }
    }
}

/// The rows `at` of a walk on the device. Each rotary axis at a position of
/// its own, as a picture's rows have them.
struct Staged {
    n: usize,
    pos: CudaSlice<u32>,
    slots: CudaSlice<u32>,
    rope: CudaSlice<u32>,
    block: CudaSlice<u32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    iqk: CudaSlice<f32>,
}

impl Staged {
    fn new(e: &GpuExecutor, w: &Walk, at: std::ops::Range<usize>) -> Self {
        let rows = &w.rows[at.clone()];
        let up = |v: Vec<u32>| e.to_device_u32(&v).unwrap();
        let axes = |of: &dyn Fn(usize) -> usize| {
            let turn = |a: usize| rows.iter().map(move |&(_, p)| (of(p) + 13 * a * a) as u32);
            up((0..4).flat_map(turn).collect())
        };
        let cut = |x: &[f32], ld: usize| e.to_device(&x[at.start * ld..at.end * ld]).unwrap();
        Staged {
            n: rows.len(),
            pos: up(rows.iter().map(|r| r.1 as u32).collect()),
            slots: up(rows.iter().map(|r| r.0 as u32).collect()),
            rope: axes(&|p| p),
            block: axes(&|p| p + 1 - CR),
            k: cut(&w.k, KV),
            v: cut(&w.v, KV),
            iqk: cut(&w.iqk, LD),
        }
    }
}

/// A layer's norms and its caches, poisoned but for the rings of the rows
/// before.
struct Layer {
    norms: [CudaSlice<f32>; 3],
    tab: CudaSlice<u32>,
    k: CudaSlice<u8>,
    v: CudaSlice<u8>,
    keys: CudaSlice<half::bf16>,
    ring: CudaSlice<f32>,
}

impl Layer {
    fn new(e: &GpuExecutor, slots: usize) -> Self {
        let pages = slots * BPS;
        // (7 and the pages' number are coprime: every page once)
        let tab: Vec<u32> = (0..pages).map(|i| (i * 7 % pages) as u32).collect();
        let norm = |n: usize, seed: u64, one: f32| {
            let w: Vec<f32> = det(n, seed).iter().map(|v| one + 0.2 * v).collect();
            e.to_device(&w).unwrap()
        };
        assert!(!pages.is_multiple_of(7));
        Layer {
            norms: [norm(HD, 11, 1.0), norm(IHD, 12, 0.0), norm(IHD, 13, 0.0)],
            tab: e.to_device_u32(&tab).unwrap(),
            k: e.to_device_u8(&vec![0x7F; pages * PAGE * KV]).unwrap(),
            v: e.to_device_u8(&vec![0x7F; pages * PAGE * KV]).unwrap(),
            keys: e
                .to_device_bf16(&vec![half::bf16::NAN; pages * PAGE / CR * IHD])
                .unwrap(),
            ring: e
                .to_device(
                    &det(slots * RING * IHD, 17)
                        .iter()
                        .map(|v| v * 5.0)
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
        }
    }

    /// The rows through the one launch; their index queries.
    fn one(&mut self, e: &GpuExecutor, s: &Staged, run: usize) -> Vec<f32> {
        let mut q = e.alloc(s.n * IH * IHD).unwrap();
        let at = QsaAt {
            pos: &s.pos,
            rope: &s.rope,
            slots: &s.slots,
            pages: &self.tab,
            pages_per_slot: BPS,
            rows: s.n,
        };
        let [k, iq, ik] = &self.norms;
        let to = QsaCaches {
            k: &mut self.k,
            v: &mut self.v,
            keys: &mut self.keys,
            ring: &mut self.ring,
            ring_len: RING,
        };
        let ran = e
            .q4x_qsa_append(
                &shape(),
                at,
                (&s.block, run),
                (&s.k, &s.v, &s.iqk),
                [k, iq, ik],
                to,
                &mut q,
                KvDtype::Fp8E4m3,
            )
            .unwrap();
        assert!(ran, "the append declined its own shape");
        e.to_host(&q).unwrap()
    }

    /// ... through the launches it stands for.
    fn many(&mut self, e: &GpuExecutor, s: &Staged) -> Vec<f32> {
        let yarn = (theta(), 1.0, 0.0, 1.0, 0.0, 1.0);
        let n = s.n;
        let [kw, iq, ik] = &self.norms;
        let mut kn = e.alloc(n * KV).unwrap();
        e.rmsnorm_batch(&s.k, kw, &mut kn, HD, EPS, n * NKV)
            .unwrap();
        e.imrope(&mut kn, &s.rope, n, NKV, HD, ROT, yarn, SECTIONS)
            .unwrap();
        for (x, pool) in [(&kn, &mut self.k), (&s.v, &mut self.v)] {
            let (slots, kv8) = (Some(&s.slots), KvDtype::Fp8E4m3);
            e.kv_append_batch_paged(x, pool, &s.pos, slots, &self.tab, BPS, KV, n, kv8)
                .unwrap();
        }
        let mut q = e.alloc(n * IH * IHD).unwrap();
        e.q4x_idx_q(&s.iqk, iq, &mut q, n, IH, IHD, LD, EPS)
            .unwrap();
        e.imrope(&mut q, &s.rope, n, IH, IHD, ROT, yarn, SECTIONS)
            .unwrap();
        let mut stage = e.alloc(n * IHD).unwrap();
        let mut spos = e.alloc_u32(4 * n).unwrap();
        e.q4x_idx_pool(
            &s.iqk,
            &self.ring,
            &s.pos,
            &s.slots,
            ik,
            &mut stage,
            &mut spos,
            n,
            IHD,
            LD,
            IH * IHD,
            RING,
            CR,
            EPS,
        )
        .unwrap();
        e.imrope(&mut stage, &s.block, n, 1, IHD, ROT, yarn, SECTIONS)
            .unwrap();
        e.q4x_idx_store_paged(
            &s.iqk,
            &stage,
            &s.pos,
            &s.slots,
            &mut self.keys,
            &mut self.ring,
            &self.tab,
            BPS,
            n,
            IHD,
            LD,
            IH * IHD,
            RING,
            CR,
        )
        .unwrap();
        e.to_host(&q).unwrap()
    }

    fn held(&self, e: &GpuExecutor) -> Held {
        let bits = |x: Vec<f32>| x.iter().map(|v| v.to_bits()).collect();
        Held {
            k: e.to_host_u8_len(&self.k, self.k.len()).unwrap(),
            v: e.to_host_u8_len(&self.v, self.v.len()).unwrap(),
            keys: e
                .to_host_bf16(&self.keys)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
            ring: bits(e.to_host(&self.ring).unwrap()),
        }
    }
}

#[derive(PartialEq)]
struct Held {
    k: Vec<u8>,
    v: Vec<u8>,
    keys: Vec<u16>,
    ring: Vec<u32>,
}

/// The codes that differ, none by more than a step.
fn tipped<T: Copy + Into<u32>>(name: &str, a: &[T], b: &[T]) -> usize {
    assert_eq!(a.len(), b.len());
    let mut n = 0;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let (x, y): (u32, u32) = (x.into(), y.into());
        assert!(x.abs_diff(y) <= 1, "{name} [{i}]: {x:#x} against {y:#x}");
        n += usize::from(x != y);
    }
    n
}

#[test]
fn a_walks_rows_land_as_through_nine_launches_and_as_one_by_one() {
    let Some(e) = common::gpu() else { return };
    if !e.has_qsa_append() {
        common::missing("a decode walk's appends in one launch (slot 1193; rebuild packs/cuda)");
        return;
    }
    // runs from and to anywhere in a block and a page, one that fills a ring
    // but for a block, rows alone; ticks over the same slots
    let walks: [&[(usize, std::ops::Range<usize>)]; 4] = [
        &[(0, 600..604), (1, 301..310), (2, 4..16), (3, 1003..1004)],
        &[(0, 604..605), (1, 310..311), (2, 16..17), (3, 1004..1005)],
        &[(3, 1005..1011), (0, 605..608), (1, 311..316)],
        &[(2, 17..29), (3, 1011..1012)],
    ];
    let (mut one, mut many, mut apart) = (Layer::new(&e, 5), Layer::new(&e, 5), Layer::new(&e, 5));
    let (mut codes, mut off) = (0, 0);
    for runs in walks {
        let w = Walk::new(runs);
        let n = w.rows.len();
        let all = Staged::new(&e, &w, 0..n);
        let q = one.one(&e, &all, w.longest);
        for (i, (a, b)) in q.iter().zip(many.many(&e, &all)).enumerate() {
            // (in bf16 before the turn: a step there is 4e-3 of the value)
            assert!(
                (a - b).abs() <= 4e-3 * b.abs().max(1.0),
                "query [{i}]: {a} against {b}"
            );
        }
        let (a, b) = (one.held(&e), many.held(&e));
        assert!(a.v == b.v && a.ring == b.ring, "v or a raw key moved");
        off += tipped("k", &a.k, &b.k) + tipped("a pooled key", &a.keys, &b.keys);
        codes += n * KV + n / CR * IHD;
        for r in 0..n {
            let alone = apart.one(&e, &Staged::new(&e, &w, r..r + 1), 1);
            let was = &q[r * IH * IHD..(r + 1) * IH * IHD];
            let same = alone
                .iter()
                .zip(was)
                .all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "row {r}'s queries hang on the rows beside it");
        }
        assert!(
            one.held(&e) == apart.held(&e),
            "a cache hangs on how the rows came"
        );
    }
    eprintln!("{off} of {codes} codes a step off the nine launches'");
    assert!(off * 1000 <= codes, "{off} of {codes} codes moved");
}

#[test]
fn a_run_that_could_lap_the_ring_is_declined() {
    let Some(e) = common::gpu() else { return };
    if !e.has_qsa_append() {
        common::missing("a decode walk's appends in one launch (slot 1193; rebuild packs/cuda)");
        return;
    }
    let w = Walk::new(&[(0, 40..53)]);
    let s = Staged::new(&e, &w, 0..13);
    let mut l = Layer::new(&e, 1);
    let before = l.held(&e);
    let mut q = e.alloc(13 * IH * IHD).unwrap();
    let at = QsaAt {
        pos: &s.pos,
        rope: &s.rope,
        slots: &s.slots,
        pages: &l.tab,
        pages_per_slot: BPS,
        rows: 13,
    };
    let [k, iq, ik] = &l.norms;
    let to = QsaCaches {
        k: &mut l.k,
        v: &mut l.v,
        keys: &mut l.keys,
        ring: &mut l.ring,
        ring_len: RING,
    };
    let ran = e
        .q4x_qsa_append(
            &shape(),
            at,
            (&s.block, 13),
            (&s.k, &s.v, &s.iqk),
            [k, iq, ik],
            to,
            &mut q,
            KvDtype::Fp8E4m3,
        )
        .unwrap();
    assert!(!ran && l.held(&e) == before, "13 rows of a ring of 16");
}
