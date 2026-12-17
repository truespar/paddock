//! A decode walk's linear attention in one launch (slots 1190-1192) against
//! the recurrence in double precision. Its state is in f16 and moves on by
//! sixteen tokens at a time, so that is a reference to a tolerance. What has to
//! hold bit for bit is inside the class: a row's values however its sequence
//! came in walks (a row at a time as decode ticks bring it, up to sixteen as
//! verify rounds may, some of them taken back) and whatever sequences walk
//! beside it, and the state of a checkpoint likewise, which changes none of
//! them.
//!
//! The slots' own state planes are in f16, as the engine elects it for this
//! model; `PADDOCK_DN_STATE_F16=0` takes the test through f32 ones.
//!
//! Gated on: CUDA device + a pack that elects the launch there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use paddock_engine::gpu::{GDN_BAND_RUN, GdnBandRun, GdnShape, GdnWeights, GpuExecutor};

const H: usize = 2048;
const HK: usize = 16;
const HV: usize = 32;
const D: usize = 128;
/// the conv's channels: q and k of every key head, v of every value head
const CH: usize = (2 * HK + HV) * D;
const OUT: usize = HV * D;
/// a slot's state in values
const STATE: usize = HV * D * D;
const WIN: usize = 3 * CH;

const SLOTS: usize = 2;
/// a sequence's tokens: four times the state moves on, and some rows
const T: usize = 70;
/// a checkpoint's position
const CUT: usize = 41;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

/// Uniform in `lo..hi`.
fn values(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n)
        .map(|_| lo + (hi - lo) * (lcg(&mut s) as f32 / (1u64 << 31) as f32))
        .collect()
}

/// A layer's weights, the sequences and what each comes with.
struct Case {
    tiled: bool,
    ab: Vec<f32>,
    ssm_a: Vec<f32>,
    dt: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
    state: Vec<f32>,
    win: Vec<f32>,
    /// `[SLOTS * T]` rows of block input, projections and gates
    x: Vec<f32>,
    qkv: Vec<f32>,
    z: Vec<f32>,
}

impl Case {
    fn new(tiled: bool) -> Self {
        let n = SLOTS * T;
        Self {
            tiled,
            ab: values(1, 2 * HV * H, -0.03, 0.03),
            // from a decay of half a token to one of a thousand
            ssm_a: values(2, HV, -7.0, -1.0).iter().map(|v| -v.exp()).collect(),
            dt: values(3, HV, -1.5, 1.5),
            conv: values(4, CH * 4, -0.8, 0.8),
            norm: values(5, D, 0.5, 1.5),
            state: values(6, SLOTS * STATE, -0.08, 0.08),
            win: values(7, SLOTS * WIN, -1.5, 1.5),
            x: values(8, n * H, -1.5, 1.5),
            qkv: values(9, n * CH, -1.5, 1.5),
            z: values(10, n * OUT, -3.0, 3.0),
        }
    }

    fn shape(&self) -> GdnShape {
        GdnShape {
            hidden: H,
            k_heads: HK,
            v_heads: HV,
            head_dim: D,
            taps: 4,
            tiled: self.tiled,
        }
    }

    /// A slot's rows in double precision, token after token, and its state
    /// after each of `at`'s.
    fn reference(&self, slot: usize, at: &[usize]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum()
        };
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mut state: Vec<f64> = self.state[slot * STATE..][..STATE]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let mut ends = Vec::new();
        // the conv's inputs, the window's three rows ahead of the first
        let inputs = [
            &self.win[slot * WIN..][..WIN],
            &self.qkv[slot * T * CH..][..T * CH],
        ]
        .concat();
        let mut rows = Vec::with_capacity(T * OUT);
        for t in 0..T {
            let x = &self.x[(slot * T + t) * H..][..H];
            let z = &self.z[(slot * T + t) * OUT..][..OUT];
            let c: Vec<f64> = (0..CH)
                .map(|i| {
                    let f: f64 = (0..4)
                        .map(|j| {
                            f64::from(self.conv[i * 4 + j]) * f64::from(inputs[(t + j) * CH + i])
                        })
                        .sum();
                    f * sigmoid(f)
                })
                .collect();
            let unit = |v: &[f64]| -> Vec<f64> {
                let r = (v.iter().map(|a| a * a).sum::<f64>() + 1e-6).sqrt();
                v.iter().map(|a| a / r).collect()
            };
            for h in 0..HV {
                let a = dot(&self.ab[h * H..][..H], x) + f64::from(self.dt[h]);
                let keep = (f64::from(self.ssm_a[h]) * a.exp().ln_1p()).exp();
                let beta = sigmoid(dot(&self.ab[(HV + h) * H..][..H], x));
                let kh = if self.tiled { h % HK } else { h / (HV / HK) };
                let (q, k) = (unit(&c[kh * D..][..D]), unit(&c[(HK + kh) * D..][..D]));
                let v = &c[(2 * HK + h) * D..][..D];
                let s = &mut state[h * D * D..][..D * D];
                let mut o = [0.0f64; D];
                for j in 0..D {
                    let seen: f64 = (0..D).map(|i| s[i * D + j] * keep * k[i]).sum();
                    let write = beta * (v[j] - seen);
                    for i in 0..D {
                        s[i * D + j] = s[i * D + j] * keep + k[i] * write;
                        o[j] += s[i * D + j] * q[i] / (D as f64).sqrt();
                    }
                }
                let rms = (o.iter().map(|v| v * v).sum::<f64>() / D as f64 + 1e-6).sqrt();
                rows.extend((0..D).map(|j| {
                    f64::from(self.norm[j]) * o[j] / rms * sigmoid(f64::from(z[h * D + j]))
                }));
            }
            if at.contains(&(t + 1)) {
                ends.push(state.clone());
            }
        }
        (rows, ends)
    }
}

/// The sequences of a case on the device, each as far as it has come.
struct Band<'a> {
    e: &'a GpuExecutor,
    c: &'a Case,
    weights: [CudaSlice<f32>; 5],
    state: CudaSlice<f32>,
    win: CudaSlice<f32>,
    band: CudaSlice<u8>,
    at: [usize; SLOTS],
    base: [usize; SLOTS],
    rows: Vec<Vec<f32>>,
    /// each slot's state and window after `CUT` tokens, taken on the way
    cuts: Vec<(Vec<f32>, Vec<f32>)>,
}

/// A walk's planes, `n` rows of `runs` runs.
struct Staged {
    x: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    z: CudaSlice<f32>,
    table: CudaSlice<u32>,
    runs: usize,
    n: usize,
}

/// Where a slot's sequence begins, no multiple of sixteen.
fn origin(slot: usize) -> usize {
    1000 * (slot + 1) + 5
}

impl<'a> Band<'a> {
    fn new(e: &'a GpuExecutor, c: &'a Case, bytes: usize) -> Self {
        let up = |v: &Vec<f32>| e.to_device(v).unwrap();
        Self {
            e,
            c,
            weights: [up(&c.ab), up(&c.ssm_a), up(&c.dt), up(&c.conv), up(&c.norm)],
            state: up(&common::state_plane(&c.state)),
            win: up(&c.win),
            band: e.alloc_u8(SLOTS * bytes).unwrap(),
            at: [0; SLOTS],
            base: [0; SLOTS],
            rows: vec![Vec::new(); SLOTS],
            cuts: vec![Default::default(); SLOTS],
        }
    }

    /// What a walk of `(slot, rows, rows that hold)` reads; the other rows are
    /// of elsewhere in the sequence.
    fn staged(&self, runs: &[(usize, usize, usize)]) -> Staged {
        let (e, c) = (self.e, self.c);
        let (mut x, mut qkv, mut z) = (Vec::new(), Vec::new(), Vec::new());
        let (mut words, mut n) = (Vec::new(), 0);
        for &(slot, len, holds) in runs {
            let at = self.at[slot];
            words.extend(
                GdnBandRun {
                    slot: slot as u32,
                    off: n as u32,
                    len: len as u32,
                    pos: (origin(slot) + at) as u32,
                    base: (origin(slot) + self.base[slot]) as u32,
                    since: origin(slot) as u32,
                    fresh: u32::from(at == 0),
                    to: 0,
                }
                .words(),
            );
            for i in 0..len {
                let t = if i < holds { at + i } else { (at + i + 31) % T };
                let r = slot * T + t;
                x.extend_from_slice(&c.x[r * H..][..H]);
                qkv.extend_from_slice(&c.qkv[r * CH..][..CH]);
                z.extend_from_slice(&c.z[r * OUT..][..OUT]);
            }
            n += len;
        }
        Staged {
            x: e.to_device(&x).unwrap(),
            qkv: e.to_device(&qkv).unwrap(),
            z: e.to_device(&z).unwrap(),
            table: e.to_device_u32(&words).unwrap(),
            runs: runs.len(),
            n,
        }
    }

    /// The launch of a walk, its output gates' logits in `z`.
    fn launch(&mut self, at: &Staged, z: &CudaSlice<f32>, out: &mut CudaSlice<f32>) {
        let [ab, ssm_a, dt, conv, norm] = &self.weights;
        let weights = GdnWeights {
            ab,
            ssm_a,
            dt,
            conv,
            norm,
            eps: 1e-6,
        };
        self.e
            .gdn_band(
                self.c.shape(),
                &weights,
                (&at.x, &at.qkv, z),
                (&self.state, &self.win),
                &mut self.band,
                (&at.table, at.runs, at.n),
                out,
            )
            .unwrap();
    }

    /// One walk of `(slot, rows, rows that hold)`: the next begins behind the
    /// rows that hold.
    fn walk(&mut self, runs: &[(usize, usize, usize)]) {
        let at = self.staged(runs);
        let mut out = self.e.to_device(&vec![f32::NAN; at.n * OUT]).unwrap();
        self.launch(&at, &at.z, &mut out);
        let out = self.e.to_host(&out).unwrap();
        let mut off = 0;
        let before = self.at;
        self.moved(runs);
        for &(slot, len, holds) in runs {
            self.rows[slot].extend_from_slice(&out[off * OUT..][..holds * OUT]);
            off += len;
            if before[slot] < CUT && CUT <= self.at[slot] {
                self.cuts[slot] = self.checkpoint(slot, CUT);
            }
        }
    }

    /// Where a walk of `runs` leaves the sequences.
    fn moved(&mut self, runs: &[(usize, usize, usize)]) {
        for &(slot, _, holds) in runs {
            // the state moves on first in a walk that begins past its chunk
            if self.at[slot] - self.base[slot] >= 16 {
                self.base[slot] += 16;
            }
            self.at[slot] += holds;
        }
    }

    /// `slot`'s state and window after `at` tokens, in a record of their own.
    fn checkpoint(&mut self, slot: usize, at: usize) -> (Vec<f32>, Vec<f32>) {
        // (somewhere in a pool)
        let (so, wo) = (64, 128 + common::state_words(STATE));
        let mut pool = self.e.to_device(&vec![f32::NAN; wo + WIN]).unwrap();
        self.leave(&[(slot, at, 0)], Some((&mut pool, so, wo)));
        let pool = self.e.to_host(&pool).unwrap();
        (
            common::state_values(&pool[so..][..common::state_words(STATE)]),
            pool[wo..][..WIN].to_vec(),
        )
    }

    /// The states of `(slot, tokens, slot of the target)`.
    fn leave(
        &mut self,
        runs: &[(usize, usize, usize)],
        to: Option<(&mut CudaSlice<f32>, usize, usize)>,
    ) {
        // the table's second line on
        let mut words = vec![u32::MAX; GdnBandRun::WORDS];
        for &(slot, at, to) in runs {
            words.extend(
                GdnBandRun {
                    slot: slot as u32,
                    pos: (origin(slot) + at) as u32,
                    base: (origin(slot) + self.base[slot]) as u32,
                    since: origin(slot) as u32,
                    to: to as u32,
                    ..Default::default()
                }
                .words(),
            );
        }
        let words = self.e.to_device_u32(&words).unwrap();
        self.e
            .gdn_band_leave(
                self.c.shape(),
                &self.band,
                (&words, 1, runs.len()),
                (&mut self.state, &mut self.win),
                to,
            )
            .unwrap();
    }
}

/// Why the band has no slot for the layer: a pack without slots 1190 - 1192
/// is missing them; one with them is on a device that does not elect the
/// launch, or holds a state class it does not read.
fn declined(e: &GpuExecutor) {
    let in_pack = e.kernels().is_ok_and(|k| {
        k.gdn_band.is_some() && k.gdn_band_leave.is_some() && k.gdn_band_slot.is_some()
    });
    if in_pack {
        common::gb10_only(
            e,
            "the linear attention's one launch, of an f32 or f16 state (slot 1191)",
        );
    } else {
        common::missing(
            "pack has no linear attention's one launch (slots 1190 - 1192; rebuild packs/cuda)",
        );
    }
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// How far `got` is off, against the size of `want`.
fn off(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut d, mut w) = (0.0, 0.0);
    for (g, v) in got.iter().zip(want) {
        d += (f64::from(*g) - v).powi(2);
        w += v * v;
    }
    (d / w).sqrt()
}

#[test]
fn a_row_however_its_sequence_came() {
    let Some(e) = common::gpu_f16_state() else {
        return;
    };
    for tiled in [false, true] {
        let c = Case::new(tiled);
        let Some(bytes) = e.gdn_band_slot(c.shape()) else {
            declined(&e);
            return;
        };
        let want: Vec<_> = (0..SLOTS).map(|s| c.reference(s, &[CUT, T])).collect();

        // both sequences a token at a time, as decode ticks take them
        let mut ticks = Band::new(&e, &c, bytes);
        for _ in 0..T {
            ticks.walk(&[(0, 1, 1), (1, 1, 1)]);
        }
        for (s, want) in want.iter().enumerate() {
            let d = off(&ticks.rows[s], &want.0);
            assert!(d < 2e-3, "slot {s}'s rows: {d:.1e} of their size off");
            let (state, win) = &ticks.cuts[s];
            let d = off(state, &want.1[0]);
            assert!(d < 2e-3, "slot {s}'s state after {CUT} tokens: {d:.1e} off");
            assert!(same(win, &c.qkv[(s * T + CUT - 3) * CH..][..WIN]));
        }

        // one after the other, as many rows a walk as it takes
        let mut alone = Band::new(&e, &c, bytes);
        for s in 0..SLOTS {
            while alone.at[s] < T {
                let len = GDN_BAND_RUN.min(T - alone.at[s]);
                alone.walk(&[(s, len, len)]);
            }
        }
        // verify rounds: any number of rows, of which some hold
        let mut rounds = Band::new(&e, &c, bytes);
        let mut seed = 77;
        while rounds.at.iter().any(|&t| t < T) {
            let mut runs = Vec::new();
            for (s, &at) in rounds.at.iter().enumerate() {
                let left = T - at;
                // (now and then a slot sits a round out)
                if left > 0 && !lcg(&mut seed).is_multiple_of(4) {
                    let len = 1 + lcg(&mut seed) as usize % GDN_BAND_RUN.min(left);
                    runs.push((s, len, 1 + lcg(&mut seed) as usize % len));
                }
            }
            if lcg(&mut seed).is_multiple_of(2) {
                runs.reverse();
            }
            if !runs.is_empty() {
                rounds.walk(&runs);
            }
        }
        for s in 0..SLOTS {
            for t in 0..T {
                let row = &ticks.rows[s][t * OUT..][..OUT];
                let (a, r) = (&alone.rows[s], &rounds.rows[s]);
                assert!(
                    same(&a[t * OUT..][..OUT], row),
                    "sixteen at a time: {s}, {t}"
                );
                assert!(same(&r[t * OUT..][..OUT], row), "in rounds: {s}, {t}");
            }
            for other in [&alone, &rounds] {
                let ((a, b), (c, d)) = (&ticks.cuts[s], &other.cuts[s]);
                assert!(same(a, c) && same(b, d), "slot {s}'s checkpoint");
            }
        }

        // out of the band: each into a record and then into its own place
        let apart: Vec<_> = (0..SLOTS).map(|s| rounds.checkpoint(s, T)).collect();
        rounds.leave(&[(1, T, 1), (0, T, 0)], None);
        let (state, win) = (
            common::state_values(&e.to_host(&rounds.state).unwrap()),
            e.to_host(&rounds.win).unwrap(),
        );
        for (s, (want, apart)) in want.iter().zip(&apart).enumerate() {
            let state = &state[s * STATE..][..STATE];
            assert!(same(state, &apart.0) && same(&win[s * WIN..][..WIN], &apart.1));
            assert!(same(&apart.1, &c.qkv[((s + 1) * T - 3) * CH..][..WIN]));
            let d = off(state, &want.1[1]);
            assert!(d < 2e-3, "slot {s}'s state at the end: {d:.1e} off");
        }
    }
}

/// A walk starts while the launch ahead of it still runs. It may read its state
/// by then, but the rows that launch writes only behind it: two layers with
/// nothing between their launches, where the first one's output is the second
/// one's gates, against the same two one at a time.
#[test]
fn rows_the_launch_ahead_writes() {
    let Some(e) = common::gpu_f16_state() else {
        return;
    };
    let c = Case::new(false);
    let Some(bytes) = e.gdn_band_slot(c.shape()) else {
        declined(&e);
        return;
    };
    let layers = |apart: bool| -> Vec<Vec<f32>> {
        let mut pair = [Band::new(&e, &c, bytes), Band::new(&e, &c, bytes)];
        let mut second = Vec::new();
        // (the third walk and the last move the first slot's state on)
        for len in [1usize, 16, 9, 8, 16] {
            let runs = [(0, len, len), (1, 1, 1)];
            let at = pair[0].staged(&runs);
            let nan = vec![f32::NAN; at.n * OUT];
            let (mut a, mut b) = (e.to_device(&nan).unwrap(), e.to_device(&nan).unwrap());
            e.synchronize().unwrap();
            pair[0].launch(&at, &at.z, &mut a);
            if apart {
                e.synchronize().unwrap();
            }
            pair[1].launch(&at, &a, &mut b);
            second.push(e.to_host(&b).unwrap());
            for band in &mut pair {
                band.moved(&runs);
            }
        }
        second
    };
    let one = layers(true);
    for round in 0..8 {
        for (i, (a, b)) in layers(false).iter().zip(&one).enumerate() {
            assert!(
                same(a, b) && a.iter().all(|v| v.is_finite()),
                "round {round}, walk {i} behind the launch that writes its rows"
            );
        }
    }
}

/// A sequence that leaves before it has three rows of its own: the window is
/// partly the one it came with.
#[test]
fn out_after_two_rows() {
    let Some(e) = common::gpu_f16_state() else {
        return;
    };
    let c = Case::new(false);
    let Some(bytes) = e.gdn_band_slot(c.shape()) else {
        declined(&e);
        return;
    };
    let mut band = Band::new(&e, &c, bytes);
    band.walk(&[(1, 2, 2)]);
    band.leave(&[(1, 2, 1)], None);
    let win = e.to_host(&band.win).unwrap();
    // the other slot's as it was
    assert!(same(&win[..WIN], &c.win[..WIN]));
    assert!(same(&win[WIN..][..CH], &c.win[WIN + 2 * CH..][..CH]));
    assert!(same(&win[WIN + CH..], &c.qkv[T * CH..][..2 * CH]));
    let state = e.to_host(&band.state).unwrap();
    assert!(same(
        &state[..common::state_words(STATE)],
        &common::state_plane(&c.state[..STATE])
    ));
}
