//! The linear attention of a prompt's run in one launch (slots 1235, 1236 and
//! 1246) against the walk by tokens it re-associates: slot 1060's input pass, slot
//! 1061's recurrence and slot 513's gated norm. Not its bits: the products
//! read halves, so the rows and the state are held to a few units of a half's
//! rounding. What is exact is how runs compose. A run cut where its sequence's
//! pages end (multiples of 16 of the position, where a prompt walk's spans and
//! its checkpoints sit) lands one launch's bits, rows and state, whether the
//! parts are rows of one walk or of two, and whatever lies beside them. And its
//! rows in s8 are slot 1243's codes of the halves.
//!
//! The state is in f16, as the engine elects it for this model;
//! `PADDOCK_DN_STATE_F16=0` takes the test through f32. `PADDOCK_GDN_BLK=1`
//! takes the launch on a device that does not elect it.
//!
//! Gated on: CUDA device + a pack that elects the launch there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use std::ops::Range;

use paddock_engine::gpu::{GdnRows, GdnS8, GdnShape, GdnSpan, GpuExecutor, S8Rows, s8_top};

const HK: usize = 16;
const HV: usize = 32;
const D: usize = 128;
const TAPS: usize = 4;
/// the conv's channels: q and k of every key head, v of every value head
const CH: usize = (2 * HK + HV) * D;
const OUT: usize = HV * D;
/// a slot's state in values
const STATE: usize = HV * D * D;
const WIN: usize = (TAPS - 1) * CH;
const EPS: f32 = 1e-6;

/// Rows, the first one's position, and where the launches stop: rows whose
/// position is a multiple of 16.
const RUNS: [(usize, usize, &[usize]); 7] = [
    (256, 0, &[16, 240]),
    (1024, 4096, &[512, 1008]),
    (300, 0, &[256, 272]),
    (299, 5, &[11, 267]),
    (77, 15, &[1, 17, 65]),
    (8, 0, &[]),
    (3, 7, &[]),
];

/// Uniform in `lo..hi`.
fn values(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((s >> 33) as f32 / (1u64 << 31) as f32)
        })
        .collect()
}

/// ... as halves hold them.
fn halves(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let v = values(seed, n, lo, hi);
    v.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

/// A layer, a run of its rows, and what the run comes with if it goes on.
struct Case {
    shape: GdnShape,
    conv: Vec<f32>,
    norm: Vec<f32>,
    rows: usize,
    qkv: Vec<f32>,
    z: Vec<f32>,
    g: Vec<f32>,
    beta: Vec<f32>,
    win: Vec<f32>,
    /// as the state's plane holds it
    state: Vec<f32>,
}

fn shape(tiled: bool) -> GdnShape {
    GdnShape {
        hidden: 16 * D,
        k_heads: HK,
        v_heads: HV,
        head_dim: D,
        taps: TAPS,
        tiled,
    }
}

impl Case {
    /// (Only behind `gpu`, which picks the class the state is held in.)
    fn new(rows: usize, tiled: bool) -> Self {
        Self {
            shape: shape(tiled),
            conv: values(1, CH * TAPS, -0.4, 0.4),
            norm: values(2, D, 0.5, 1.5),
            rows,
            qkv: halves(3, rows * CH, -1.0, 1.0),
            z: halves(4, rows * OUT, -3.0, 3.0),
            g: values(5, rows * HV, -0.105, -0.005),
            beta: values(6, rows * HV, 0.27, 0.73),
            win: halves(7, WIN, -1.0, 1.0),
            state: common::state_plane(&values(8, STATE, -0.01, 0.01)),
        }
    }

    /// The run by tokens: the normed rows and the state's values.
    fn by_tokens(&self, e: &GpuExecutor, goes_on: bool) -> (Vec<f32>, Vec<f32>) {
        let (n, up) = (self.rows, |v: &[f32]| e.to_device(v).unwrap());
        let [mut q, mut k, mut v] = [(); 3].map(|()| e.alloc(n * OUT).unwrap());
        let mut gp = e.alloc(n * HV * 4).unwrap();
        let win = up(&self.win);
        let taken = e.q4x_gdn_inpass(
            &up(&self.qkv),
            &up(&self.conv),
            goes_on.then_some((&win, 0)),
            &up(&self.g),
            &up(&self.beta),
            &mut q,
            &mut k,
            &mut v,
            &mut gp,
            n,
            TAPS,
            (HK, HV, D, D),
            self.shape.tiled,
        );
        assert!(taken.unwrap());
        let mut state = up(&self.state);
        let [mut rows, mut normed] = [(); 2].map(|()| e.alloc(n * OUT).unwrap());
        e.gated_delta_recurrent_seg_gp_rows(&q, &k, &v, &gp, &mut state, 0, &mut rows, 0, n, HV, D)
            .unwrap();
        let (z, norm) = (up(&self.z), up(&self.norm));
        e.q4x_gdn_gated_norm(&rows, &z, &norm, &mut normed, None, n * HV, D, EPS)
            .unwrap();
        (
            e.to_host(&normed).unwrap(),
            common::state_values(&e.to_host(&state).unwrap()),
        )
    }

    /// `rows` of the run, the run's row 0 at `pos`, as a run of their own with
    /// `beside` rows in front of it in the walk and a launch a cut: the normed
    /// rows and the state's plane. `win` and `state`: what they come with.
    fn walk(
        &self,
        e: &GpuExecutor,
        (rows, pos, beside): (Range<usize>, usize, usize),
        cuts: &[usize],
        win: Option<&[f32]>,
        state: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let n = beside + rows.len();
        let (out, state) = self.launches(e, (rows, pos, beside), cuts, win, state, None);
        let out: Vec<f32> = out.iter().map(|v| v.to_f32()).collect();
        assert_eq!(out.len(), n * OUT);
        let (other, out) = out.split_at(beside * OUT);
        assert!(other.iter().all(|v| v.is_nan()), "wrote beside the run");
        (out.to_vec(), state)
    }

    /// Those launches: the plane of the gate's rows behind them, where the
    /// normed ones are unless they went to `s8`, and the state's plane.
    fn launches(
        &self,
        e: &GpuExecutor,
        (rows, pos, beside): (Range<usize>, usize, usize),
        cuts: &[usize],
        win: Option<&[f32]>,
        state: &[f32],
        mut s8: Option<(&mut S8Rows, i32)>,
    ) -> (Vec<half::f16>, Vec<f32>) {
        // the other rows of the walk, and the other slot, are no numbers
        let none = |n: usize| vec![f32::NAN; n];
        let of = |v: &[f32], w: usize| {
            [&none(beside * w), &v[rows.start * w..][..rows.len() * w]].concat()
        };
        let up = |v: &[f32]| e.to_device(v).unwrap();
        let half = |v: &[f32]| e.to_device_f16(v, "rows").unwrap();
        let (qkv, mut z) = (half(&of(&self.qkv, CH)), half(&of(&self.z, OUT)));
        let (g, beta) = (up(&of(&self.g, HV)), up(&of(&self.beta, HV)));
        let planes = GdnRows {
            qkv: &qkv,
            g: &g,
            beta: &beta,
        };
        let (conv, norm) = (up(&self.conv), up(&self.norm));
        let win = win.map(|w| up(&[&none(WIN), w].concat()));
        let words = common::state_words(STATE);
        let mut slots = up(&[&none(words), state].concat());
        let mut from = 0;
        for &to in cuts.iter().chain([&rows.len()]) {
            let at = GdnSpan {
                off: beside,
                pos: pos + rows.start,
                from,
                to,
            };
            e.gdn_walk(
                self.shape,
                (&conv, &norm, EPS),
                &planes,
                at,
                win.as_ref().map(|w| (w, WIN)),
                (&mut slots, STATE),
                &mut z,
                s8.as_mut().map(|(to, top)| GdnS8 {
                    to,
                    rows: beside + rows.len(),
                    top: *top,
                }),
            )
            .unwrap();
            from = to;
        }
        let out = e.to_host_f16_len(&z, (beside + rows.len()) * OUT).unwrap();
        let slots = e.to_host(&slots).unwrap();
        assert!(
            slots[..words].iter().all(|v| v.is_nan()),
            "wrote another slot's state"
        );
        (out, slots[words..].to_vec())
    }
}

/// rms of the difference over rms of `want`.
fn off(got: &[f32], want: &[f32]) -> f64 {
    let (d, r) = got.iter().zip(want).fold((0.0, 0.0), |(d, r), (&a, &b)| {
        let (a, b) = (f64::from(a), f64::from(b));
        (d + (a - b) * (a - b), r + b * b)
    });
    (d / r).sqrt()
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The device, where it takes the launch.
fn gpu(shape: GdnShape) -> Option<GpuExecutor> {
    let e = common::gpu_f16_state()?;
    if !e.gdn_walk_takes(shape) || !e.has_q4x_gdn_inpass() {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the launch
        let in_pack = e.has_q4x_gdn_inpass()
            && e.kernels()
                .is_ok_and(|k| k.q4x_gdn_seg_blk.is_some() && k.q4x_gdn_seg_blk_takes.is_some());
        if in_pack {
            common::gb10_only(
                &e,
                "the launch for a prompt's GDN runs (slot 1235; PADDOCK_GDN_BLK=1 takes it \
                 elsewhere)",
            );
        } else {
            common::missing(
                "pack has no launch for a prompt's GDN runs (slots 1235 - 1236, and the in-pass \
                 front's; rebuild packs/cuda)",
            );
        }
        return None;
    }
    Some(e)
}

#[test]
fn a_run_by_sixteens_is_the_run_by_tokens_to_a_halfs_rounding() {
    let Some(e) = gpu(shape(false)) else { return };
    let most = if GpuExecutor::dn_state_esz() == 2 {
        4e-3
    } else {
        1.5e-3
    };
    for (rows, pos, _) in RUNS {
        for (tiled, goes_on) in [(true, false), (true, true), (false, false), (false, true)] {
            let c = Case::new(rows, tiled);
            let (want, want_state) = c.by_tokens(&e, goes_on);
            let win = goes_on.then_some(&c.win[..]);
            let (got, state) = c.walk(&e, (0..rows, pos, 0), &[], win, &c.state);
            let d = [
                off(&got, &want),
                off(&common::state_values(&state), &want_state),
            ];
            println!(
                " {rows} rows from {pos}, tiled {tiled}, goes on {goes_on}: the rows {:.1e}, the \
                 state {:.1e} off the walk by tokens",
                d[0], d[1]
            );
            assert!(d.iter().all(|&d| d < most), "{d:.4?} against {most:.4}");
        }
    }
}

/// Rows without a key in one head beside values of some hundreds: one over the
/// key's length is a thousand there, and what such a row would add to the state
/// leaves a half's range. It adds nothing, as in the walk by tokens.
#[test]
fn a_row_without_a_key_leaves_the_state_a_number() {
    let Some(e) = gpu(shape(false)) else { return };
    let (rows, none) = (256, 90..130);
    for tiled in [true, false] {
        let mut c = Case::new(rows, tiled);
        for (r, row) in c.qkv.as_chunks_mut::<CH>().0.iter_mut().enumerate() {
            let (qk, v) = row.split_at_mut(2 * HK * D);
            for v in v {
                *v = half::f16::from_f32(*v * 300.0).to_f32();
            }
            if none.contains(&r) {
                // q of every key head, then k
                qk[(HK + 3) * D..][..D].fill(0.0);
            }
        }
        let (want, want_state) = c.by_tokens(&e, false);
        let (got, state) = c.walk(&e, (0..rows, 0, 0), &[], None, &c.state);
        let d = [
            off(&got, &want),
            off(&common::state_values(&state), &want_state),
        ];
        println!(
            " tiled {tiled}: the rows {:.1e}, the state {:.1e} off the walk by tokens",
            d[0], d[1]
        );
        assert!(d.iter().all(|&d| d < 4e-3), "tiled {tiled}: {d:.4?}");
    }
}

#[test]
fn a_run_lands_the_same_bits_however_it_is_cut() {
    let Some(e) = gpu(shape(false)) else { return };
    for (rows, pos, cuts) in RUNS {
        for (tiled, goes_on) in [(true, false), (false, true)] {
            let c = Case::new(rows, tiled);
            let win = goes_on.then_some(&c.win[..]);
            let one = c.walk(&e, (0..rows, pos, 0), &[], win, &c.state);
            let what = format!("{rows} rows from {pos}, tiled {tiled}, goes on {goes_on}");
            assert!(one.0.iter().all(|v| v.is_finite()), "{what}");
            let is_one = |got: &(Vec<f32>, Vec<f32>), how: &str| {
                assert!(same(&got.0, &one.0), "{what}: the rows of a run {how}");
                assert!(same(&got.1, &one.1), "{what}: the state of a run {how}");
            };
            is_one(&c.walk(&e, (0..rows, pos, 0), cuts, win, &c.state), "cut");
            is_one(
                &c.walk(&e, (0..rows, pos, 37), cuts, win, &c.state),
                "behind others",
            );
            // and left at each cut, to come back with the state and the rows
            // before the cut
            for &cut in cuts {
                let (mut got, state) = c.walk(&e, (0..cut, pos, 0), &[], win, &c.state);
                let before = win.map_or(vec![0.0; WIN], <[f32]>::to_vec);
                let before = [&before, &c.qkv[..cut * CH]].concat();
                let (rest, state) = c.walk(
                    &e,
                    (cut..rows, pos, 5),
                    &[],
                    Some(&before[before.len() - WIN..]),
                    &state,
                );
                got.extend(rest);
                is_one(&(got, state), &format!("that came back at {cut}"));
            }
        }
    }
}

#[test]
fn rows_in_s8_are_the_codes_of_their_halves() {
    let Some(e) = gpu(shape(true)) else { return };
    if !e.gdn_walk_lands_s8(shape(true)) {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the s8 tiles
        let in_pack = e.kernels().is_ok_and(|k| {
            k.q4x_gdn_seg_blk_s8.is_some()
                && k.pf_tile.is_some()
                && k.pf_tile_seg.is_some()
                && k.f16_to_s8_rows.is_some()
                && k.f16_to_s8_plane.is_some()
        });
        if in_pack {
            common::gb10_only(
                &e,
                "the walk's rows in s8 (slot 1246, and 1242 to read them)",
            );
        } else {
            common::missing(
                "pack has no walk's rows in s8 (slots 1241 - 1244, 1246; rebuild packs/cuda)",
            );
        }
        return;
    }
    for (rows, pos, cuts) in RUNS {
        let c = Case::new(rows, true);
        // no value of a head normed to rms 1 is further out than sqrt(D)
        let most = c.norm.iter().fold(0f32, |m, v| m.max(v.abs()));
        let top = s8_top(most * (D as f32).sqrt());
        for (cuts, beside) in [(&[][..], 0), (cuts, 0), (cuts, 37)] {
            let n = beside + rows;
            let at = (0..rows, pos, beside);
            let (halves, state) = c.launches(&e, at.clone(), cuts, Some(&c.win), &c.state, None);
            let halves: Vec<_> = halves[beside * OUT..].to_vec();
            let mut want = e.s8_rows(rows, OUT).unwrap();
            e.f16_to_s8_rows(
                &e.f16_to_device(&halves).unwrap(),
                &mut want,
                rows,
                OUT,
                Some(top),
            )
            .unwrap();
            let mut got = e.s8_rows(n, OUT).unwrap();
            let to = Some((&mut got, top));
            let (_, state_s8) = c.launches(&e, at, cuts, Some(&c.win), &c.state, to);
            let what = format!("{rows} rows from {pos} behind {beside}, cut at {cuts:?}");
            assert!(same(&state_s8, &state), "{what}: another state");
            let codes = |r: &S8Rows| e.to_host_i8(&r.codes).unwrap();
            assert!(
                codes(&got)[beside * OUT..] == codes(&want)[..],
                "{what}: other codes"
            );
            let units = |r: &S8Rows, first: usize, n: usize| -> Vec<i8> {
                let all = e.to_host_i8(&r.units).unwrap();
                let heads = all.chunks_exact(n.next_multiple_of(16));
                heads.flat_map(|h| h[first..n].to_vec()).collect()
            };
            assert!(
                units(&got, beside, n) == units(&want, 0, rows),
                "{what}: other units"
            );
        }
    }
}
