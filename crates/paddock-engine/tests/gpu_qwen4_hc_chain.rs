//! Gate for what stands between two blocks of a prompt walk in one launch
//! (slots 1230, 1231 and 1245, gemm/f16_hc_chain.cuh): the combine, the norm,
//! the down and the up + mix over the f16 hyper-connection state.
//!
//! - the state and the 1/rms are the combine's (slot 1067's kernel) bit for
//!   bit;
//! - the low-rank rows, the inject logits and the mixed rows against the
//!   mathematics in f64, from the planes a walk would hand it;
//! - the mixed rows' f16 image is the convert's, their NVFP4 codes the
//!   quantizers' and their s8 ones slot 1243's, byte for byte;
//! - with no block before it a mix leaves the state as it is and does what it
//!   does behind a block of zeros;
//! - a row has the same bits at every width of the walk and wherever in it,
//!   whichever form the block's output has and however few tasks a block of
//!   the launch takes (`lane_share`, beside a decode lane);
//! - the launch leaves its counters as it found them, zero.
//!
//! Gated on: CUDA device + a pack carrying slots 1230 - 1231 (for the rows in s8
//! 1242 - 1245) on a device that elects them (cc 12.1, or `PADDOCK_HC_CHAIN=1`).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::f16;
use paddock_engine::gpu::{
    F16HcMix, F16HcRoom, GpuExecutor, HcChain, HcPlane, HcPlaneMut, HcShape, MixedRows, S8Rows,
};

/// Qwen4's geometry: streams, channels a stream, low rank.
const HC: usize = 4;
const H: usize = 2048;
const HW: usize = HC * H;
const LR: usize = 256;
const SHAPE: HcShape = HcShape {
    hc: HC,
    hidden: H,
    lr: LR,
};
const EPS: f32 = 1e-6;

fn det(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * scale
        })
        .collect()
}

fn halves(n: usize, seed: u64, scale: f32) -> Vec<f16> {
    det(n, seed, scale)
        .iter()
        .map(|&x| f16::from_f32(x))
        .collect()
}

/// A walk of `rows` rows up to one mix, and the mix's planes.
struct Walk {
    rows: usize,
    state: Vec<f16>,
    /// The block's output: values f16 holds, so both its forms are the same
    block: Vec<f16>,
    inject: Vec<f32>,
    norm_w: Vec<f32>,
    /// `[LR + HC][HW]`, each column times its `1 + norm_w`, as the mix's planes
    /// hold the down's rows and the inject's
    down: Vec<f16>,
    /// `[HW][LR]`
    up: Vec<f16>,
    mix: F16HcMix,
    room: F16HcRoom,
}

/// What a launch gets of the block before the mix.
#[derive(Clone, Copy, Debug)]
enum Block {
    Wide,
    Half,
    None,
}

/// How one launch goes.
#[derive(Clone, Copy, Debug)]
struct Form {
    block: Block,
    /// The static scale of the NVFP4 rows; 0: a block's own
    gs: f32,
    /// The tasks a block of the launch takes before it leaves; 0: no bound
    stay: usize,
    /// The mixed rows in s8 too (slot 1245)
    s8: bool,
}

const PLAIN: Form = Form {
    block: Block::Wide,
    gs: 0.0,
    stay: 0,
    s8: false,
};

/// What a launch leaves, as bits.
struct Out {
    state: Vec<u16>,
    ns: Vec<u32>,
    low: Vec<u16>,
    inject: Vec<u32>,
    mixed: Vec<u32>,
    mixed16: Vec<u16>,
    codes: Vec<i8>,
    scales: Vec<u8>,
    s8: Option<(Vec<i8>, Vec<i8>)>,
}

impl Out {
    /// The first plane that is not `walk`'s at its rows `first..first + n`.
    fn differs_from(&self, walk: &Out, first: usize, n: usize) -> Option<&'static str> {
        fn same<T: PartialEq>(a: &[T], b: &[T], first: usize, n: usize, w: usize) -> bool {
            a[..n * w] == b[first * w..(first + n) * w]
        }
        let at = (first, n);
        [
            ("state", same(&self.state, &walk.state, at.0, at.1, HW)),
            ("1/rms", same(&self.ns, &walk.ns, at.0, at.1, HC)),
            ("low-rank rows", same(&self.low, &walk.low, at.0, at.1, LR)),
            (
                "inject logits",
                same(&self.inject, &walk.inject, at.0, at.1, HC),
            ),
            ("mixed rows", same(&self.mixed, &walk.mixed, at.0, at.1, H)),
            (
                "f16 image",
                same(&self.mixed16, &walk.mixed16, at.0, at.1, H),
            ),
            (
                "NVFP4 codes",
                same(&self.codes, &walk.codes, at.0, at.1, H / 2),
            ),
            (
                "NVFP4 scales",
                same(&self.scales, &walk.scales, at.0, at.1, H / 16),
            ),
        ]
        .into_iter()
        .find_map(|(what, same)| (!same).then_some(what))
    }
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

fn bits16(v: Vec<f16>) -> Vec<u16> {
    v.into_iter().map(f16::to_bits).collect()
}

/// The codes of `n` rows and, a row a line, their units.
fn s8_bytes(e: &GpuExecutor, rows: &S8Rows, n: usize) -> (Vec<i8>, Vec<i8>) {
    let units = e.to_host_i8(&rows.units).unwrap();
    let of = |r: usize| {
        units[r..]
            .iter()
            .step_by(n.next_multiple_of(16))
            .take(H / 256)
    };
    (
        e.to_host_i8(&rows.codes).unwrap(),
        (0..n).flat_map(of).copied().collect(),
    )
}

impl Walk {
    /// None: the pack or the device does not run the chain.
    fn new(e: &GpuExecutor, rows: usize) -> Option<Self> {
        let Some(room) = e.f16_hc_room(rows, SHAPE).unwrap() else {
            // a pack without the slots is missing them; one with them is on a
            // device that does not elect the chain
            if e.kernels()
                .is_ok_and(|k| k.f16_hc_chain.is_some() && k.f16_hc_chain_size.is_some())
            {
                common::gb10_only(
                    e,
                    "the hyper-connection chain in one launch (slots 1230 - 1231)",
                );
            } else {
                common::missing(
                    "pack has no hyper-connection chain in one launch (slots 1230 - 1231; rebuild packs/cuda)",
                );
            }
            return None;
        };
        let norm_w = det(HW, 0x71, 0.4);
        let down = det((LR + HC) * HW, 0x72, 0.1);
        let up = halves(HW * LR, 0x73, 0.1);
        let d_up = e.f16_to_device(&up).unwrap();
        let Some(mix) = e.f16_hc_mix(&down, &d_up, &norm_w, SHAPE).unwrap() else {
            common::missing("the up's row order (slot 530)");
            return None;
        };
        let down = down
            .as_chunks::<HW>()
            .0
            .iter()
            .flat_map(|row| {
                row.iter()
                    .zip(&norm_w)
                    .map(|(w, nw)| f16::from_f32(w.mul_add(*nw, *w)))
            })
            .collect();
        Some(Walk {
            rows,
            state: halves(rows * HW, 0x81, 2.0),
            block: halves(rows * H, 0x82, 0.05),
            inject: det(rows * HC, 0x83, 2.0),
            norm_w,
            down,
            up,
            mix,
            room,
        })
    }

    /// The launch over the walk's rows `first..first + n` alone.
    fn run(&mut self, e: &GpuExecutor, first: usize, n: usize, form: Form) -> Out {
        let block = &self.block[first * H..(first + n) * H];
        let wide: Vec<f32> = block.iter().map(|v| v.to_f32()).collect();
        let (block16, block) = (e.f16_to_device(block).unwrap(), e.to_device(&wide).unwrap());
        let mut state = e
            .f16_to_device(&self.state[first * HW..(first + n) * HW])
            .unwrap();
        let mut inject = e
            .to_device(&self.inject[first * HC..(first + n) * HC])
            .unwrap();
        let mut low = e.alloc_f16(n * LR).unwrap();
        let mut mixed = e.alloc(n * H).unwrap();
        let mut mixed16 = e.alloc_f16(n * H).unwrap();
        let mut codes = e.alloc_i8(n * H / 2).unwrap();
        let mut scales = e.alloc_u8(n * H / 16).unwrap();
        let mut s8 = form.s8.then(|| e.s8_rows(n, H).unwrap());
        let chain = HcChain {
            mix: &self.mix,
            room: &mut self.room,
            state: &mut state,
            block: match form.block {
                Block::Wide => Some(HcPlane::F32(&block)),
                Block::Half => Some(HcPlane::F16(&block16)),
                Block::None => None,
            },
            inject: &mut inject,
            low: &mut low,
            out: MixedRows {
                f32: Some(&mut mixed),
                f16: Some(&mut mixed16),
                s8: s8.as_mut(),
                nvf4: Some((&mut codes, &mut scales, form.gs)),
            },
        };
        e.lane_share(0, form.stay, false).unwrap();
        e.f16_hc_chain(chain, n, SHAPE, EPS).unwrap();
        e.lane_share(0, 0, false).unwrap();
        let out = Out {
            state: bits16(e.to_host_f16_len(&state, n * HW).unwrap()),
            ns: bits(e.to_host_len(self.room.nscale(), n * HC).unwrap()),
            low: bits16(e.to_host_f16_len(&low, n * LR).unwrap()),
            inject: bits(e.to_host(&inject).unwrap()),
            mixed: bits(e.to_host(&mixed).unwrap()),
            mixed16: bits16(e.to_host_f16_len(&mixed16, n * H).unwrap()),
            codes: e.to_host_i8(&codes).unwrap(),
            scales: e.to_host_u8_len(&scales, n * H / 16).unwrap(),
            s8: s8.map(|rows| s8_bytes(e, &rows, n)),
        };
        assert!(
            e.to_host_u32(self.room.counters())
                .unwrap()
                .iter()
                .all(|c| *c == 0),
            "{n} rows, {form:?}: the chain left its counters set"
        );
        out
    }

    /// The state and the 1/rms off the pass that only combines and norms.
    fn combine(&self, e: &GpuExecutor) -> (Vec<u16>, Vec<u32>) {
        let n = self.rows;
        let wide: Vec<f32> = self.block.iter().map(|v| v.to_f32()).collect();
        let mut state = e.f16_to_device(&self.state).unwrap();
        let mut ns = e.alloc(n * HC).unwrap();
        // (its third output: the normalized state in a down's 8-bit groups)
        const GROUP: usize = 128;
        let mut groups = e
            .alloc_u8(n.div_ceil(GROUP) * HW.div_ceil(128) * GROUP * 144)
            .unwrap();
        e.q4x_combine_norm_q8mmq_ns(
            HcPlaneMut::F16(&mut state),
            &e.to_device(&wide).unwrap(),
            &e.to_device(&self.inject).unwrap(),
            0,
            &e.to_device(&self.norm_w).unwrap(),
            &mut ns,
            0,
            &mut groups,
            n,
            HC,
            H,
            EPS,
            GROUP,
        )
        .unwrap();
        (
            bits16(e.to_host_f16_len(&state, n * HW).unwrap()),
            bits(e.to_host(&ns).unwrap()),
        )
    }
}

/// Half a unit of the f16 `v` rounds to.
fn half_ulp(v: f64) -> f64 {
    2f64.powi(v.abs().max(6.2e-5).log2().floor() as i32 - 11)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn the_chain_is_the_combine_the_norm_the_down_and_the_mix() {
    let Some(e) = common::gpu() else { return };
    // two groups of 128 rows and a piece of one
    let Some(mut w) = Walk::new(&e, 300) else {
        return;
    };
    let n = w.rows;
    let got = w.run(&e, 0, n, PLAIN);
    let (state, ns) = w.combine(&e);
    assert!(got.state == state, "the combine stores another state");
    assert!(got.ns == ns, "the combine stores another 1/rms");

    let wide = |v: &u16| f64::from(f16::from_bits(*v));
    let (mut d_low, mut d_inj, mut d_mix) = (0f64, 0f64, 0f64);
    for r in (0..n).step_by(23).chain([127, 128, n - 1]) {
        let h: Vec<f64> = got.state[r * HW..(r + 1) * HW].iter().map(wide).collect();
        let rn: Vec<f64> = got.ns[r * HC..(r + 1) * HC]
            .iter()
            .map(|b| f64::from(f32::from_bits(*b)))
            .collect();
        // a row of the down's plane over the normalized streams, and the
        // magnitude its rounding goes by
        let sum = |o: usize| {
            let (mut t, mut mag) = (0f64, 0f64);
            for k in 0..HW {
                let p = rn[k / H] * h[k] * f64::from(w.down[o * HW + k]);
                t += p;
                mag += p.abs();
            }
            (t, mag)
        };
        let low: Vec<f64> = got.low[r * LR..(r + 1) * LR].iter().map(wide).collect();
        for o in (0..LR).step_by(7).chain([LR - 1]) {
            let (t, mag) = sum(o);
            let want = t / 4.0 * sigmoid(t / 4.0);
            let d = (low[o] - want).abs() / (half_ulp(want) + 1e-5 * mag);
            assert!(
                d <= 1.0,
                "row {r}: low-rank {o} is {} against {want}",
                low[o]
            );
            d_low = d_low.max(d);
        }
        for j in 0..HC {
            let (t, mag) = sum(LR + j);
            let g = f64::from(f32::from_bits(got.inject[r * HC + j]));
            let d = (g - t).abs() / mag;
            assert!(d <= 1e-5, "row {r}: logit {j} is {g} against {t}");
            d_inj = d_inj.max(d);
        }
        for d in (0..H).step_by(31).chain([H - 1]) {
            let (mut t, mut mag) = (0f64, 0f64);
            for (s, norm) in rn.iter().enumerate() {
                let k = s * H + d;
                let gate: f64 = (0..LR).map(|o| f64::from(w.up[k * LR + o]) * low[o]).sum();
                let x = h[k] * norm * (1.0 + f64::from(w.norm_w[k]));
                t += sigmoid(gate) * x / 4.0;
                mag += x.abs();
            }
            let g = f64::from(f32::from_bits(got.mixed[r * H + d]));
            let off = (g - t).abs() / mag;
            assert!(off <= 2e-6, "row {r}: mixed {d} is {g} against {t}");
            d_mix = d_mix.max(off);
        }
    }
    println!(
        "{n} rows: the combine's state and 1/rms; against f64 the low-rank rows within {d_low:.2} \
         of their rounding, the inject logits {d_inj:.1e} and the mixed rows {d_mix:.1e} of what \
         they sum"
    );

    // the other forms the mixed rows land in, off the f32 ones
    let mixed: Vec<f32> = got.mixed.iter().map(|b| f32::from_bits(*b)).collect();
    let mixed = e.to_device(&mixed).unwrap();
    let mut image = e.alloc_f16(n * H).unwrap();
    e.convert_f32_f16(&mixed, &mut image, n * H).unwrap();
    assert!(
        got.mixed16 == bits16(e.to_host_f16_len(&image, n * H).unwrap()),
        "the f16 image is not the convert's"
    );
    for gs in [0.0f32, 0.35] {
        let got = w.run(&e, 0, n, Form { gs, ..PLAIN });
        let mut q = e.alloc_i8(n * H / 2).unwrap();
        let mut s = e.alloc_u8(n * H / 16).unwrap();
        if gs > 0.0 {
            e.quantize_nvf4_gs(&mixed, &mut q, &mut s, n * H, gs)
                .unwrap();
        } else {
            e.quantize_nvf4(&mixed, &mut q, &mut s, n * H).unwrap();
        }
        assert!(
            got.codes == e.to_host_i8(&q).unwrap()
                && got.scales == e.to_host_u8_len(&s, n * H / 16).unwrap(),
            "static scale {gs}: the NVFP4 rows are not the quantizer's"
        );
    }

    // no block before the mix: the plane of its logits may hold anything
    w.block.fill(f16::ZERO);
    let zeros = w.run(&e, 0, n, PLAIN);
    w.inject.fill(f32::NAN);
    let none = Form {
        block: Block::None,
        ..PLAIN
    };
    let mut got = w.run(&e, 0, n, none);
    assert!(
        got.state == bits16(w.state.clone()),
        "a mix with no block before it changes the state"
    );
    // (but for the sign of a zero that a sum loses)
    got.state.clone_from(&zeros.state);
    if let Some(what) = got.differs_from(&zeros, 0, n) {
        panic!("no block and a block of zeros: other {what}");
    }
}

#[test]
fn a_row_has_the_same_bits_at_every_width() {
    let Some(e) = common::gpu() else { return };
    // eight groups and a piece: more than the pipeline holds at a time
    let Some(mut w) = Walk::new(&e, 8 * 128 + 37) else {
        return;
    };
    let full = w.rows;
    let behind_a_block: &[(Block, usize)] = &[
        (Block::Wide, 0),
        (Block::Half, 0),
        (Block::Half, 1),
        (Block::Wide, 5),
    ];
    let first_mix: &[(Block, usize)] = &[(Block::None, 0), (Block::None, 1)];
    for (gs, forms) in [
        (0.0f32, behind_a_block),
        (0.35, behind_a_block),
        (0.35, first_mix),
    ] {
        let form = |(block, stay): (Block, usize)| Form {
            block,
            gs,
            stay,
            s8: false,
        };
        let walk = w.run(&e, 0, full, form(forms[0]));
        for (first, n) in [
            (0usize, 1usize),
            (5, 1),
            (127, 2),
            (200, 8),
            (77, 64),
            (0, 128),
            (100, 129),
            (300, 400),
            (37, 1024),
            (0, full),
        ] {
            for form in forms.iter().map(|f| form(*f)) {
                if let Some(what) = w.run(&e, first, n, form).differs_from(&walk, first, n) {
                    panic!("rows {first}..{} alone, {form:?}: other {what}", first + n);
                }
            }
        }
    }
    println!("rows of a {full}-row walk have the same bits alone, 1 to {full} at a time");
}

#[test]
fn rows_in_s8_are_the_codes_of_their_halves() {
    let Some(e) = common::gpu() else { return };
    let Some(mut w) = Walk::new(&e, 5 * 128 + 37) else {
        return;
    };
    if !e.f16_hc_chain_lands_s8(SHAPE) {
        // a pack without the slots is missing them; one with them is on a
        // device that does not elect the s8 tiles
        let in_pack = e.kernels().is_ok_and(|k| {
            k.f16_hc_chain_s8.is_some()
                && k.pf_tile.is_some()
                && k.pf_tile_seg.is_some()
                && k.f16_to_s8_rows.is_some()
                && k.f16_to_s8_plane.is_some()
        });
        if in_pack {
            common::gb10_only(
                &e,
                "the chain's rows in s8 (slot 1245, and 1242 to read them)",
            );
        } else {
            common::missing(
                "pack has no chain's rows in s8 (slots 1241 - 1245; rebuild packs/cuda)",
            );
        }
        return;
    }
    let all = w.rows;
    for (first, n, stay) in [
        (0, all, 0),
        (0, all, 1),
        (5, 1, 0),
        (100, 129, 5),
        (37, 128, 0),
    ] {
        for block in [Block::Wide, Block::Half, Block::None] {
            let form = Form {
                block,
                gs: 0.35,
                stay,
                s8: false,
            };
            let halves = w.run(&e, first, n, form);
            let mut got = w.run(&e, first, n, Form { s8: true, ..form });
            let x16: Vec<f16> = halves.mixed16.iter().map(|b| f16::from_bits(*b)).collect();
            let mut want = e.s8_rows(n, H).unwrap();
            e.f16_to_s8_rows(&e.f16_to_device(&x16).unwrap(), &mut want, n, H, None)
                .unwrap();
            let what = format!("rows {first}..{}, {form:?}", first + n);
            assert!(
                got.s8 == Some(s8_bytes(&e, &want, n)),
                "{what}: other codes"
            );
            // (these two held nothing to keep)
            got.low.clone_from(&halves.low);
            got.mixed16.clone_from(&halves.mixed16);
            if let Some(plane) = got.differs_from(&halves, 0, n) {
                panic!("{what}: other {plane} beside rows in s8");
            }
        }
    }
}
