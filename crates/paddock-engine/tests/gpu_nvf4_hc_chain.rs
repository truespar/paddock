//! A decode walk's hyper-connection mix in one launch (slots 1181-1183)
//! against the launches it stands for: the combine, the grouped norm, the
//! down with its inject rows and silu, the up with the gated mix. It is a
//! class of its own - its products are the tensor cores' over f16 rows, its
//! sums a fixed-point reduction - so those launches are a reference to a
//! tolerance. What has to hold bit for bit is inside the class: a row's
//! values whatever rows run beside it (a decode tick's row is a verify
//! row's), and the same mix over a state the block's output is in already.
//!
//! Gated on: CUDA device + a pack that elects the chain there.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use cudarc::driver::sys::CUstreamCaptureMode;
use paddock_engine::gpu::{
    GpuExecutor, HcBlock, HcPlane, HcPlaneMut, HcShape, Nvf4HcChain, Nvf4HcMix, Nvf4HcWords,
    Nvf4Plane, QuantTensor, b8_to_bf16, end_capture_no_flags,
};
use paddock_models::ggml_type::GgmlType;

const S: HcShape = HcShape {
    hc: 4,
    hidden: 2048,
    lr: 256,
};
const HW: usize = S.hc * S.hidden;
const EPS: f32 = 1e-6;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..len).map(|_| lcg(&mut s) as u8).collect()
}

/// values in (-a, a)
fn vals(seed: u64, len: usize, a: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..len)
        .map(|_| ((lcg(&mut s) as f32 / (1u64 << 30) as f32) - 1.0) * a)
        .collect()
}

fn image(e: &GpuExecutor, seed: u64, out: usize, k: usize, scale2: f32) -> Nvf4Plane {
    // scales over a few binades, as a quantized plane's blocks carry
    let scales: Vec<u8> = bytes(seed + 1, out * k / 16)
        .iter()
        .map(|b| 0x28 + (b % 0x20))
        .collect();
    e.nvf4_upload(&bytes(seed, out * k / 2), &scales, scale2, out, k)
        .unwrap()
}

/// A mix's weights as the launches read them, and the chain's planes of them.
struct Mix {
    down: Nvf4Plane,
    up: Nvf4Plane,
    /// the inject rows behind as many low-rank ones nobody reads
    inject: QuantTensor,
    norm_w: CudaSlice<f32>,
    chain: Nvf4HcMix,
}

fn mix(e: &GpuExecutor, seed: u64) -> Option<Mix> {
    let down = image(e, seed, S.lr, HW, 1.0 / 64.0);
    let up = image(e, seed + 10, HW, S.lr, 1.0 / 16.0);
    // f16 and bf16 hold each of these exactly
    let rows: Vec<half::bf16> = vals(seed + 20, S.hc * HW, 0.05)
        .into_iter()
        .map(|v| half::bf16::from_f32(v + 0.001f32.copysign(v)))
        .collect();
    let norm_w = e.to_device(&vals(seed + 30, HW, 0.3)).unwrap();
    let rows16: Vec<half::f16> = rows
        .iter()
        .map(|v| half::f16::from_f32(v.to_f32()))
        .collect();
    let rows16 = e.f16_to_device(&rows16).unwrap();
    let (d, u) = (down.words().unwrap(), up.words().unwrap());
    let chain = e
        .nvf4_hc_chain_pack(d, Some(&rows16), u, &norm_w, S)
        .unwrap()?;
    e.synchronize().unwrap();
    let inject = QuantTensor {
        bytes: e
            .to_device_u8(
                &rows
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap(),
        ty: GgmlType::Bf16,
        dims: vec![HW, S.hc],
    };
    Some(Mix {
        down,
        up,
        inject,
        norm_w,
        chain,
    })
}

/// A walk's rows before the mix: the state, the block's output, its logits.
struct Rows {
    state: Vec<f32>,
    block: Vec<f32>,
    inject: Vec<f32>,
}

impl Rows {
    fn new(seed: u64, n: usize) -> Self {
        Self {
            // streams a factor of a few apart, as a trained state's are
            state: vals(seed, n * HW, 3.0)
                .iter()
                .enumerate()
                .map(|(i, v)| v * [1.0, 0.2, 6.0, 1.5][i / S.hidden % S.hc])
                .collect(),
            block: vals(seed + 1, n * S.hidden, 2.0),
            inject: vals(seed + 2, n * S.hc, 4.0),
        }
    }
    /// rows `at`
    fn pick(&self, at: std::ops::Range<usize>) -> Self {
        let cut = |v: &[f32], w: usize| v[at.start * w..at.end * w].to_vec();
        Self {
            state: cut(&self.state, HW),
            block: cut(&self.block, S.hidden),
            inject: cut(&self.inject, S.hc),
        }
    }
}

/// What a mix leaves: the state, the logits, the mixed rows.
struct Left {
    state: Vec<f32>,
    inject: Vec<f32>,
    out: Vec<f32>,
}

fn chain(
    e: &GpuExecutor,
    mix: &Nvf4HcMix,
    w: &mut Nvf4HcWords,
    x: &Rows,
    n: usize,
    block: bool,
) -> Left {
    let mut state = e.to_device(&x.state).unwrap();
    let d_block = e.to_device(&x.block).unwrap();
    let mut inject = e.to_device(&x.inject).unwrap();
    let mut out = e.to_device(&vec![f32::NAN; n * S.hidden]).unwrap();
    e.nvf4_hc_chain(
        Nvf4HcChain {
            mix,
            words: w,
            state: &mut state,
            block: block.then_some(HcBlock::Rows(&d_block)),
            inject: &mut inject,
            out: &mut out,
        },
        n,
        S,
        EPS,
    )
    .unwrap();
    Left {
        state: e.to_host(&state).unwrap(),
        inject: e.to_host(&inject).unwrap(),
        out: e.to_host(&out).unwrap(),
    }
}

/// The launches a walk without the chain runs.
fn apart(e: &GpuExecutor, m: &Mix, x: &Rows, n: usize) -> Left {
    let mut state = e.to_device(&x.state).unwrap();
    let block = e.to_device(&x.block).unwrap();
    let mut inject = e.to_device(&x.inject).unwrap();
    e.q4x_hc_combine(
        HcPlaneMut::F32(&mut state),
        &block,
        &inject,
        n,
        S.hc,
        S.hidden,
    )
    .unwrap();
    let mut xn = e.alloc(n * HW).unwrap();
    e.q4x_group_norm_1p_hc(
        HcPlane::F32(&state),
        &m.norm_w,
        &mut xn,
        None,
        n,
        S.hc,
        S.hidden,
        EPS,
    )
    .unwrap();
    let mut low = e.alloc(n * S.lr).unwrap();
    let mut gate = e.alloc(n * HW).unwrap();
    let mut out = e.alloc(n * S.hidden).unwrap();
    e.nvf4_gemv_batch(&m.down, &xn, &mut low, None, n).unwrap();
    assert!(
        e.bf16_gemv_rows_exact(&m.inject, 0, S.hc, &xn, &mut inject, n)
            .unwrap(),
        "the pack has no bf16_gemv_mrow_exact (slot 1059)"
    );
    e.q4x_scale_silu(&mut low, n * S.lr, 1.0 / S.hc as f32)
        .unwrap();
    e.nvf4_gemv_batch(&m.up, &low, &mut gate, None, n).unwrap();
    e.q4x_hc_mix(&xn, &gate, &mut out, None, n, S.hc, S.hidden)
        .unwrap();
    Left {
        state: e.to_host(&state).unwrap(),
        inject: e.to_host(&inject).unwrap(),
        out: e.to_host(&out).unwrap(),
    }
}

/// The largest difference of two planes, in units of the reference's rms.
fn off(a: &[f32], want: &[f32]) -> f64 {
    assert_eq!(a.len(), want.len());
    let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
    assert!(a.iter().all(|v| v.is_finite()), "a hole in the output");
    a.iter()
        .zip(want)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max)
        / rms
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// The device and a stream's scratch for the chain, where the device elects
/// it.
fn gpu() -> Option<(GpuExecutor, Nvf4HcWords)> {
    let e = common::gpu()?;
    let in_pack = e.kernels().is_ok_and(|k| {
        k.nvf4_hc_chain.is_some()
            && k.nvf4_hc_chain_pack.is_some()
            && k.nvf4_hc_chain_size.is_some()
    });
    if !in_pack {
        common::missing(
            "pack has no decode mix in one launch (slots 1181 - 1183; rebuild packs/cuda)",
        );
        return None;
    }
    let Some(words) = e.nvf4_hc_chain_words(S).unwrap() else {
        common::gb10_only(&e, "the decode mix in one launch (slot 1183)");
        return None;
    };
    Some((e, words))
}

#[test]
fn a_decode_mix_in_one_launch() {
    let Some((e, mut words)) = gpu() else { return };
    let m = mix(&e, 7).expect("the planes of an elected chain");
    let all = Rows::new(100, 70);

    // against the launches it stands for
    for n in [1usize, 4, 8, 17] {
        let x = all.pick(0..n);
        let (got, want) = (
            chain(&e, &m.chain, &mut words, &x, n, true),
            apart(&e, &m, &x, n),
        );
        let (s, i, o) = (
            off(&got.state, &want.state),
            off(&got.inject, &want.inject),
            off(&got.out, &want.out),
        );
        eprintln!(
            "{n} rows against the launches apart: state {s:.1e}, inject {i:.1e}, mixed {o:.1e} of the rms"
        );
        assert!(s < 1e-5 && i < 5e-3 && o < 5e-3, "{n} rows: {s} {i} {o}");
    }

    alone(&e, &m.chain, &mut words, &all);
}

/// A mix's 70 rows `all`: a row's bits whatever is beside it, at every tile
/// and past a launch's rows, and over a complete state.
fn alone(e: &GpuExecutor, m: &Nvf4HcMix, words: &mut Nvf4HcWords, all: &Rows) {
    let full = chain(e, m, words, all, 70, true);
    for (r0, n) in [
        (0, 1),
        (5, 1),
        (69, 1),
        (1, 2),
        (3, 5),
        (0, 8),
        (9, 9),
        (20, 17),
        (30, 32),
        (3, 33),
        (2, 41),
        (11, 56),
        (6, 64),
    ] {
        let got = chain(e, m, words, &all.pick(r0..r0 + n), n, true);
        let cut = |v: &[f32], w: usize| v[r0 * w..(r0 + n) * w].to_vec();
        assert!(
            same(&got.state, &cut(&full.state, HW))
                && same(&got.inject, &cut(&full.inject, S.hc))
                && same(&got.out, &cut(&full.out, S.hidden)),
            "rows {r0}..{} alone are not the 70-row walk's",
            r0 + n
        );
    }

    // over a state that holds the block's output already (a walk's first mix)
    let done = Rows {
        state: full.state.clone(),
        block: all.block.clone(),
        inject: vec![f32::NAN; 70 * S.hc],
    };
    let got = chain(e, m, words, &done, 70, false);
    assert!(
        same(&got.state, &full.state)
            && same(&got.inject, &full.inject)
            && same(&got.out, &full.out),
        "the mix of a complete state is not the one behind its combine"
    );

    // on the share of the SMs that a walk has beside a prompt's: half the
    // blocks, with two tasks each, and the bits of a walk that has them all
    e.lane_share(24, 0, false).unwrap();
    for n in [1usize, 4, 8, 9, 16, 24, 29, 32, 33, 48, 64] {
        let got = chain(e, m, words, &all.pick(0..n), n, true);
        let cut = |v: &[f32], w: usize| v[..n * w].to_vec();
        assert!(
            same(&got.state, &cut(&full.state, HW))
                && same(&got.inject, &cut(&full.inject, S.hc))
                && same(&got.out, &cut(&full.out, S.hidden)),
            "{n} rows on half the SMs are not those of all of them"
        );
    }
    e.lane_share(0, 0, false).unwrap();
}

/// Rows that are no numbers any more: the launch ends all the same, and they
/// spoil themselves alone.
#[test]
fn a_decode_mix_beside_rows_of_no_numbers() {
    let Some((e, mut words)) = gpu() else { return };
    let m = mix(&e, 7).expect("the planes of an elected chain").chain;
    for n in [1usize, 12, 40] {
        let mut x = Rows::new(100, n);
        let want = chain(&e, &m, &mut words, &x, n, true);
        // one of a row's numbers, all of another's, a block's output that is
        // out of range
        let bad = [0, n / 2, n - 1];
        x.state[77] = f32::NAN;
        x.state[bad[1] * HW..][..HW].fill(f32::NAN);
        x.block[bad[2] * S.hidden + 5] = f32::INFINITY;
        let got = chain(&e, &m, &mut words, &x, n, true);
        for r in 0..n {
            let row = |v: &[f32], w: usize| v[r * w..][..w].to_vec();
            if bad.contains(&r) {
                assert!(
                    row(&got.out, S.hidden).iter().all(|v| v.is_nan()),
                    "row {r} of {n} has numbers again"
                );
            } else {
                assert!(
                    same(&row(&got.state, HW), &row(&want.state, HW))
                        && same(&row(&got.inject, S.hc), &row(&want.inject, S.hc))
                        && same(&row(&got.out, S.hidden), &row(&want.out, S.hidden)),
                    "row {r} of {n} is spoiled by the ones beside it"
                );
            }
        }
    }
}

/// A mix of B8 planes, and its weights on the host.
struct Mix8 {
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
    norm_w: Vec<f32>,
    chain: Nvf4HcMix,
}

fn mix8(e: &GpuExecutor, seed: u64) -> Option<Mix8> {
    // integers mostly small, the ends of both ranges among them
    let image = |seed: u64, out: usize, k: usize, scale2: f32| {
        let codes: Vec<u8> = bytes(seed, out * k)
            .iter()
            .enumerate()
            .map(|(i, &b)| match i % 61 {
                7 => b.max(1),
                _ => 96 + b % 65,
            })
            .collect();
        let exps: Vec<u8> = bytes(seed + 1, out * k / 32)
            .iter()
            .enumerate()
            .map(|(i, b)| match i % 401 {
                5 => 1,
                300 => 17,
                _ => 10 + b % 4,
            })
            .collect();
        let w: Vec<f32> = b8_to_bf16(&codes, &exps, scale2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect();
        (e.b8_upload(&codes, &exps, scale2, out, k).unwrap(), w)
    };
    let (d, down) = image(seed, S.lr, HW, 1.0 / 128.0);
    let (u, up) = image(seed + 10, HW, S.lr, 1.0 / 32.0);
    let inject16: Vec<half::f16> = vals(seed + 20, S.hc * HW, 0.05)
        .into_iter()
        .map(half::f16::from_f32)
        .collect();
    let norm_w = vals(seed + 30, HW, 0.3);
    let chain = e
        .nvf4_hc_chain_pack(
            d.words(),
            Some(&e.f16_to_device(&inject16).unwrap()),
            u.words(),
            &e.to_device(&norm_w).unwrap(),
            S,
        )
        .unwrap()?;
    e.synchronize().unwrap();
    Some(Mix8 {
        down,
        up,
        inject: inject16.iter().map(|v| v.to_f32()).collect(),
        norm_w,
        chain,
    })
}

/// What the mix `m` leaves of `x`'s `n` rows, in f64.
fn on_host(m: &Mix8, x: &Rows, n: usize) -> Left {
    let silu = |v: f64| v / (1.0 + (-v).exp());
    let dot =
        |w: &[f32], x: &[f64]| -> f64 { w.iter().zip(x).map(|(w, x)| f64::from(*w) * x).sum() };
    let mut left = Left {
        state: Vec::new(),
        inject: Vec::new(),
        out: Vec::new(),
    };
    for r in 0..n {
        let x = x.pick(r..r + 1);
        let mut xn = Vec::with_capacity(HW);
        for (s, state) in x.state.as_chunks::<{ S.hidden }>().0.iter().enumerate() {
            let w = 2.0 / (1.0 + (-f64::from(x.inject[s]) / S.hc as f64).exp());
            let v: Vec<f64> = state
                .iter()
                .zip(&x.block)
                .map(|(a, b)| f64::from(*a) + w * f64::from(*b))
                .collect();
            let ms = v.iter().map(|v| v * v).sum::<f64>() / S.hidden as f64;
            let inv = 1.0 / (ms + f64::from(EPS)).sqrt();
            xn.extend(
                v.iter()
                    .zip(&m.norm_w[s * S.hidden..])
                    .map(|(v, w)| v * inv * (1.0 + f64::from(*w))),
            );
            left.state.extend(v.iter().map(|&v| v as f32));
        }
        let low: Vec<f64> = m
            .down
            .as_chunks::<HW>()
            .0
            .iter()
            .map(|w| silu(dot(w, &xn) / S.hc as f64))
            .collect();
        left.inject.extend(
            m.inject
                .as_chunks::<HW>()
                .0
                .iter()
                .map(|w| dot(w, &xn) as f32),
        );
        let gated: Vec<f64> =
            m.up.as_chunks::<{ S.lr }>()
                .0
                .iter()
                .zip(&xn)
                .map(|(w, x)| x / (1.0 + (-dot(w, &low)).exp()))
                .collect();
        left.out.extend(
            (0..S.hidden).map(|d| {
                (gated.iter().skip(d).step_by(S.hidden).sum::<f64>() / S.hc as f64) as f32
            }),
        );
    }
    left
}

/// The chain over B8 planes, against the host's sums.
#[test]
fn a_decode_mix_off_b8_planes() {
    let Some((e, mut words)) = gpu() else { return };
    let m = mix8(&e, 9).expect("the planes of an elected chain");
    let all = Rows::new(500, 70);
    for n in [1usize, 3] {
        let x = all.pick(0..n);
        let (got, want) = (
            chain(&e, &m.chain, &mut words, &x, n, true),
            on_host(&m, &x, n),
        );
        let (s, i, o) = (
            off(&got.state, &want.state),
            off(&got.inject, &want.inject),
            off(&got.out, &want.out),
        );
        eprintln!(
            "{n} rows against the host: state {s:.1e}, inject {i:.1e}, mixed {o:.1e} of the rms"
        );
        assert!(s < 1e-5 && i < 5e-3 && o < 5e-3, "{n} rows: {s} {i} {o}");
    }
    alone(&e, &m.chain, &mut words, &all);
}

/// A MoE layer's output still in the parts its launches leave it in: the
/// bits of the two launches that sum them and the mix over their rows, at any
/// width and wherever the gate's logits lie.
#[test]
fn a_decode_mix_sums_the_experts() {
    let Some((e, mut words)) = gpu() else { return };
    const PICKS: usize = 8;
    if !words.sums(1, PICKS) {
        common::missing("the mix that sums a block's parts (slot 1181's; rebuild packs/cuda)");
        return;
    }
    let m = mix8(&e, 61).expect("the planes of an elected chain");
    let all = Rows::new(700, 64);
    // (a row's logit among others, as the router's plane has it)
    let stride = 5;
    let (picks, shared, gate) = (
        vals(710, 64 * PICKS * S.hidden, 0.7),
        vals(711, 64 * S.hidden, 1.5),
        vals(712, 64 * stride, 3.0),
    );
    for n in [1usize, 2, 7, 8, 9, 16, 21, 25, 32, 33, 47, 64] {
        let x = all.pick(0..n);
        let (d_picks, d_shared, d_gate) = (
            e.to_device(&picks[..n * PICKS * S.hidden]).unwrap(),
            e.to_device(&shared[..n * S.hidden]).unwrap(),
            e.to_device(&gate[..n * stride]).unwrap(),
        );
        let own: Vec<f32> = gate
            .iter()
            .skip(3)
            .step_by(stride)
            .take(n)
            .copied()
            .collect();
        let d_own = e.to_device(&own).unwrap();
        let mut rows = e.alloc(n * S.hidden).unwrap();
        e.moe_slot_combine_init(&d_picks, &mut rows, S.hidden, PICKS, n)
            .unwrap();
        e.q4x_add_gated_row(&mut rows, &d_shared, &d_own, n, S.hidden)
            .unwrap();
        let mut run = |block: HcBlock<'_>| {
            let mut state = e.to_device(&x.state).unwrap();
            let mut inject = e.to_device(&x.inject).unwrap();
            let mut out = e.to_device(&vec![f32::NAN; n * S.hidden]).unwrap();
            e.nvf4_hc_chain(
                Nvf4HcChain {
                    mix: &m.chain,
                    words: &mut words,
                    state: &mut state,
                    block: Some(block),
                    inject: &mut inject,
                    out: &mut out,
                },
                n,
                S,
                EPS,
            )
            .unwrap();
            [state, inject, out].map(|p| e.to_host(&p).unwrap())
        };
        let want = run(HcBlock::Rows(&rows));
        for (what, gate) in [
            ("the router's rows", (&d_gate, 3, stride)),
            ("a plane of their own", (&d_own, 0, 1)),
        ] {
            let got = run(HcBlock::Experts {
                picks: &d_picks,
                shared: &d_shared,
                gate,
            });
            assert!(
                got.iter().zip(&want).all(|(a, b)| same(a, b)),
                "{n} rows, the gate's logits in {what}: not the mix over the summed rows"
            );
        }
    }
}

/// Launch on launch with nothing between them, each starting while the one
/// before it runs: the bits of a launch alone, the scratch left as it was. And
/// the same beside another stream's load, which keeps SMs and the memory from
/// the launches' blocks, so that one of them may come late and find its tasks
/// taken (whether one did is not counted).
#[test]
fn a_run_of_decode_mixes() {
    let Some((e, mut words)) = gpu() else { return };
    let mixes: Vec<Mix> = (0..3).map(|i| mix(&e, 40 + i).unwrap()).collect();
    let n = 4;
    let x = Rows::new(300, n);
    let run = |words: &mut Nvf4HcWords, wait: bool, beside: &mut dyn FnMut(usize)| {
        let mut state = e.to_device(&x.state).unwrap();
        let mut inject = e.to_device(&x.inject).unwrap();
        // a mix's rows are the next one's block output
        let mut rows = [
            e.to_device(&x.block).unwrap(),
            e.alloc(n * S.hidden).unwrap(),
        ];
        for i in 0..60 {
            let [a, b] = &mut rows;
            let (block, out) = if i % 2 == 0 { (a, b) } else { (b, a) };
            beside(i);
            e.nvf4_hc_chain(
                Nvf4HcChain {
                    mix: &mixes[i % 3].chain,
                    words,
                    state: &mut state,
                    block: Some(HcBlock::Rows(block)),
                    inject: &mut inject,
                    out,
                },
                n,
                S,
                EPS,
            )
            .unwrap();
            if wait {
                e.synchronize().unwrap();
            }
        }
        (e.to_host(&state).unwrap(), e.to_host(&inject).unwrap())
    };
    let alone = run(&mut words, true, &mut |_| {});
    assert!(alone.0.iter().all(|v| v.is_finite()));
    for sms in [0, 24] {
        e.lane_share(sms, 0, false).unwrap();
        for _ in 0..8 {
            let got = run(&mut words, false, &mut |_| {});
            assert!(
                same(&got.0, &alone.0) && same(&got.1, &alone.1),
                "sixty mixes in a row are not the sixty one by one ({sms} SMs)"
            );
        }
    }
    // beside a load: a stream of its own that scales up to 64 MB, launch
    // after launch, for as long as the run goes
    let other = e.fork_stream_at(true).unwrap();
    let mut junk = other.to_device(&vec![0.0f32; 1 << 24]).unwrap();
    let mut seed = 11u64;
    for sms in [0, 24] {
        e.lane_share(sms, 0, false).unwrap();
        for _ in 0..8 {
            let got = run(&mut words, false, &mut |i| {
                if i % 4 == 0 {
                    let n = 1usize << (18 + lcg(&mut seed) % 7);
                    other.scale(&mut junk, 1.0, n).unwrap();
                }
            });
            other.synchronize().unwrap();
            assert!(
                same(&got.0, &alone.0) && same(&got.1, &alone.1),
                "sixty mixes beside another stream's load are not the sixty one by one \
                 ({sms} SMs)"
            );
        }
    }
    e.lane_share(0, 0, false).unwrap();
}

/// A walk's planes where a captured launch reads them: at the same addresses
/// from replay to replay.
struct Walk {
    state: CudaSlice<f32>,
    inject: CudaSlice<f32>,
    rows: [CudaSlice<f32>; 2],
}

impl Walk {
    fn new(e: &GpuExecutor, n: usize) -> Self {
        Self {
            state: e.alloc(n * HW).unwrap(),
            inject: e.alloc(n * S.hc).unwrap(),
            rows: [
                e.alloc(n * S.hidden).unwrap(),
                e.alloc(n * S.hidden).unwrap(),
            ],
        }
    }

    /// `x`'s rows in it again
    fn load(&mut self, e: &GpuExecutor, x: &Rows) {
        e.upload_f32(&x.state, &mut self.state).unwrap();
        e.upload_f32(&x.inject, &mut self.inject).unwrap();
        e.upload_f32(&x.block, &mut self.rows[0]).unwrap();
    }

    /// `mixes` one behind the other, a mix's rows the next one's block output
    fn run(&mut self, e: &GpuExecutor, mixes: &[Mix], words: &mut Nvf4HcWords, n: usize) {
        for (i, m) in mixes.iter().enumerate() {
            let [a, b] = &mut self.rows;
            let (block, out) = if i % 2 == 0 { (a, b) } else { (b, a) };
            e.nvf4_hc_chain(
                Nvf4HcChain {
                    mix: &m.chain,
                    words,
                    state: &mut self.state,
                    block: Some(HcBlock::Rows(block)),
                    inject: &mut self.inject,
                    out,
                },
                n,
                S,
                EPS,
            )
            .unwrap();
        }
    }

    /// the state, the logits and the rows of the last of `count` mixes
    fn left(&self, e: &GpuExecutor, count: usize) -> [Vec<f32>; 3] {
        [&self.state, &self.inject, &self.rows[count % 2]].map(|p| e.to_host(p).unwrap())
    }
}

/// Three mixes captured in a graph and replayed, with launches of the
/// stream's own before, between and after the replays, one more now and then
/// to turn the halves of the scratch around: every replay the bits of the
/// launches one by one, and the scratch zero behind each. The words in which a
/// launch's blocks stay for one another are in it, so they hold in a replay as
/// in a launch of its own, whatever ran before (PdGate).
#[test]
fn a_captured_run_of_decode_mixes() {
    let Some(e) = common::gpu() else { return };
    let Some(mut words) = e.nvf4_hc_chain_words(S).unwrap() else {
        common::gb10_only(&e, "the decode mix in one launch (slot 1183)");
        return;
    };
    let mixes: Vec<Mix> = (0..3).map(|i| mix(&e, 40 + i).unwrap()).collect();
    let n = 4;
    let x = Rows::new(300, n);
    let zero = |words: &Nvf4HcWords, what: &str| {
        let w = words.scratch(&e).unwrap();
        if let Some(at) = w.iter().position(|&v| v != 0) {
            panic!(
                "{what}: word {at} of {} of the scratch is {:#x}",
                w.len(),
                w[at]
            );
        }
    };
    let mut walk = Walk::new(&e, n);
    walk.load(&e, &x);
    walk.run(&e, &mixes, &mut words, n);
    let want = walk.left(&e, 3);
    assert!(want.iter().flatten().all(|v| v.is_finite()));
    zero(&words, "three mixes launched");

    // (the stream's count of launches goes on while none of these runs)
    e.synchronize().unwrap();
    e.stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .unwrap();
    walk.run(&e, &mixes, &mut words, n);
    let graph = end_capture_no_flags(&e.stream)
        .unwrap()
        .expect("a graph of three launches");
    for pass in 0..48 {
        walk.load(&e, &x);
        match pass % 4 {
            0 | 1 => graph.launch().unwrap(),
            2 => walk.run(&e, &mixes, &mut words, n),
            _ => {
                walk.run(&e, &mixes[..1], &mut words, n);
                walk.load(&e, &x);
                graph.launch().unwrap();
            }
        }
        let got = walk.left(&e, 3);
        assert!(
            got.iter().zip(&want).all(|(a, b)| same(a, b)),
            "pass {pass}: not the bits of the three mixes launched one by one"
        );
        zero(&words, &format!("pass {pass}"));
    }

    // what a mix takes replayed and launched (stderr; a block that stays its
    // longest, PD_GATE_STAY, would add some 20 us to either)
    let time = |what: &str, run: &mut dyn FnMut()| {
        e.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..200 {
            run();
        }
        e.synchronize().unwrap();
        eprintln!(
            "{what}: {:.1} us a mix",
            t.elapsed().as_secs_f64() * 1e6 / 600.0
        );
    };
    time("replayed", &mut || graph.launch().unwrap());
    time("launched", &mut || walk.run(&e, &mixes, &mut words, n));
    zero(&words, "after the timed runs");
}
