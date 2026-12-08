//! The hyper-connection passes over an f16 state (slots 1062-1072) against
//! their f32 kernels. The contract a prompt walk relies on: an f16 pass is
//! the f32 pass with every state store rounded to nearest even (saturating
//! at +-65504), and whatever it computes from the state (norm statistics,
//! normalized rows, mmq bytes, inject logits, the rebuild consumers'
//! outputs) is the f32 kernel's over the state AS STORED - bit for bit. So
//! each leg runs the f16 kernel, then the f32 kernel on the widened f16
//! values, and compares everything. Qwen4-35B-A3B's geometry: hidden 2048,
//! 4 streams; 200 rows (two mmq groups, the second ragged).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use half::{bf16, f16};
use paddock_engine::gpu::{HcPlane, HcPlaneMut};

const HIDDEN: usize = 2048;
const HC: usize = 4;
const ROWS: usize = 200;
const W: usize = HC * HIDDEN;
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

/// The kernels' store: round to nearest even, saturating at the f16 max.
fn to_h(x: f32) -> f16 {
    f16::from_f32(x.clamp(-65504.0, 65504.0))
}

fn to_b(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| to_h(x)).collect()
}

fn widen(v: &[f16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

fn same_f32(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let bad: Vec<usize> = (0..a.len())
        .filter(|&i| a[i].to_bits() != b[i].to_bits())
        .collect();
    assert!(
        bad.is_empty(),
        "{what}: {} of {} differ, first [{}] {} vs {}",
        bad.len(),
        a.len(),
        bad[0],
        a[bad[0]],
        b[bad[0]]
    );
}

fn same_h16(what: &str, a: &[f16], b: &[f16]) {
    let bad = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(bad, 0, "{what}: {bad} of {} f16 values differ", a.len());
}

fn same_bf16(what: &str, a: &[bf16], b: &[bf16]) {
    let bad = a
        .iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(bad, 0, "{what}: {bad} of {} bf16 values differ", a.len());
}

#[test]
fn hc_state_passes_over_f16_are_the_f32_passes_on_what_is_stored() {
    let Some(e) = common::gpu() else { return };
    if !e.has_hc_h16() {
        common::missing("pack has no f16 hc-state passes (slots 1062-1072; rebuild packs/cuda)");
        return;
    }
    // the state: a residual stream's magnitudes, already f16 (what a walk
    // holds between passes); a block output, inject logits, norm weights
    let h0 = to_b(&det(ROWS * W, 21, 8.0));
    let block = det(ROWS * HIDDEN, 22, 1.5);
    let inj = det(ROWS * HC, 23, 6.0);
    let norm_w = det(W, 24, 0.4);
    let zeros = vec![0.0f32; ROWS * HIDDEN];
    let d_block = e.to_device(&block).unwrap();
    let d_zero = e.to_device(&zeros).unwrap();
    let d_inj = e.to_device(&inj).unwrap();
    let d_nw = e.to_device(&norm_w).unwrap();

    // ---- broadcast (1065) and the PLE add (1066): plain rounded stores
    let x = det(ROWS * HIDDEN, 25, 3.0);
    let d_x = e.to_device(&x).unwrap();
    let mut d_hb = e.f16_to_device(&vec![f16::ZERO; ROWS * W]).unwrap();
    e.q4x_hc_bcast_h16(&d_x, &mut d_hb, ROWS, HC, HIDDEN)
        .unwrap();
    let want: Vec<f16> = (0..ROWS * W)
        .map(|i| to_h(x[(i / W) * HIDDEN + i % HIDDEN]))
        .collect();
    same_h16("bcast", &e.to_host_f16_len(&d_hb, ROWS * W).unwrap(), &want);
    // the add, with a few values pushed past the f16 range: they saturate
    let mut add = det(ROWS * W, 26, 0.7);
    for k in 0..16 {
        add[k * 997] = if k % 2 == 0 { 1.0e6 } else { -1.0e6 };
    }
    let d_add = e.to_device(&add).unwrap();
    let mut d_ha = e.f16_to_device(&h0).unwrap();
    e.q4x_hc_add_h16(&mut d_ha, &d_add, ROWS * W).unwrap();
    let want: Vec<f16> = h0
        .iter()
        .zip(&add)
        .map(|(h, a)| to_h(h.to_f32() + a))
        .collect();
    let got = e.to_host_f16_len(&d_ha, ROWS * W).unwrap();
    same_h16("add", &got, &want);
    assert!(
        got.iter().all(|v| v.is_finite()),
        "a saturating store went infinite"
    );
    // the widen (1072): exact, at offsets
    let mut d_w = e.to_device(&vec![f32::NAN; 3 * W + 5]).unwrap();
    e.q4x_hc_widen_h16(&d_ha, 7 * W, &mut d_w, 5, 3 * W)
        .unwrap();
    same_f32(
        "widen",
        &e.to_host(&d_w).unwrap()[5..],
        &widen(&got[7 * W..10 * W]),
    );
    eprintln!("bcast + add (saturating) + widen: rounded stores of the f32 values");

    // ---- the plain combine (1064) and its offset form: the f32 combine's
    // state, rounded
    let mut d_f = e.to_device(&widen(&h0)).unwrap();
    e.q4x_hc_combine(
        HcPlaneMut::F32(&mut d_f),
        &d_block,
        &d_inj,
        ROWS,
        HC,
        HIDDEN,
    )
    .unwrap();
    let want = to_b(&e.to_host(&d_f).unwrap());
    let mut d_b = e.f16_to_device(&h0).unwrap();
    e.q4x_hc_combine(
        HcPlaneMut::F16(&mut d_b),
        &d_block,
        &d_inj,
        ROWS,
        HC,
        HIDDEN,
    )
    .unwrap();
    same_h16(
        "combine",
        &e.to_host_f16_len(&d_b, ROWS * W).unwrap(),
        &want,
    );
    let mut pad = vec![9.0f32; 37];
    pad.extend_from_slice(&inj);
    let d_inj_at = e.to_device(&pad).unwrap();
    let mut d_b = e.f16_to_device(&h0).unwrap();
    e.q4x_hc_combine_at(
        HcPlaneMut::F16(&mut d_b),
        &d_block,
        &d_inj_at,
        37,
        ROWS,
        HC,
        HIDDEN,
    )
    .unwrap();
    same_h16(
        "combine_at",
        &e.to_host_f16_len(&d_b, ROWS * W).unwrap(),
        &want,
    );
    eprintln!("combine: the f32 state, rounded");

    // ---- the fused combine + norm family (1067-1070). Leg A: the f16
    // state after the pass is the f32 pass's state, rounded. Leg B: every
    // other output equals the f32 kernel's over that stored state (block
    // output zero, so the f32 pass leaves the state as it reads it).
    let groups = ROWS.div_ceil(128);
    let yq_len = groups * W.div_ceil(128) * 128 * 144;
    let w_inj = det(HC * W, 27, 0.02);
    let d_winj = e.to_device(&w_inj).unwrap();
    let mut aux_host = norm_w.clone();
    aux_host.extend(std::iter::repeat_n(0.0f32, ROWS * HC));
    for variant in ["norm", "q8mmq", "ns", "nsi"] {
        // runs one variant over `h`; returns (xn, yq, aux, ip, inj_out)
        let run = |h: HcPlaneMut<'_>, bo: &cudarc::driver::CudaSlice<f32>| {
            let mut xn = e.to_device(&vec![f32::NAN; ROWS * W]).unwrap();
            let mut yq = e.to_device_u8(&vec![0xa5u8; yq_len]).unwrap();
            let mut aux = e.to_device(&aux_host).unwrap();
            let mut ip = e.to_device(&vec![f32::NAN; ROWS * HC * 4]).unwrap();
            let mut inj_out = e.to_device(&vec![f32::NAN; ROWS * HC]).unwrap();
            match variant {
                "norm" => e
                    .q4x_combine_norm(
                        h, bo, &d_inj, 0, &d_nw, &mut xn, None, ROWS, HC, HIDDEN, EPS,
                    )
                    .unwrap(),
                "q8mmq" => e
                    .q4x_combine_norm_q8mmq(
                        h, bo, &d_inj, 0, &d_nw, &mut xn, &mut yq, ROWS, HC, HIDDEN, EPS, 128,
                    )
                    .unwrap(),
                "ns" => e
                    .q4x_combine_norm_q8mmq_ns(
                        h, bo, &d_inj, 0, &d_nw, &mut aux, W, &mut yq, ROWS, HC, HIDDEN, EPS, 128,
                    )
                    .unwrap(),
                _ => e
                    .q4x_combine_norm_q8mmq_nsi(
                        h,
                        bo,
                        Some((&d_inj, 0)),
                        &d_nw,
                        &mut aux,
                        W,
                        &mut yq,
                        &d_winj,
                        &mut ip,
                        &mut inj_out,
                        ROWS,
                        HC,
                        HIDDEN,
                        EPS,
                        128,
                    )
                    .unwrap(),
            }
            (
                e.to_host(&xn).unwrap(),
                e.to_host_u8_len(&yq, yq_len).unwrap(),
                e.to_host(&aux).unwrap(),
                e.to_host(&ip).unwrap(),
                e.to_host(&inj_out).unwrap(),
            )
        };
        // leg A
        let mut d_f = e.to_device(&widen(&h0)).unwrap();
        let _ = run(HcPlaneMut::F32(&mut d_f), &d_block);
        let want = to_b(&e.to_host(&d_f).unwrap());
        let mut d_b = e.f16_to_device(&h0).unwrap();
        let got = run(HcPlaneMut::F16(&mut d_b), &d_block);
        let stored = e.to_host_f16_len(&d_b, ROWS * W).unwrap();
        same_h16(&format!("{variant}: state"), &stored, &want);
        // leg B
        let mut d_f = e.to_device(&widen(&stored)).unwrap();
        let refr = run(HcPlaneMut::F32(&mut d_f), &d_zero);
        same_f32(
            &format!("{variant}: state through a zero block"),
            &e.to_host(&d_f).unwrap(),
            &widen(&stored),
        );
        if variant == "norm" || variant == "q8mmq" {
            same_f32(&format!("{variant}: xn"), &got.0, &refr.0);
        }
        if variant != "norm" {
            assert!(got.1 == refr.1, "{variant}: mmq bytes differ");
        }
        if variant == "ns" || variant == "nsi" {
            same_f32(&format!("{variant}: aux (norm_w | 1/rms)"), &got.2, &refr.2);
        }
        if variant == "nsi" {
            same_f32("nsi: inject partials", &got.3, &refr.3);
            same_f32("nsi: inject logits", &got.4, &refr.4);
        }
        eprintln!("combine_norm {variant}: state rounded, outputs = f32 over the stored state");
    }

    // ---- readers: the grouped norm (1062), the inject rebuild (1063) and
    // the mix GEMM rebuild (1071) - the f32 kernels on the widened values
    let hb = to_b(&det(ROWS * W, 28, 8.0));
    let hf = widen(&hb);
    let d_hb = e.f16_to_device(&hb).unwrap();
    let d_hf = e.to_device(&hf).unwrap();

    let mut o1 = e.to_device(&vec![f32::NAN; ROWS * W]).unwrap();
    let mut o2 = e.to_device(&vec![f32::NAN; ROWS * W]).unwrap();
    let mut m1 = e.to_device_bf16(&vec![bf16::ZERO; ROWS * W]).unwrap();
    let mut m2 = e.to_device_bf16(&vec![bf16::ZERO; ROWS * W]).unwrap();
    e.q4x_group_norm_1p_hc(
        HcPlane::F32(&d_hf),
        &d_nw,
        &mut o1,
        Some(&mut m1),
        ROWS,
        HC,
        HIDDEN,
        EPS,
    )
    .unwrap();
    e.q4x_group_norm_1p_hc(
        HcPlane::F16(&d_hb),
        &d_nw,
        &mut o2,
        Some(&mut m2),
        ROWS,
        HC,
        HIDDEN,
        EPS,
    )
    .unwrap();
    same_f32(
        "group norm",
        &e.to_host(&o1).unwrap(),
        &e.to_host(&o2).unwrap(),
    );
    same_bf16(
        "group norm mirror",
        &e.to_host_bf16(&m1).unwrap(),
        &e.to_host_bf16(&m2).unwrap(),
    );

    // aux = [norm_w | 1/rms]: any positive scales do for a reader's identity
    let mut aux_r = norm_w.clone();
    aux_r.extend(det(ROWS * HC, 29, 0.5).iter().map(|x| 0.1 + x.abs()));
    let d_aux = e.to_device(&aux_r).unwrap();
    let w_in = det(HC * W, 30, 0.02);
    let d_win = e.to_device(&w_in).unwrap();
    let mut i1 = e.to_device(&vec![f32::NAN; ROWS * HC]).unwrap();
    let mut i2 = e.to_device(&vec![f32::NAN; ROWS * HC]).unwrap();
    e.q4x_hc_inject_rn(
        &d_win,
        HcPlane::F32(&d_hf),
        &d_aux,
        &mut i1,
        HIDDEN,
        HC,
        HC,
        ROWS,
    )
    .unwrap();
    e.q4x_hc_inject_rn(
        &d_win,
        HcPlane::F16(&d_hb),
        &d_aux,
        &mut i2,
        HIDDEN,
        HC,
        HC,
        ROWS,
    )
    .unwrap();
    same_f32(
        "inject rebuild",
        &e.to_host(&i1).unwrap(),
        &e.to_host(&i2).unwrap(),
    );

    // the mix up-projection: a Q8_0 [W -> 4 x hidden] plane over the mmq rows
    // of some activation; the epilogue rebuilds the normalized state from h
    let n_blocks = W * W / 32;
    let mut raw = Vec::with_capacity(n_blocks * 34);
    let qs = det(n_blocks * 32, 31, 250.0);
    for b in 0..n_blocks {
        let sc = half::f16::from_f32(0.0005 + (b % 13) as f32 * 0.0001);
        raw.extend_from_slice(&sc.to_le_bytes());
        raw.extend(qs[b * 32..b * 32 + 32].iter().map(|v| (*v as i8) as u8));
    }
    let wq = e.repack_q8_blocks(&raw, vec![W, W]).unwrap();
    let act = det(ROWS * W, 32, 2.0);
    let d_act = e.to_device(&act).unwrap();
    let yq_len = W.div_ceil(128) * ROWS.next_multiple_of(128) * 144;
    let mut yq = e.to_device_u8(&vec![0u8; yq_len]).unwrap();
    e.quantize_q8_mmq_rows(&d_act, 0, &mut yq, W, ROWS).unwrap();
    let mut g1 = e.to_device(&vec![f32::NAN; ROWS * HIDDEN]).unwrap();
    let mut g2 = e.to_device(&vec![f32::NAN; ROWS * HIDDEN]).unwrap();
    e.q8_0_gemm_mmq_pipe_hcmix_rn(&wq, &yq, HcPlane::F32(&d_hf), &d_aux, &mut g1, ROWS, HIDDEN)
        .unwrap();
    e.q8_0_gemm_mmq_pipe_hcmix_rn(&wq, &yq, HcPlane::F16(&d_hb), &d_aux, &mut g2, ROWS, HIDDEN)
        .unwrap();
    same_f32(
        "mix GEMM rebuild",
        &e.to_host(&g1).unwrap(),
        &e.to_host(&g2).unwrap(),
    );
    eprintln!("group norm, inject and mix rebuilds: the f32 kernels on the stored values");
}
