//! Gate for Nemotron's experts on the W4A16 prefill tile (slots 1085 / 1086),
//! a W4A16 export's prompt passes, against the W16 pair (slots 680 / 681)
//! those rows ran before, on real checkpoint planes (layer 1, tiled):
//!
//!   - the same class: bf16 activations against the exactly decoded weights,
//!     f32 accumulation - the relu^2 activations and the partials inside a
//!     bf16 step of the W16 pair's, as relative L2 and as worst error over
//!     the largest value (the two sum K in different orders, and the tile's
//!     partials are bf16 where the pair's are f32);
//!   - row invariance: a row alone lands the bits it lands inside a full
//!     pass (the tile reads only its own token column).
//!
//! The shared expert routes as one expert over every row and lands at slot k.
//! CUDA + pack gated; needs the Nemotron NVFP4 checkpoint.
// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use cudarc::driver::CudaSlice;
use paddock_engine::gpu::{GpuExecutor, NVPF_MOE_BLOCK, Nvf4MoePlane};
use paddock_models::modelopt::nvfp4_view;
use paddock_models::safetensors::ShardedSafetensors;

const CKPT_ENV: &str = "NEMOTRON_NVFP4_DIR";
const CKPT_DIR: &str = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4";

fn checkpoint() -> Option<ShardedSafetensors> {
    let dir = common::model_dir(CKPT_ENV, &[CKPT_DIR])?;
    ShardedSafetensors::open_dir(&dir).ok()
}

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect()
}

fn bf16_up(exec: &GpuExecutor, x: &[f32]) -> CudaSlice<half::bf16> {
    let d = exec.to_device(x).unwrap();
    let mut o = exec.stream_alloc_bf16(x.len()).unwrap();
    exec.convert_f32_bf16(&d, &mut o, x.len()).unwrap();
    o
}

struct Planes {
    up: Nvf4MoePlane,
    dn: Nvf4MoePlane,
    shu: Nvf4MoePlane,
    shd: Nvf4MoePlane,
    n_e: usize,
    ff: usize,
    in_dim: usize,
    embd: usize,
}

/// The W16 pair over `rows` rows: (activations, f32 partials [rows][k+1][embd])
fn w16(
    exec: &GpuExecutor,
    p: &Planes,
    idx: &[u32],
    w: &[f32],
    x: &[f32],
    k: usize,
) -> (Vec<f32>, Vec<f32>) {
    let rows = idx.len() / k;
    let nb = rows * k / 32 + p.n_e + 1;
    let d_idx = exec.to_device_u32(idx).unwrap();
    let d_w = exec.to_device(w).unwrap();
    let x16 = bf16_up(exec, x);
    let mut srow = exec.alloc_u32(nb * 32).unwrap();
    let mut sslot = exec.alloc_u32(nb * 32).unwrap();
    let mut bexp = exec.alloc_u32(nb).unwrap();
    exec.moe_align_bm(
        &d_idx, &mut srow, &mut sslot, &mut bexp, rows, k, p.n_e, 32, nb,
    )
    .unwrap();
    let aw = k * p.ff + p.ff;
    let mut act = exec.stream_alloc_bf16(rows * aw).unwrap();
    let mut part = exec.alloc(rows * (k + 1) * p.embd).unwrap();
    exec.nvf4_moe_up_relu2_w16(
        &p.up, &p.shu, &srow, &sslot, &bexp, &x16, &mut act, k, nb, rows,
    )
    .unwrap();
    exec.nvf4_moe_down_part_w16(
        &p.dn, &p.shd, &srow, &sslot, &bexp, &d_w, &act, &mut part, k, nb, rows,
    )
    .unwrap();
    let act = exec.to_host_bf16(&act).unwrap();
    (
        act.iter().map(|v| v.to_f32()).collect(),
        exec.to_host(&part).unwrap(),
    )
}

/// The prefill tile over `rows` rows: (activation bits, bf16 partial bits)
fn pf16(
    exec: &GpuExecutor,
    p: &Planes,
    idx: &[u32],
    w: &[f32],
    x: &[f32],
    k: usize,
) -> (Vec<u16>, Vec<u16>) {
    let rows = idx.len() / k;
    let bm = NVPF_MOE_BLOCK;
    let nb = (rows * k).div_ceil(bm) + p.n_e;
    let nbs = rows.div_ceil(bm);
    let d_idx = exec.to_device_u32(idx).unwrap();
    let d_sh = exec.to_device_u32(&vec![0u32; rows]).unwrap();
    let d_w = exec.to_device(w).unwrap();
    let x16 = bf16_up(exec, x);
    let mut sr = exec.alloc_u32(nb * bm).unwrap();
    let mut ss = exec.alloc_u32(nb * bm).unwrap();
    let mut be = exec.alloc_u32(nb).unwrap();
    let mut shr = exec.alloc_u32(nbs * bm).unwrap();
    let mut shs = exec.alloc_u32(nbs * bm).unwrap();
    let mut she = exec.alloc_u32(nbs).unwrap();
    exec.moe_align_bm(&d_idx, &mut sr, &mut ss, &mut be, rows, k, p.n_e, bm, nb)
        .unwrap();
    exec.moe_align_bm(&d_sh, &mut shr, &mut shs, &mut she, rows, 1, 1, bm, nbs)
        .unwrap();
    let aw = k * p.ff + p.ff;
    let mut act = exec.stream_alloc_bf16(rows * aw).unwrap();
    let mut part = exec.alloc(rows * (k + 1) * p.embd / 2).unwrap();
    let routed = (&sr, &ss, &be);
    let shared = (&shr, &shs, &she);
    exec.nvf4_pf_moe_r2(&p.up, routed, (&x16, p.in_dim), &mut act, (aw, 0), nb)
        .unwrap();
    exec.nvf4_pf_moe_r2(
        &p.shu,
        shared,
        (&x16, p.in_dim),
        &mut act,
        (aw, k * p.ff),
        nbs,
    )
    .unwrap();
    exec.nvf4_pf_moe_dn_np(
        &p.dn,
        routed,
        Some(&d_w),
        (&act, aw, 0),
        &mut part,
        (k, k + 1, 0),
        nb,
    )
    .unwrap();
    exec.nvf4_pf_moe_dn_np(
        &p.shd,
        shared,
        None,
        (&act, aw, k * p.ff),
        &mut part,
        (1, k + 1, k),
        nbs,
    )
    .unwrap();
    let act = exec.to_host_bf16(&act).unwrap();
    // bf16 partials in the f32 buffer's bytes
    let part = exec.to_host(&part).unwrap();
    let pb: Vec<u16> = part
        .iter()
        .flat_map(|v| {
            let b = v.to_bits();
            [b as u16, (b >> 16) as u16]
        })
        .collect();
    (act.iter().map(|v| v.to_bits()).collect(), pb)
}

fn bf(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// (relative L2 distance, worst |a - b| over the set's largest |b|)
fn dist(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut worst, mut peak) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64) - (*y as f64);
        num += d * d;
        den += (*y as f64) * (*y as f64);
        worst = worst.max(d.abs());
        peak = peak.max((*y as f64).abs());
    }
    (
        (num / den.max(f64::MIN_POSITIVE)).sqrt(),
        worst / peak.max(f64::MIN_POSITIVE),
    )
}

#[test]
fn pf16_matches_the_w16_pair_and_is_row_invariant() {
    let Some(exec) = common::gpu() else { return };
    let Some(st) = checkpoint() else {
        common::missing("no nemotron checkpoint");
        return;
    };
    if !exec.has_nvf4_moe_w16() || !exec.has_nvf4_pf_moe_r2() {
        common::missing("pack has no W16 pair or prefill tile (slots 680/681, 1085/1086)");
        return;
    }
    let n_e = 8usize;
    let (mut up_p, mut up_s, mut up_s2) = (Vec::new(), Vec::new(), Vec::new());
    let (mut dn_p, mut dn_s, mut dn_s2) = (Vec::new(), Vec::new(), Vec::new());
    let mut views = Vec::new();
    for e in 0..n_e {
        let u = nvfp4_view(&st, &format!("backbone.layers.1.mixer.experts.{e}.up_proj")).unwrap();
        let d = nvfp4_view(
            &st,
            &format!("backbone.layers.1.mixer.experts.{e}.down_proj"),
        )
        .unwrap();
        up_p.extend_from_slice(u.packed);
        up_s.extend_from_slice(u.scales);
        up_s2.push(u.scale2);
        dn_p.extend_from_slice(d.packed);
        dn_s.extend_from_slice(d.scales);
        dn_s2.push(d.scale2);
        views.push((u, d));
    }
    let (ff, in_dim, embd) = (views[0].0.n, views[0].0.k, views[0].1.n);
    // expert 5 doubles as the shared expert on its own planes
    let sh = &views[5];
    let p = Planes {
        up: exec
            .nvf4_moe_upload_tiled(&up_p, &up_s, &up_s2, n_e, ff, in_dim)
            .unwrap(),
        dn: exec
            .nvf4_moe_upload_tiled(&dn_p, &dn_s, &dn_s2, n_e, embd, ff)
            .unwrap(),
        shu: exec
            .nvf4_moe_upload_tiled(sh.0.packed, sh.0.scales, &[sh.0.scale2], 1, ff, in_dim)
            .unwrap(),
        shd: exec
            .nvf4_moe_upload_tiled(sh.1.packed, sh.1.scales, &[sh.1.scale2], 1, embd, ff)
            .unwrap(),
        n_e,
        ff,
        in_dim,
        embd,
    };
    let k = 3usize;
    let aw = k * ff + ff;
    let pw = (k + 1) * embd;
    for rows in [300usize, 1100] {
        let idx: Vec<u32> = (0..rows)
            .flat_map(|r| [(r % 8) as u32, ((r + 3) % 8) as u32, ((r + 5) % 8) as u32])
            .collect();
        let topk_w: Vec<f32> = det(rows * k, 7 + rows as u64)
            .iter()
            .map(|v| 0.2 + 0.1 * v)
            .collect();
        let x: Vec<f32> = det(rows * in_dim, 91 + rows as u64)
            .iter()
            .map(|v| 2.0 * v)
            .collect();
        let (a16, p16) = w16(&exec, &p, &idx, &topk_w, &x, k);
        let (apf, ppf) = pf16(&exec, &p, &idx, &topk_w, &x, k);
        let apf_f: Vec<f32> = apf.iter().map(|&b| bf(b)).collect();
        let ppf_f: Vec<f32> = ppf[..rows * pw].iter().map(|&b| bf(b)).collect();
        assert!(
            ppf_f.iter().all(|v| v.is_finite()),
            "{rows} rows: non-finite partials"
        );
        let ((la, ma), (lp, mp)) = (dist(&apf_f, &a16), dist(&ppf_f, &p16));
        // a bf16 rounding is <= 2^-9 of a value: the tile's activations and
        // its bf16 partials carry one each beside the pair's, the downs sum
        // slightly different activations - all far inside a bf16 step
        assert!(
            la <= 1.0 / 256.0 && ma <= 1.0 / 128.0,
            "{rows} rows: activations {la:.2e} (L2) / {ma:.2e} (worst / peak) from the W16 pair"
        );
        assert!(
            lp <= 1.0 / 256.0 && mp <= 1.0 / 128.0,
            "{rows} rows: partials {lp:.2e} (L2) / {mp:.2e} (worst / peak) from the W16 pair"
        );
        for r in [0usize, rows / 2, rows - 1] {
            let (a1, p1) = pf16(
                &exec,
                &p,
                &idx[r * k..(r + 1) * k],
                &topk_w[r * k..(r + 1) * k],
                &x[r * in_dim..(r + 1) * in_dim],
                k,
            );
            assert_eq!(
                a1[..aw],
                apf[r * aw..(r + 1) * aw],
                "{rows} rows: row {r}'s activations alone"
            );
            assert_eq!(
                p1[..pw],
                ppf[r * pw..(r + 1) * pw],
                "{rows} rows: row {r}'s partials alone"
            );
        }
        eprintln!(
            "[pf16] {rows} rows from the W16 pair: activations {la:.2e} L2 / {ma:.2e} worst, \
             partials {lp:.2e} L2 / {mp:.2e} worst; rows alone bit-identical"
        );
    }
}
