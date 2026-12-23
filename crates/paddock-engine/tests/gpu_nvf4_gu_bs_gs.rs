//! Bit gate for the calibrated gate|up pair (slot 1084) against the block-only
//! pair it extends (slot 631). The two differ only in how the SwiGLU output's
//! 16-blocks are scaled for the down: block-only takes SF = e4m3(amax/6), the
//! calibrated twin SF = e4m3(gs * amax/6) against the checkpoint's static
//! global. So with the planes' own scale2 passed explicitly:
//!
//! - gs = 1 must land the block-only bytes exactly (same SF, same 1/SF);
//! - gs = 4 must land the same e2m1 codes and every SF two binades up (+16 in
//!   the e4m3 byte), wherever SF sits in the normal range with room to move.
//!
//! The globals are one an expert (the block's expert's, indexed by the
//! kernel): a mixed set - 1 on even experts, 4 on odd - must land each row
//! under its own expert's rule.
//!
//! Synthetic planes at Qwen4-35B-A3B's expert shape (2048 -> 512, top-8),
//! trimmed in expert count, their globals sized so the SwiGLU output sits in
//! e4m3's normal range: a block whose amax/6 rounds to zero is where the two
//! part ways by design (block-only bumps it to the smallest subnormal, the
//! calibrated twin zeroes the block against its global).

mod common;

use paddock_engine::gpu::{GpuExecutor, Nvf4MoePlane};

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len).map(|_| lcg(&mut s) as u8).collect()
}

/// e4m3 scales of modest magnitude so the products stay in range
fn scale_bytes(seed: u64, len: usize) -> Vec<u8> {
    bytes(seed, len).iter().map(|b| 0x30 | (b & 0x07)).collect()
}

/// `k` distinct experts a token
fn route(tokens: usize, k: usize, n_expert: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    let mut idx = Vec::with_capacity(tokens * k);
    for _ in 0..tokens {
        let mut picked: Vec<u32> = Vec::with_capacity(k);
        while picked.len() < k {
            let e = (lcg(&mut s) % n_expert as u64) as u32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        idx.extend(picked);
    }
    idx
}

fn plane(exec: &GpuExecutor, seed: u64, n_expert: usize, ff: usize, in_dim: usize) -> Nvf4MoePlane {
    exec.nvf4_moe_upload(
        &bytes(seed, n_expert * ff * in_dim / 2),
        &scale_bytes(seed + 1, n_expert * ff * in_dim / 16),
        &(0..n_expert)
            .map(|e| 0.05 + 0.002 * e as f32)
            .collect::<Vec<_>>(),
        n_expert,
        ff,
        in_dim,
    )
    .expect("plane")
}

#[test]
fn calibrated_pair_is_the_block_pair_against_its_global() {
    let Some(exec) = common::gpu() else {
        return;
    };
    if !exec.has_nvf4_moe_gu_swiglu_bs() || !exec.has_nvf4_moe_gu_swiglu_bs_gs() {
        common::missing("pack has no calibrated NVFP4 gate|up pair (slot 1084)");
        return;
    }
    let (n_expert, in_dim, ff, k, tokens) = (32usize, 2048usize, 512usize, 8usize, 96usize);
    let gate = plane(&exec, 11, n_expert, ff, in_dim);
    let up = plane(&exec, 13, n_expert, ff, in_dim);
    let idx = route(tokens, k, n_expert, 21);
    let mut s = 0x5eedu64;
    let x: Vec<f32> = (0..tokens * in_dim)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32) - 0.5)
        .collect();

    let pairs = tokens * k;
    let nb = (pairs + n_expert * 31)
        .div_ceil(32)
        .min(pairs.div_ceil(32) + n_expert);
    let d_idx = exec.to_device_u32(&idx).expect("idx");
    let d_x = exec.to_device(&x).expect("x");
    let mut xq = exec.alloc_i8(tokens * in_dim / 2).expect("xq");
    let mut xs = exec.alloc_u8(tokens * in_dim / 16).expect("xs");
    exec.quantize_nvf4(&d_x, &mut xq, &mut xs, tokens * in_dim)
        .expect("quantize_nvf4");
    let mut srow = exec.alloc_u32(nb * 32).expect("srow");
    let mut sslot = exec.alloc_u32(nb * 32).expect("sslot");
    let mut bexp = exec.alloc_u32(nb).expect("bexp");
    exec.moe_align_at(
        &d_idx, 0, &mut srow, &mut sslot, &mut bexp, tokens, k, n_expert, nb,
    )
    .expect("moe_align");
    // blocks past the used ones carry no sorted rows at all (moe_align pads
    // only the blocks it fills): their expert is PAD, as the kernels read it
    let rows = exec.to_host_u32_len(&srow, nb * 32).expect("srow");
    let experts = exec.to_host_u32_len(&bexp, nb).expect("bexp");
    let live: Vec<usize> = (0..nb * 32)
        .filter(|&p| experts[p / 32] != u32::MAX && rows[p] != u32::MAX)
        .collect();
    assert_eq!(live.len(), pairs, "every (token, slot) sorted once");

    let run = |gs: Option<Vec<f32>>| -> (Vec<u8>, Vec<u8>) {
        let mut fq = exec.alloc_u8_filled(nb * 32 * ff / 2, 0xA5).expect("fq");
        let mut fs = exec.alloc_u8_filled(nb * 32 * ff / 16, 0xA5).expect("fs");
        match gs {
            None => exec
                .nvf4_moe_gu_swiglu_bs(&gate, &up, &srow, &bexp, &xq, &xs, &mut fq, &mut fs, nb, 0)
                .expect("gu bs"),
            Some(g) => exec
                .nvf4_moe_gu_swiglu_bs_gs(
                    &gate,
                    &up,
                    (&gate.scale2, &up.scale2, &exec.to_device(&g).expect("gs")),
                    &srow,
                    &bexp,
                    (&xq, &xs),
                    (&mut fq, &mut fs),
                    nb,
                    0,
                )
                .expect("gu bs gs"),
        }
        (
            exec.to_host_u8_len(&fq, nb * 32 * ff / 2).expect("fq"),
            exec.to_host_u8_len(&fs, nb * 32 * ff / 16).expect("fs"),
        )
    };
    let (q0, s0) = run(None);
    let (q1, s1) = run(Some(vec![1.0; n_expert]));
    let mixed: Vec<f32> = (0..n_expert)
        .map(|e| if e % 2 == 0 { 1.0 } else { 4.0 })
        .collect();
    let (qm, sm) = run(Some(mixed));

    let (qr, sr) = (ff / 2, ff / 16);
    let (mut shifted, mut normal, mut odd_blocks) = (0usize, 0usize, 0usize);
    for &p in &live {
        let row = |v: &[u8], w: usize| v[p * w..(p + 1) * w].to_vec();
        assert_eq!(row(&q0, qr), row(&q1, qr), "gs 1: fq row {p}");
        assert_eq!(row(&s0, sr), row(&s1, sr), "gs 1: fs row {p}");
        if experts[p / 32] % 2 == 0 {
            assert_eq!(row(&q0, qr), row(&qm, qr), "mixed, even expert: fq row {p}");
            assert_eq!(row(&s0, sr), row(&sm, sr), "mixed, even expert: fs row {p}");
            continue;
        }
        for b in 0..sr {
            odd_blocks += 1;
            let (a, c) = (s0[p * sr + b], sm[p * sr + b]);
            let exp = (a >> 3) & 0x0F;
            // normal SF with two binades of headroom below e4m3's top (448)
            if (1..=12).contains(&exp) {
                normal += 1;
                assert_eq!(
                    c,
                    a + 16,
                    "gs 4: SF of row {p} block {b} not two binades up"
                );
                let cols = (p * qr + b * 8)..(p * qr + b * 8 + 8);
                assert_eq!(
                    q0[cols.clone()],
                    qm[cols],
                    "gs 4: codes of row {p} block {b}"
                );
                shifted += 1;
            }
        }
    }
    assert!(
        odd_blocks > 0 && normal * 10 >= odd_blocks * 9,
        "too few normal-range blocks to say anything: {normal} of {odd_blocks}"
    );
    eprintln!(
        "{pairs} pairs in {nb} blocks: gs 1 bit-identical; mixed globals: even experts \
         bit-identical, odd experts shifted {shifted} of {odd_blocks} SFs"
    );
}

/// Slot 1102 against the two passes it fuses: `swiglu` (in place into the
/// gate plane) then `quantize_nvf4_gs` of it - the same codes and the same
/// scales, byte for byte. Muse Glimmer 1.5's dense FFN width (19968) at an
/// odd row count, values spread wide enough to fill every e2m1 code and
/// clip, at two static scales.
#[test]
fn swiglu_quantize_gs_is_the_two_passes() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_swiglu_quantize_nvf4_gs() {
        common::missing("pack has no swiglu_quantize_nvf4_gs (slot 1102) - rebuild packs/cuda");
        return;
    }
    let (rows, ff) = (37usize, 19968usize);
    let n = rows * ff;
    let mut s = 0x1102u64;
    let mut val = |spread: f32| {
        let u = lcg(&mut s) as f32 / (1u64 << 31) as f32;
        let v = lcg(&mut s) as f32 / (1u64 << 31) as f32;
        // a heavy-ish tail: mostly small, now and then large
        spread * (u - 0.5) * (1.0 + 12.0 * v * v * v)
    };
    let gate: Vec<f32> = (0..n).map(|_| val(6.0)).collect();
    let up: Vec<f32> = (0..n).map(|_| val(3.0)).collect();
    for gs in [1.0f32 / 0.04, 1.0 / 0.31] {
        let mut d_gate = exec.to_device(&gate).expect("gate");
        let d_up = exec.to_device(&up).expect("up");
        let (mut q_ref, mut s_ref) = (
            exec.alloc_i8(n / 2).unwrap(),
            exec.alloc_u8(n / 16).unwrap(),
        );
        let (mut q_got, mut s_got) = (
            exec.alloc_i8(n / 2).unwrap(),
            exec.alloc_u8(n / 16).unwrap(),
        );
        exec.swiglu_quantize_nvf4_gs(&d_gate, &d_up, &mut q_got, &mut s_got, n, gs)
            .expect("fused");
        exec.swiglu(&mut d_gate, &d_up, n).expect("swiglu");
        exec.quantize_nvf4_gs(&d_gate, &mut q_ref, &mut s_ref, n, gs)
            .expect("quantize");
        let (qr, qg) = (
            exec.to_host_i8(&q_ref).unwrap(),
            exec.to_host_i8(&q_got).unwrap(),
        );
        let (sr, sg) = (
            exec.to_host_u8_len(&s_ref, n / 16).unwrap(),
            exec.to_host_u8_len(&s_got, n / 16).unwrap(),
        );
        let codes = qr.iter().zip(&qg).filter(|(a, b)| a != b).count();
        let scales = sr.iter().zip(&sg).filter(|(a, b)| a != b).count();
        let zero = sr.iter().filter(|&&b| b == 0).count();
        println!("gs {gs}: {codes} code bytes, {scales} scales differ ({zero} zero scales)");
        assert_eq!(
            (codes, scales),
            (0, 0),
            "gs {gs}: the fused pass moved bits"
        );
    }
}

/// Slot 1105: one SWQ GEMM over the gate and up planes, landing the down's
/// codes, against the path it replaces - the shared input quantized once,
/// the f4 GEMM on each plane (f32 planes), slot 1102 - byte for byte. Muse
/// Glimmer 1.5's FFN shape (6656 -> 19968, every layer's gate and up sharing
/// their scales) and a small ragged one (rows off the 128-column tile).
#[test]
fn swq2_gs_is_the_split_gemms_and_1102() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_nvf4_gemm_f4t_swq2_gs()
        || !exec.has_swiglu_quantize_nvf4_gs()
        || !exec.has_quantize_nvf4_gs()
    {
        common::missing("pack has no slots 971 / 1102 / 1105 - rebuild packs/cuda");
        return;
    }
    // scale2 puts the landed sums at O(1) (a vacuous gate quantizes to zero)
    for (k, ff, rows, seed, scale2) in [
        (512usize, 1088usize, 300usize, 7u64, 0.02f32),
        (6656, 19968, 160, 11, 0.006),
    ] {
        let tag = format!("[{k} -> {ff}] x {rows}");
        let up_plane = |sd: u64| {
            exec.nvf4_upload(
                &bytes(sd, ff * k / 2),
                &scale_bytes(sd + 1, ff * k / 16),
                scale2,
                ff,
                k,
            )
            .expect("plane")
        };
        let (g, u) = (up_plane(seed), up_plane(seed + 100));
        let mut s = seed;
        let x: Vec<f32> = (0..rows * k)
            .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32 - 0.5) * 8.0)
            .collect();
        let d_x = exec.to_device(&x).expect("x");
        let (act, act_down) = (0.021f32, 0.083f32);
        let (mut xq, mut xs) = (
            exec.alloc_i8(rows * k / 2).unwrap(),
            exec.alloc_u8(rows * k / 16).unwrap(),
        );
        exec.quantize_nvf4_gs(&d_x, &mut xq, &mut xs, rows * k, 1.0 / act)
            .expect("input codes");

        // the split path: two f4 GEMMs into f32 planes, then slot 1102
        let mut gate = exec.alloc(rows * ff).unwrap();
        let mut upv = exec.alloc(rows * ff).unwrap();
        exec.nvf4_gemm_f4_scaled(&g, act, &xq, &xs, &mut gate, None, rows, None)
            .expect("gate");
        exec.nvf4_gemm_f4_scaled(&u, act, &xq, &xs, &mut upv, None, rows, None)
            .expect("up");
        let n = rows * ff;
        let (mut q_ref, mut s_ref) = (
            exec.alloc_i8(n / 2).unwrap(),
            exec.alloc_u8(n / 16).unwrap(),
        );
        exec.swiglu_quantize_nvf4_gs(&gate, &upv, &mut q_ref, &mut s_ref, n, 1.0 / act_down)
            .expect("1102");

        let (mut q_got, mut s_got) = (
            exec.alloc_i8(n / 2).unwrap(),
            exec.alloc_u8(n / 16).unwrap(),
        );
        let took = exec
            .nvf4_gemm_f4t_swq2_gs(
                (&g, &u),
                act,
                (&xq, &xs),
                (&mut q_got, &mut s_got),
                1.0 / act_down,
                rows,
            )
            .expect("1105");
        if !took {
            common::missing("slot 1105 declined this die's geometry");
            return;
        }
        let (qr, qg) = (
            exec.to_host_i8(&q_ref).unwrap(),
            exec.to_host_i8(&q_got).unwrap(),
        );
        let (sr, sg) = (
            exec.to_host_u8_len(&s_ref, n / 16).unwrap(),
            exec.to_host_u8_len(&s_got, n / 16).unwrap(),
        );
        let codes = qr.iter().zip(&qg).filter(|(a, b)| a != b).count();
        let scales = sr.iter().zip(&sg).filter(|(a, b)| a != b).count();
        let zero = sr.iter().filter(|&&b| b == 0).count();
        println!("{tag}: {codes} code bytes, {scales} scales differ ({zero} zero scales)");
        assert!(
            zero * 20 < n / 16,
            "{tag}: {zero} zero scales - the gate is vacuous"
        );
        assert_eq!((codes, scales), (0, 0), "{tag}: slot 1105 moved bits");
    }

    // MUSE_SWQ2_BENCH=1: the two paths' time at Muse's FFN across widths
    if std::env::var_os("MUSE_SWQ2_BENCH").is_none() {
        return;
    }
    let (k, ff) = (6656usize, 19968usize);
    let plane = |sd: u64| {
        exec.nvf4_upload(
            &bytes(sd, ff * k / 2),
            &scale_bytes(sd + 1, ff * k / 16),
            0.006,
            ff,
            k,
        )
        .expect("plane")
    };
    let (g, u) = (plane(3), plane(5));
    for rows in [2048usize, 8192] {
        let n = rows * ff;
        let xq = exec.alloc_i8(rows * k / 2).unwrap();
        let xs = exec.alloc_u8(rows * k / 16).unwrap();
        let mut gate = exec.alloc(n).unwrap();
        let mut upv = exec.alloc(n).unwrap();
        let mut q = exec.alloc_i8(n / 2).unwrap();
        let mut qs = exec.alloc_u8(n / 16).unwrap();
        let time = |f: &mut dyn FnMut()| {
            f();
            exec.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..10 {
                f();
            }
            exec.synchronize().unwrap();
            t.elapsed().as_secs_f64() * 100.0
        };
        let split = time(&mut || {
            exec.nvf4_gemm_f4_scaled(&g, 0.02, &xq, &xs, &mut gate, None, rows, None)
                .unwrap();
            exec.nvf4_gemm_f4_scaled(&u, 0.02, &xq, &xs, &mut upv, None, rows, None)
                .unwrap();
            exec.swiglu_quantize_nvf4_gs(&gate, &upv, &mut q, &mut qs, n, 12.0)
                .unwrap();
        });
        let fused = time(&mut || {
            exec.nvf4_gemm_f4t_swq2_gs((&g, &u), 0.02, (&xq, &xs), (&mut q, &mut qs), 12.0, rows)
                .unwrap();
        });
        println!("[{k} -> 2 x {ff}] x {rows}: split {split:.3} ms | 1105 {fused:.3} ms");
    }
}

/// The interleaved SWQ path (slot 533, f4t2 on GB10 - the kernel slot 1105
/// shares) against its own split reference: the f4 GEMM over the interleaved
/// gate|up plane (an f32 [rows, 2 ff] landing) + `swiglu_fused_nvf4_il`.
#[test]
fn interleaved_swq_is_the_gemm_and_quant() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_nvf4_gemm_f4t_swq() || !exec.has_swiglu_fused_nvf4_il() {
        common::missing("pack has no slots 533 / 534 - rebuild packs/cuda");
        return;
    }
    let (k, ff, rows) = (512usize, 1024usize, 300usize);
    let (rb, sb) = (k / 2, k / 16);
    let (gd, gsc) = (bytes(21, ff * rb), scale_bytes(22, ff * sb));
    let (ud, usc) = (bytes(23, ff * rb), scale_bytes(24, ff * sb));
    let mut packed = vec![0u8; 2 * ff * rb];
    let mut scales = vec![0u8; 2 * ff * sb];
    for j in 0..ff {
        packed[2 * j * rb..(2 * j + 1) * rb].copy_from_slice(&gd[j * rb..(j + 1) * rb]);
        packed[(2 * j + 1) * rb..(2 * j + 2) * rb].copy_from_slice(&ud[j * rb..(j + 1) * rb]);
        scales[2 * j * sb..(2 * j + 1) * sb].copy_from_slice(&gsc[j * sb..(j + 1) * sb]);
        scales[(2 * j + 1) * sb..(2 * j + 2) * sb].copy_from_slice(&usc[j * sb..(j + 1) * sb]);
    }
    let mut w = exec
        .nvf4_upload(&packed, &scales, 4e-4, 2 * ff, k)
        .expect("plane");
    w.gu_pairs = true;
    let mut s = 31u64;
    let x: Vec<f32> = (0..rows * k)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32 - 0.5) * 8.0)
        .collect();
    let d_x = exec.to_device(&x).expect("x");
    let (mut xq, mut xs) = (
        exec.alloc_i8(rows * k / 2).unwrap(),
        exec.alloc_u8(rows * k / 16).unwrap(),
    );
    exec.quantize_nvf4_gs(&d_x, &mut xq, &mut xs, rows * k, 1.0 / 0.02)
        .expect("input codes");
    let n = rows * ff;
    let mut fused = exec.alloc(2 * n).unwrap();
    exec.nvf4_gemm_f4_scaled(&w, 1.0, &xq, &xs, &mut fused, None, rows, None)
        .expect("interleaved gemm");
    let (mut q_ref, mut s_ref) = (
        exec.alloc_i8(n / 2).unwrap(),
        exec.alloc_u8(n / 16).unwrap(),
    );
    exec.swiglu_fused_nvf4_il(&fused, &mut q_ref, &mut s_ref, ff, rows)
        .expect("il quant");
    let (mut q_got, mut s_got) = (
        exec.alloc_i8(n / 2).unwrap(),
        exec.alloc_u8(n / 16).unwrap(),
    );
    exec.nvf4_gemm_f4t_swq(&w, &xq, &xs, &mut q_got, &mut s_got, rows)
        .expect("533");
    let (qr, qg) = (
        exec.to_host_i8(&q_ref).unwrap(),
        exec.to_host_i8(&q_got).unwrap(),
    );
    let (sr, sg) = (
        exec.to_host_u8_len(&s_ref, n / 16).unwrap(),
        exec.to_host_u8_len(&s_got, n / 16).unwrap(),
    );
    let codes = qr.iter().zip(&qg).filter(|(a, b)| a != b).count();
    let scales = sr.iter().zip(&sg).filter(|(a, b)| a != b).count();
    let zero = sr.iter().filter(|&&b| b == 0).count();
    println!("interleaved: {codes} code bytes, {scales} scales differ ({zero} zero scales)");
    assert!(
        zero * 20 < n / 16,
        "{zero} zero scales - the gate is vacuous"
    );
    assert_eq!((codes, scales), (0, 0), "the interleaved SWQ moved bits");
}
