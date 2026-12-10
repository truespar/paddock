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
