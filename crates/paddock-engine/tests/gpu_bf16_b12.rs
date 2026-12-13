//! The 12-bit bf16 planes (slots 1173-1174, `gpu::B12Plane`): the packer is
//! lossless and the GEMV over its planes lands every row bit for bit where
//! the bf16 plane's multi-row twin (`bf16_gemv_nk_mr`, itself held to
//! the one-row `bf16_gemv_nk` by `gpu_bf16_rows_exact.rs`) does.
//!
//! The planes carry what the layout has to survive: +-0, subnormals, a
//! weight past f16's range and one at bf16's top (inf, NaN), tiles whose
//! nonzero exponents span exactly 15 values (they fit) and 16 (they stay
//! raw), an all-zero row, and a row with a raw tile at every position (ranks
//! up to the last tile). Shapes: Qwen4's verify planes, a K whose last step
//! is partial, and ragged outs.
//!
//! Gated on: CUDA device + a pack carrying slots 1173-1174.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::QuantTensor;
use paddock_models::ggml_type::GgmlType;

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A `[out, in_dim]` bf16 plane shaped like a trained one (|w| ~ 0.02),
/// salted with every case the layout has to carry.
fn plane(in_dim: usize, out: usize, seed: u64) -> Vec<u16> {
    let r = det(out * in_dim, seed);
    let mut w: Vec<u16> = r
        .iter()
        .map(|v| half::bf16::from_f32(v * 0.04).to_bits())
        .collect();
    let tpr = in_dim / 64;
    for (i, x) in w.iter_mut().enumerate() {
        match (i * 2654435761) % 1009 {
            0 => *x = 0x0000,                       // +0
            1 => *x = 0x8000,                       // -0
            2 => *x = 0x0001 | (i as u16 & 0x807F), // a subnormal
            3 => *x = half::bf16::from_f32(70000.0).to_bits(),
            _ => {}
        }
    }
    let at = |row: usize, tile: usize, j: usize| row * in_dim + tile * 64 + j;
    // row 1: every tile raw (rank 0..tpr-1)
    if out > 1 {
        for t in 0..tpr {
            w[at(1, t, (t * 7) % 64)] = half::bf16::from_f32(3.0e30).to_bits();
        }
    }
    // row 2: all zero
    if out > 2 {
        for x in &mut w[2 * in_dim..3 * in_dim] {
            *x = 0;
        }
    }
    // row 3: a tile spanning exactly 15 exponents (fits), the next 16 (raw),
    // then bf16's top - inf, NaN and the largest finite - beside each other
    if out > 3 && tpr >= 3 {
        for j in 0..64 {
            w[at(3, 0, j)] = ((100 + (j % 15)) as u16) << 7 | (j as u16 & 0x7F);
            w[at(3, 1, j)] = ((100 + (j % 16)) as u16) << 7 | 0x8000;
            w[at(3, 2, j)] = 0x7F00 | j as u16;
        }
        w[at(3, 2, 5)] = 0x7F80; // +inf
        w[at(3, 2, 6)] = 0xFFC1; // a NaN
        w[at(3, 2, 7)] = 0x7F7F; // the largest finite
    }
    w
}

#[test]
fn b12_planes_are_lossless_and_their_rows_the_bf16_planes() {
    let Some(e) = common::gpu() else { return };
    if !e.has_b12() {
        common::missing(
            "pack has no b12_pack / b12_gemv_nk_mr_f32 (slots 1173-1174; rebuild packs/cuda)",
        );
        return;
    }
    // (in, out): the shared expert's down (too shallow for the staged
    // launches: packed here, never served), the indexer's q (too narrow for
    // them, the same), GDN qkv / attention q, z, GDN out / attention o, then a
    // K whose last step is a quarter live, a ragged out past the die's
    // full-block width, and a vocab-wide one
    let shapes = [
        (512usize, 2048usize),
        (2048, 640),
        (2048, 8192),
        (2048, 4096),
        (4096, 2048),
        (2112, 3000),
        (2048, 1543),
        (2048, 40000),
    ];
    for (in_dim, out) in shapes {
        // declined: one row, past 16, and a plane less than eight steps deep
        // or too narrow to give every SM a block of 32 output rows
        let serves = |batch: usize, out: usize| {
            (2..=16).contains(&batch) && in_dim >= 2048 && out >= 32 * e.sm_count()
        };
        let host = plane(in_dim, out, 0x5eed + in_dim as u64 * 31 + out as u64);
        let w = QuantTensor {
            bytes: e
                .to_device_u8(
                    &host
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .unwrap(),
            ty: GgmlType::Bf16,
            dims: vec![in_dim, out],
        };
        let p = e.b12_pack(&w).unwrap().unwrap();
        assert!(p.raw_tiles >= in_dim / 64, "row 1's raw tiles went missing");
        // a call its buffers or its plane cannot hold is the caller's error,
        // not a decline the caller would cover with the bf16 plane's launch
        let (x4, short_x) = (
            e.to_device(&vec![0.0f32; 4 * in_dim]).unwrap(),
            e.to_device(&vec![0.0f32; 4 * in_dim - 1]).unwrap(),
        );
        let (mut y4, mut short_y) = (
            e.to_device(&vec![0.0f32; 4 * out]).unwrap(),
            e.to_device(&vec![0.0f32; 4 * out - 1]).unwrap(),
        );
        assert!(
            e.b12_gemv_nk_mr(&p, &short_x, &mut y4, 4).is_err(),
            "[{in_dim} -> {out}]: a short x"
        );
        assert!(
            e.b12_gemv_nk_mr(&p, &x4, &mut short_y, 4).is_err(),
            "[{in_dim} -> {out}]: a short y"
        );
        assert!(
            e.b12_gemv_nk_mr_rows(&p, out + 1, &x4, &mut y4, 4).is_err(),
            "[{in_dim} -> {out}]: rows past the plane"
        );
        let back = p.unpack_host(&e).unwrap();
        if let Some(i) = (0..host.len()).find(|&i| back[i] != host[i]) {
            panic!(
                "[{in_dim} -> {out}]: weight {} of row {} came back {:#06x}, was {:#06x}",
                i % in_dim,
                i / in_dim,
                back[i],
                host[i]
            );
        }
        let mut held = 0;
        for batch in [1usize, 2, 3, 4, 5, 8, 9, 12, 16, 17] {
            let x = det(batch * in_dim, 0x77 + batch as u64 + in_dim as u64);
            let d_x = e.to_device(&x).unwrap();
            let mut want = e.to_device(&vec![f32::NAN; batch * out]).unwrap();
            let mut got = e.to_device(&vec![f32::NAN; batch * out]).unwrap();
            let bf = e.bf16_gemv_nk_mr(&w, &d_x, &mut want, batch).unwrap();
            let served = e.b12_gemv_nk_mr(&p, &d_x, &mut got, batch).unwrap();
            assert_eq!(
                served,
                serves(batch, out),
                "[{in_dim} -> {out}] x {batch}: whether the 12-bit GEMV serves it"
            );
            if !served {
                continue;
            }
            assert!(
                bf,
                "[{in_dim} -> {out}] x {batch}: no bf16 arm to hold it to"
            );
            held += 1;
            let full = bits(&e.to_host(&got).unwrap());
            assert_eq!(
                full,
                bits(&e.to_host(&want).unwrap()),
                "[{in_dim} -> {out}] x {batch}: the 12-bit GEMV parted from bf16_gemv_nk_mr"
            );
            // a leading row range (the MTP draft reads the lm_head's first
            // rows this way): the full call's rows, landed at their own stride,
            // wherever the range is still wide enough to be served
            let lead = out - out / 5 - 1;
            let mut part = e.to_device(&vec![f32::NAN; batch * lead]).unwrap();
            let led = e
                .b12_gemv_nk_mr_rows(&p, lead, &d_x, &mut part, batch)
                .unwrap();
            assert_eq!(
                led,
                serves(batch, lead),
                "[{in_dim} -> {out}] x {batch}: whether the 12-bit GEMV serves rows 0..{lead}"
            );
            if !led {
                continue;
            }
            let lead_rows: Vec<u32> = full.chunks(out).flat_map(|r| r[..lead].to_vec()).collect();
            assert_eq!(
                bits(&e.to_host(&part).unwrap()),
                lead_rows,
                "[{in_dim} -> {out}] x {batch}: rows 0..{lead} parted from the whole plane's"
            );
        }
        eprintln!(
            "[{in_dim} -> {out}]: lossless ({} of {} tiles raw, {:.2} bits a weight), rows bit-identical at {held} widths",
            p.raw_tiles,
            in_dim * out / 64,
            8.0 * p.bytes() as f64 / (in_dim * out) as f64
        );
    }
}
