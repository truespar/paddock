//! The Q8_0 decode GEMVs against their multi-token forms, bit for bit per
//! token - what a speculative verify walks these planes with, so a verify row
//! lands where a decode tick lands only while the two agree:
//!
//! - `pd_q8_0_gemv_repacked` (batch 1, whatever geometry its launcher elects -
//!   the warp-per-row form for short rows included) against the row-exact
//!   twin `pd_q8_0_gemv_repacked_rows` (slot 598) at 1..9 tokens, each token
//!   against a batch-1 call on that token alone. Shapes: the planes a
//!   qwen4_exp decode tick runs (the hc up [320 -> 10240], the shared-expert
//!   down [640 -> 2560]) and the block path's own (a full 2048-wide row, a
//!   4096-wide one), plus ragged row counts - and the planes of at least 512
//!   rows the twin serves with staged activations: the lm_head class, the
//!   Qwen4 verify walk's 256- / 512- / 2048- / 4096-wide planes, and ragged
//!   130- and 192-chunk rows (two chunks a lane).
//! - `pd_q8_0_gemv_sk` (slot 588) at 2..16 tokens - the multi-token forms (a
//!   per-row sibling, and from 5 tokens the staged body over each split's
//!   span) - against the same kernel at batch 1 per token, at the hc downs'
//!   [10240 -> 320] and [8192 -> 256] and ragged shapes, splits 2 and 3.
//!
//! (A host emulation of the order is not the oracle here: the chunk's 16
//! products are one expression, and how nvcc contracts it into FMAs is the
//! compiler's, not the kernel's.)
//!
//! Gated on: CUDA device + built pack.

mod common;

use half::f16;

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

fn plane(
    exec: &paddock_engine::gpu::GpuExecutor,
    in_dim: usize,
    out_dim: usize,
) -> paddock_engine::gpu::RepackedQ8 {
    let nb = in_dim / 32;
    let q: Vec<u8> = det(in_dim * out_dim, 3 + in_dim as u64)
        .iter()
        .map(|v| (v * 254.0) as i8 as u8)
        .collect();
    let sc: Vec<u8> = det(nb * out_dim, 5 + out_dim as u64)
        .iter()
        .flat_map(|v| f16::from_f32(v * 0.02 + 0.011).to_le_bytes())
        .collect();
    paddock_engine::gpu::RepackedQ8 {
        data: exec.to_device_u8(&q).expect("q"),
        scale: exec.to_device_u8(&sc).expect("scales"),
        dims: vec![in_dim, out_dim],
    }
}

fn bit_diffs(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

#[test]
fn q8_0_gemv_repacked_matches_its_row_exact_twin() {
    let Some(exec) = common::gpu() else {
        return;
    };
    for (in_dim, out_dim) in [
        (320usize, 10240usize),
        (640, 2560),
        (320, 17),
        (1024, 33),
        (2048, 5),
        (4096, 3),
        // the staged-activation body: the lm_head class, then the verify
        // walk's planes - 16 / 32 / 128-chunk rows (one chunk a lane), 256 and
        // ragged 130 / 192-chunk rows (two)
        (2048, 40_007),
        (1536, 33_000),
        (256, 8192),
        (512, 2048),
        (2048, 4096),
        (4096, 2048),
        (2080, 700),
        (3072, 1000),
        // the lm_head class takes the staged body from 4 tokens
        (1024, 66_000),
    ] {
        let w = plane(&exec, in_dim, out_dim);
        let bias = exec.to_device(&det(out_dim, 13)).expect("bias");
        for with_bias in [false, true] {
            let b = with_bias.then_some(&bias);
            for batch in [1usize, 2, 3, 4, 5, 8, 9, 16] {
                let xs = det(batch * in_dim, 9 + batch as u64);
                let d_x = exec.to_device(&xs).expect("x");
                let mut rows = exec.alloc(batch * out_dim).expect("y rows");
                assert!(
                    exec.q8_0_gemv_repacked_rows(&w, b, &d_x, &mut rows, batch)
                        .expect("rows"),
                    "pack predates slot 598"
                );
                let rows = exec.to_host(&rows).expect("dtoh");
                let mut diff = 0;
                for t in 0..batch {
                    let d_xt = exec
                        .to_device(&xs[t * in_dim..(t + 1) * in_dim])
                        .expect("x_t");
                    let mut one = exec.alloc(out_dim).expect("y");
                    exec.q8_0_gemv_repacked(&w, b, &d_xt, &mut one)
                        .expect("gemv");
                    let one = exec.to_host(&one).expect("dtoh");
                    diff += bit_diffs(&one, &rows[t * out_dim..(t + 1) * out_dim]);
                }
                eprintln!(
                    "q8_0 rows [{in_dim} -> {out_dim}] x {batch} bias {with_bias}: {diff} of {} differ from batch 1",
                    batch * out_dim
                );
                assert_eq!(
                    diff, 0,
                    "[{in_dim} -> {out_dim}] x {batch}: the twin parted from the batch-1 GEMV"
                );
            }
        }
    }
}

#[test]
fn q8_0_gemv_sk_tokens_match_batch_one() {
    let Some(exec) = common::gpu() else {
        return;
    };
    if !exec.has_q8_0_gemv_sk() {
        return;
    }
    // (10240, 320) keeps the per-row sibling at every width (its spans do not
    // fit 8 tokens); the others take the staged body from 5 tokens, Qwen4's
    // hc down (8192, 256) among them
    for (in_dim, out_dim) in [(10240usize, 320usize), (2048, 7), (4096, 33), (8192, 256)] {
        let w = plane(&exec, in_dim, out_dim);
        let bias = exec.to_device(&det(out_dim, 17)).expect("bias");
        for split in [2usize, 3] {
            for (batch, with_bias) in [
                (2usize, false),
                (3, true),
                (5, false),
                (9, true),
                (16, false),
            ] {
                let b = with_bias.then_some(&bias);
                let xs = det(batch * in_dim, 21 + batch as u64);
                let d_x = exec.to_device(&xs).expect("x");
                let mut y = exec.alloc(batch * out_dim).expect("y");
                let mut part = exec.alloc(batch * out_dim * split).expect("partials");
                let mut cnt = exec.alloc_u32(batch * out_dim).expect("counters");
                exec.q8_0_gemv_sk(&w, b, &d_x, &mut y, &mut part, &mut cnt, batch, split)
                    .expect("sk batch");
                let y = exec.to_host(&y).expect("dtoh");
                let mut diff = 0;
                for t in 0..batch {
                    let d_xt = exec
                        .to_device(&xs[t * in_dim..(t + 1) * in_dim])
                        .expect("x_t");
                    let mut one = exec.alloc(out_dim).expect("y1");
                    let mut p1 = exec.alloc(out_dim * split).expect("p1");
                    let mut c1 = exec.alloc_u32(out_dim).expect("c1");
                    exec.q8_0_gemv_sk(&w, b, &d_xt, &mut one, &mut p1, &mut c1, 1, split)
                        .expect("sk 1");
                    let one = exec.to_host(&one).expect("dtoh");
                    diff += bit_diffs(&one, &y[t * out_dim..(t + 1) * out_dim]);
                }
                eprintln!(
                    "q8_0 sk [{in_dim} -> {out_dim}] split {split} x {batch} bias {with_bias}: {diff} of {} differ from batch 1",
                    batch * out_dim
                );
                assert_eq!(
                    diff, 0,
                    "[{in_dim} -> {out_dim}] split {split} x {batch}: a token parted from its batch-1 launch"
                );
            }
        }
    }
}

/// The int8 decode class (Qwen4's wide planes): `pd_q8_0_gemv_dp4a_rows`
/// (slot 1079) at 1..8 rows against `pd_q8_0_gemm_mt_dp4a_wide` - at the same
/// rows, and every row against the wide kernel at 24 rows with it inside - bit
/// for bit, so a decode tick at any width and a speculative verify of any
/// width land each row identically. Planes: the Qwen4 dense shapes and a
/// ragged one (a chunk the lanes only part fill).
#[test]
fn q8_0_dp4a_rows_match_the_wide_kernel_row_for_row() {
    let Some(exec) = common::gpu() else {
        return;
    };
    if !exec.has_q8_0_gemv_dp4a_rows() || !exec.has_q8_0_gemm_mt_dp4a_wide() {
        common::missing("pack has no q8_0_gemv_dp4a_rows (slot 1079; rebuild packs/cuda)");
        return;
    }
    const WIDE: usize = 24;
    for (in_dim, out_dim) in [
        (2048usize, 8192usize),
        (4096, 2048),
        (2048, 512),
        (2080, 300),
    ] {
        let w = plane(&exec, in_dim, out_dim);
        let x = exec
            .to_device(&det(WIDE * in_dim, 77 + in_dim as u64))
            .expect("x");
        let mut xq = exec.alloc_i8(WIDE * in_dim).expect("xq");
        let mut xs = exec.alloc(WIDE * in_dim / 32).expect("xs");
        exec.quantize_q8(&x, &mut xq, &mut xs, WIDE * in_dim)
            .expect("quantize");
        let mut yw = exec.alloc(WIDE * out_dim).expect("y wide");
        exec.q8_0_gemm_mt_dp4a_wide(&w, &xq, &xs, &mut yw, WIDE)
            .expect("wide");
        let wide = exec.to_host(&yw).expect("host");
        for batch in 1..=8usize {
            // rows 13.. of the wide call, as their own narrow batch
            let r0 = 13usize.min(WIDE - batch);
            let xr = exec
                .to_device(
                    &det(WIDE * in_dim, 77 + in_dim as u64)[r0 * in_dim..(r0 + batch) * in_dim],
                )
                .expect("x rows");
            let mut q2 = exec.alloc_i8(batch * in_dim).expect("xq rows");
            let mut s2 = exec.alloc(batch * in_dim / 32).expect("xs rows");
            exec.quantize_q8(&xr, &mut q2, &mut s2, batch * in_dim)
                .expect("quantize rows");
            let mut yn = exec.alloc(batch * out_dim).expect("y narrow");
            exec.q8_0_gemv_dp4a_rows(&w, &q2, &s2, &mut yn, batch)
                .expect("narrow");
            let mut ywb = exec.alloc(batch * out_dim).expect("y wide b");
            exec.q8_0_gemm_mt_dp4a_wide(&w, &q2, &s2, &mut ywb, batch)
                .expect("wide b");
            let (narrow, wide_b) = (
                exec.to_host(&yn).expect("h"),
                exec.to_host(&ywb).expect("h"),
            );
            assert_eq!(
                bit_diffs(&narrow, &wide_b),
                0,
                "[{in_dim} -> {out_dim}] {batch} rows: narrow vs wide at the same rows"
            );
            let inside = &wide[r0 * out_dim..(r0 + batch) * out_dim];
            assert_eq!(
                bit_diffs(&narrow, inside),
                0,
                "[{in_dim} -> {out_dim}] {batch} rows: narrow vs the same rows of a {WIDE}-row call"
            );
        }
        eprintln!("[{in_dim} -> {out_dim}]: 1..8 rows bit-identical to the wide kernel's rows");
    }
}

/// The wide export past 32 rows - a speculative verify's 64-row walk at 32
/// slots - where its launcher hands GB10-class dies to the tensor-core twin:
/// every row of a 33 / 48 / 64 / 96-row call against the same row in
/// 8-row narrow calls (slot 1079, the decode tick's class), bit for bit. The
/// ragged plane (a chunk the lanes only part fill) stays on the dp4a body and
/// must agree the same way.
#[test]
fn q8_0_wide_rows_past_32_match_the_narrow_rows() {
    let Some(exec) = common::gpu() else {
        return;
    };
    if !exec.has_q8_0_gemv_dp4a_rows() || !exec.has_q8_0_gemm_mt_dp4a_wide() {
        common::missing("pack has no q8_0_gemv_dp4a_rows (slot 1079; rebuild packs/cuda)");
        return;
    }
    const MAXB: usize = 96;
    for (in_dim, out_dim) in [
        (2048usize, 8192usize),
        (4096, 2048),
        (512, 2048),
        (2048, 520),
        (2080, 300),
    ] {
        let w = plane(&exec, in_dim, out_dim);
        let xh = det(MAXB * in_dim, 91 + in_dim as u64);
        let x = exec.to_device(&xh).expect("x");
        let mut xq = exec.alloc_i8(MAXB * in_dim).expect("xq");
        let mut xs = exec.alloc(MAXB * in_dim / 32).expect("xs");
        exec.quantize_q8(&x, &mut xq, &mut xs, MAXB * in_dim)
            .expect("quantize");
        // the decode class's rows, 8 at a time
        let mut narrow = Vec::with_capacity(MAXB * out_dim);
        for r0 in (0..MAXB).step_by(8) {
            let xr = exec
                .to_device(&xh[r0 * in_dim..(r0 + 8) * in_dim])
                .expect("x rows");
            let mut q2 = exec.alloc_i8(8 * in_dim).expect("xq rows");
            let mut s2 = exec.alloc(8 * in_dim / 32).expect("xs rows");
            exec.quantize_q8(&xr, &mut q2, &mut s2, 8 * in_dim)
                .expect("quantize rows");
            let mut yn = exec.alloc(8 * out_dim).expect("y narrow");
            exec.q8_0_gemv_dp4a_rows(&w, &q2, &s2, &mut yn, 8)
                .expect("narrow");
            narrow.extend(exec.to_host(&yn).expect("h"));
        }
        for batch in [33usize, 48, 64, 96] {
            let mut yw = exec.alloc(batch * out_dim).expect("y wide");
            exec.q8_0_gemm_mt_dp4a_wide(&w, &xq, &xs, &mut yw, batch)
                .expect("wide");
            let wide = exec.to_host(&yw).expect("host");
            assert_eq!(
                bit_diffs(&wide, &narrow[..batch * out_dim]),
                0,
                "[{in_dim} -> {out_dim}] {batch} rows: wide vs the narrow rows"
            );
        }
        eprintln!("[{in_dim} -> {out_dim}]: 33..96-row wide calls bit-identical to 8-row calls");
    }
}

/// The int8 decode class's narrow form (slot 1081): each row's K in spans
/// folded in a fixed order, the split from the shape - so a row's output is
/// the same bits at any batch (one row alone, inside 5 / 11 / 16 / 33 / 48 /
/// 64 / 96-row calls - the dp4a body at 1..8 rows, the tensor-core twin past
/// them) and with a second plane riding the launch (the inject rows) as
/// without it. Planes: the hyper-connection down + inject [8192 -> 256 + 4]
/// at its elected split, the shared-expert gate [2048 -> 512], a ragged one.
/// A host f64 sum over the same int8 operands bounds the arithmetic.
#[test]
fn q8_0_dp4a_sk_rows_are_batch_invariant() {
    let Some(exec) = common::gpu() else {
        return;
    };
    if !exec.has_q8_0_gemv_dp4a_sk() {
        common::missing("pack has no q8_0_gemv_dp4a_sk (slot 1081; rebuild packs/cuda)");
        return;
    }
    // 96: past 8 rows the launcher takes the tensor-core twin (two 64-row
    // tiles at 96), at 1..8 the dp4a body - every cut below crosses the two
    const ALL: usize = 96;
    for (in_dim, out_a, out_b) in [
        (8192usize, 256usize, 4usize),
        (2048, 512, 0),
        (2080, 300, 3),
    ] {
        let split =
            paddock_engine::gpu_model::qwen4exp::q8_int8_sk_split(exec.sm_count(), in_dim, out_a);
        let wa = plane(&exec, in_dim, out_a);
        let wb = (out_b > 0).then(|| plane(&exec, in_dim, out_b));
        let xh = det(ALL * in_dim, 91 + in_dim as u64);
        let x = exec.to_device(&xh).expect("x");
        let mut xq = exec.alloc_i8(ALL * in_dim).expect("xq");
        let mut xs = exec.alloc(ALL * in_dim / 32).expect("xs");
        exec.quantize_q8(&x, &mut xq, &mut xs, ALL * in_dim)
            .expect("quantize");
        let mut part = exec.alloc(ALL * (out_a + out_b) * split).expect("part");
        let mut cnt = exec.alloc_u32(4096).expect("cnt");
        exec.upload_u32(&vec![0u32; 4096], &mut cnt).expect("zero");
        // reference: all rows in one call
        let run = |rows: std::ops::Range<usize>,
                   part: &mut cudarc::driver::CudaSlice<f32>,
                   cnt: &mut cudarc::driver::CudaSlice<u32>|
         -> (Vec<f32>, Vec<f32>) {
            let n = rows.len();
            let q = exec
                .to_device(&exec.to_host(&x).expect("h")[rows.start * in_dim..rows.end * in_dim])
                .expect("x rows");
            let mut q8 = exec.alloc_i8(n * in_dim).expect("q8");
            let mut s8 = exec.alloc(n * in_dim / 32).expect("s8");
            exec.quantize_q8(&q, &mut q8, &mut s8, n * in_dim)
                .expect("quantize rows");
            let mut ya = exec.alloc(n * out_a).expect("ya");
            let mut yb = exec.alloc((n * out_b).max(1)).expect("yb");
            exec.q8_0_gemv_dp4a_sk(
                &wa,
                wb.as_ref().map(|w| (w, &mut yb)),
                &q8,
                &s8,
                &mut ya,
                part,
                cnt,
                n,
                split,
            )
            .expect("sk");
            (exec.to_host(&ya).expect("h"), exec.to_host(&yb).expect("h"))
        };
        let (ra, rb) = run(0..ALL, &mut part, &mut cnt);
        for cuts in [
            &[1usize; 96][..],
            &[5, 11, 16, 64],
            &[16, 16, 64],
            &[3, 29, 64],
            &[48, 48],
            &[33, 63],
        ] {
            let mut r0 = 0;
            for &n in cuts {
                let (ya, yb) = run(r0..r0 + n, &mut part, &mut cnt);
                assert_eq!(
                    bit_diffs(&ya, &ra[r0 * out_a..(r0 + n) * out_a]),
                    0,
                    "[{in_dim} -> {out_a}] rows {r0}..{}: off the {ALL}-row call",
                    r0 + n
                );
                if out_b > 0 {
                    assert_eq!(
                        bit_diffs(&yb[..n * out_b], &rb[r0 * out_b..(r0 + n) * out_b]),
                        0,
                        "[{in_dim} -> +{out_b}] rows {r0}..{}: off the {ALL}-row call",
                        r0 + n
                    );
                }
                r0 += n;
            }
        }
        // the second plane is a rider: plane a alone lands the same bits
        if let Some(w) = wb.as_ref() {
            let mut ya = exec.alloc(ALL * out_a).expect("ya");
            exec.q8_0_gemv_dp4a_sk(
                &wa, None, &xq, &xs, &mut ya, &mut part, &mut cnt, ALL, split,
            )
            .expect("sk alone");
            assert_eq!(
                bit_diffs(&exec.to_host(&ya).expect("h"), &ra),
                0,
                "rider moved plane a"
            );
            let mut yb2 = exec.alloc(ALL * out_b).expect("yb");
            exec.q8_0_gemv_dp4a_sk(w, None, &xq, &xs, &mut yb2, &mut part, &mut cnt, ALL, split)
                .expect("sk b alone");
            assert_eq!(
                bit_diffs(&exec.to_host(&yb2).expect("h"), &rb[..ALL * out_b]),
                0,
                "plane b alone"
            );
        }
        eprintln!(
            "[{in_dim} -> {out_a} + {out_b}] split {split}: every row the same bits at 1..32 rows"
        );
    }
}

/// Planes of at most 256 columns take a half-warp a row in both int8 kernels
/// (slot 1079's rows and the wide GEMM). The arithmetic must stay the
/// warp-a-row form's: slot 1081 at split 1 is exactly that form (one span,
/// the same lane map, dp4a chain and 32-lane tree, folded from 0.0f), so it is
/// the reference here, at 1..8 rows and inside 9 / 16 / 32-row wide calls.
#[test]
fn q8_0_dp4a_short_rows_keep_the_warp_arithmetic() {
    let Some(exec) = common::gpu() else {
        return;
    };
    if !exec.has_q8_0_gemv_dp4a_sk() || !exec.has_q8_0_gemv_dp4a_rows() {
        common::missing("pack has no q8_0_gemv_dp4a_sk (slot 1081; rebuild packs/cuda)");
        return;
    }
    for (in_dim, out_dim) in [(256usize, 8192usize), (128, 300), (224, 77)] {
        let w = plane(&exec, in_dim, out_dim);
        for batch in [1usize, 3, 8, 9, 16, 32] {
            let x = exec
                .to_device(&det(batch * in_dim, 131 + in_dim as u64 + batch as u64))
                .expect("x");
            let mut xq = exec.alloc_i8(batch * in_dim).expect("xq");
            let mut xs = exec.alloc(batch * in_dim / 32).expect("xs");
            exec.quantize_q8(&x, &mut xq, &mut xs, batch * in_dim)
                .expect("quantize");
            let mut yr = exec.alloc(batch * out_dim).expect("y ref");
            let mut part = exec.alloc(batch * out_dim).expect("part");
            let mut cnt = exec.alloc_u32(8192).expect("cnt");
            exec.upload_u32(&vec![0u32; 8192], &mut cnt).expect("zero");
            exec.q8_0_gemv_dp4a_sk(&w, None, &xq, &xs, &mut yr, &mut part, &mut cnt, batch, 1)
                .expect("sk split 1");
            let reference = exec.to_host(&yr).expect("h");
            let mut y = exec.alloc(batch * out_dim).expect("y");
            if batch <= 8 {
                exec.q8_0_gemv_dp4a_rows(&w, &xq, &xs, &mut y, batch)
                    .expect("rows");
            } else {
                exec.q8_0_gemm_mt_dp4a_wide(&w, &xq, &xs, &mut y, batch)
                    .expect("wide");
            }
            assert_eq!(
                bit_diffs(&exec.to_host(&y).expect("h"), &reference),
                0,
                "[{in_dim} -> {out_dim}] {batch} rows: half-warp rows off the warp arithmetic"
            );
        }
        eprintln!("[{in_dim} -> {out_dim}]: half-warp rows = the warp arithmetic at 1..32 rows");
    }
}
