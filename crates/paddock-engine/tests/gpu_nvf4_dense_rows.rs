//! Bit gate for an NVFP4 dense plane read at several widths: every row of the
//! row-batched GEMV must be the one-row read's row
//! (`GpuExecutor::nvf4_gemv_row_exact`), at the shapes a dense class seats
//! such planes at - Qwen4's GDN and attention projections, its shared
//! expert's three planes, its hyper-connection's two projections and an
//! lm_head-like wide plane. A decode tick reads a plane
//! one row at a time and a speculative verify reads the same plane for all
//! its rows at once; the verify is only lossless while both land the same
//! bits.
//!
//! The one-row GEMV itself is not that entry on every shape: its staged
//! kernel (a K the 512-element stage divides, up to 4096 rows) sums a lane's
//! sixteen elements before their block's scale, where the plain kernel and
//! the multi-row twins scale each four. The gate prints where the two part,
//! and holds `GpuExecutor::nvf4_gemv_staged` to the pack's election by it.
//!
//! A plane's leading rows read alone (`nvf4_gemv_batch_rows`, a head of fewer
//! rows than its plane) must be the full read's rows, at one row and several.
//!
//! The ring twin's tiles of 5 to 32 rows serve on GB10 (or where
//! `PADDOCK_NV4_MRS_ROWS` raises the count), and only there does the gate
//! walk them: elsewhere the rows past four take the staged body, and the
//! same assertions hold that body to the one-row read. The gate has run on
//! GB10 alone.
//!
//! Synthetic planes, real-valued activations (an integer lattice would sum
//! exactly in any order and hide the difference).

mod common;

use paddock_engine::gpu::{GpuExecutor, Nvf4Plane};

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

/// e4m3 scales over a few binades, as a quantized plane's blocks carry
fn scale_bytes(seed: u64, len: usize) -> Vec<u8> {
    bytes(seed, len).iter().map(|b| 0x28 + (b % 0x20)).collect()
}

/// activations in (-1, 1) with their low bits set
fn acts(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1);
    (0..len)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 30) as f32) - 1.0)
        .collect()
}

/// The first rows of `plane` read alone at `batch` rows of `xs`, against the
/// full read's: bit for bit, or the first element that parts.
fn leading_rows_part(
    exec: &GpuExecutor,
    plane: &Nvf4Plane,
    xs: &[f32],
    batch: usize,
) -> Option<String> {
    let (k, n) = (plane.in_dim, plane.out_dim);
    let d_xs = exec.to_device(xs).expect("xs");
    let mut d_full = exec.alloc(batch * n).expect("full out");
    exec.nvf4_gemv_batch(plane, &d_xs, &mut d_full, None, batch)
        .expect("full read");
    let full = exec.to_host(&d_full).expect("full");
    for lead in [1, n / 2 + 3, n - 1] {
        let mut d_lead = exec.alloc(batch * lead).expect("lead out");
        exec.nvf4_gemv_batch_rows(plane, lead, &d_xs, &mut d_lead, None, batch)
            .expect("leading rows");
        let got = exec.to_host(&d_lead).expect("lead");
        for r in 0..batch {
            if let Some(i) =
                (0..lead).find(|&i| got[r * lead + i].to_bits() != full[r * n + i].to_bits())
            {
                return Some(format!(
                    "[{k} -> {n}] the first {lead} rows at batch {batch}: row {r} element {i} \
                     is {} alone, {} in the full read",
                    got[r * lead + i],
                    full[r * n + i]
                ));
            }
        }
    }
    None
}

#[test]
fn a_batched_row_is_the_one_row_read() {
    let Some(exec) = common::gpu() else { return };
    if !exec.nvf4_ckpt_arch() {
        common::not_on_this_device("NVFP4 checkpoint GEMVs (cc 8.9 and up)");
        return;
    }
    if !exec.has_nvf4_ckpt() {
        common::missing("pack has no NVFP4 checkpoint GEMVs");
        return;
    }
    // (in, out): the shared expert's down, a GDN projection, attention's
    // q | gate, a 4096-wide input, an 8192-row plane and a head-like one;
    // then the narrow planes the class names - the shared expert's gate / up
    // and the hyper-connection's down and up
    let shapes = [
        (512usize, 2048usize),
        (2048, 2048),
        (2048, 4096),
        (4096, 2048),
        (2048, 8192),
        (2048, 12800),
        (2048, 512),
        (8192, 256),
        (256, 8192),
    ];
    for (si, &(k, n)) in shapes.iter().enumerate() {
        let seed = 0x51 + si as u64 * 16;
        let plane = exec
            .nvf4_upload(
                &bytes(seed, n * k / 2),
                &scale_bytes(seed + 1, n * k / 16),
                0.37,
                n,
                k,
            )
            .expect("plane");
        let mut d_one = exec.alloc(n).expect("one-row out");
        // every tile the launcher elects on GB10: the ring twin's (exactly
        // the rows to 16, two tiles of half the rows to 32) and the staged
        // body's past it and on the planes the ring does not take
        for bt in (2usize..=17).chain([20, 24, 31, 32, 33]) {
            let xs = acts(seed + 2 + bt as u64, bt * k);
            let d_xs = exec.to_device(&xs).expect("xs");
            let mut d_rows = exec.alloc(bt * n).expect("rows out");
            exec.nvf4_gemv_batch(&plane, &d_xs, &mut d_rows, None, bt)
                .expect("batched");
            let rows = exec.to_host(&d_rows).expect("rows");
            for r in 0..bt {
                let d_x = exec.to_device(&xs[r * k..(r + 1) * k]).expect("x");
                exec.nvf4_gemv_row_exact(&plane, &d_x, &mut d_one, None)
                    .expect("one row");
                let one = exec.to_host(&d_one).expect("one");
                let first = (0..n).find(|&i| one[i].to_bits() != rows[r * n + i].to_bits());
                assert!(
                    first.is_none(),
                    "[{k} -> {n}] batch {bt} row {r}: element {first:?} is {} in the batch, {} alone",
                    rows[r * n + first.unwrap_or(0)],
                    one[first.unwrap_or(0)]
                );
            }
        }
        // where the one-row GEMV's own kernel is another order
        let xs = acts(seed + 3, k);
        let d_x = exec.to_device(&xs).expect("x");
        let mut d_plain = exec.alloc(n).expect("plain out");
        exec.nvf4_gemv(&plane, &d_x, &mut d_plain, None)
            .expect("one-row GEMV");
        exec.nvf4_gemv_row_exact(&plane, &d_x, &mut d_one, None)
            .expect("one row");
        let (plain, one) = (
            exec.to_host(&d_plain).expect("plain"),
            exec.to_host(&d_one).expect("one"),
        );
        let off = (0..n)
            .filter(|&i| plain[i].to_bits() != one[i].to_bits())
            .count();
        let staged = GpuExecutor::nvf4_gemv_staged(&plane);
        println!(
            "[{k} -> {n}] rows bit-identical at every width; the one-row GEMV ({}) differs in {off} of {n}",
            if staged {
                "staged kernel"
            } else {
                "plain kernel"
            }
        );
        // the restated election: the staged kernel's order parts from the
        // rows' somewhere on every plane it takes (an unstaged plane's
        // one-row GEMV is the row-exact entry itself)
        assert_eq!(
            off > 0,
            staged,
            "[{k} -> {n}]: nvf4_gemv_staged says {staged}, the one-row GEMV differs in {off}"
        );
        for bt in [1usize, 2, 5, 16, 17, 32] {
            let xs = acts(seed + 4 + bt as u64, bt * k);
            if let Some(part) = leading_rows_part(&exec, &plane, &xs, bt) {
                panic!("{part}");
            }
        }
    }
}
