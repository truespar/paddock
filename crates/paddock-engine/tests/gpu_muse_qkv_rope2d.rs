//! Muse Glimmer's tower q | k | v landing with its rotation read from a table
//! (slot 1103 builds it once a pass, slot 1104 reads it) against the landing
//! that forms each rotation per element (slot 1099) and against the split
//! chain both stand for - three f16 GEMMs into f32 planes, then slot 1097 -
//! bit for bit on all three planes.
//!
//! Shapes: the tower's own (16 heads x hd 96, embd 1536) on a 1080p-class
//! grid and on two small pictures in one call (a ragged last tile), with
//! 1-indexed grid positions in a shuffled row order.
//!
//! Gated on: CUDA device + built pack.

mod common;

use half::f16;
use paddock_engine::gpu::HalfTensor;

fn det(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * amp
        })
        .collect()
}

/// 1-indexed (x, y) grid positions of `b` pictures' cells, each picture's
/// rows in a shuffled order (the landing must follow every row's own cell).
fn positions(b: usize, gw: usize, gh: usize, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let n = gw * gh;
    let mut order: Vec<usize> = (0..n).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        order.swap(i, (s >> 33) as usize % (i + 1));
    }
    let px: Vec<u32> = order.iter().map(|&c| (c % gw) as u32 + 1).collect();
    let py: Vec<u32> = order.iter().map(|&c| (c / gw) as u32 + 1).collect();
    (px.repeat(b), py.repeat(b))
}

fn same_bits(what: &str, got: &[f16], want: &[f16]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let bad = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(bad, 0, "{what}: {bad} of {} halves differ", got.len());
}

#[test]
fn qkv_rope_table_is_the_formed_rotation() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_rope2d_table() || !exec.has_qkv_rope2d() || !exec.has_rope2d_qkv_h() {
        panic!("the pack has no slots 1097 / 1099 / 1103 / 1104 - rebuild packs/cuda");
    }
    let (heads, hd) = (16usize, 96usize);
    let e = heads * hd;
    let theta_scale = 10000f32.powf(-2.0 / (hd / 2) as f32);
    let scale = 1.0 / (hd as f32).sqrt();
    // (pictures, grid w x h)
    for (b, gw, gh) in [(1usize, 84usize, 48usize), (2, 22, 14)] {
        let rows = b * gw * gh;
        let tag = format!("{b} x {gw}x{gh}");
        let seed = (gw * 131 + gh + b) as u64;
        // stacked [3 e][e] rows q | k | v at a tower's weight spread
        let w = det(3 * e * e, seed, 0.08);
        let bias = det(3 * e, seed + 1, 2.0);
        let x16 = exec
            .to_device_f16(&det(rows * e, seed + 2, 4.0), "x")
            .unwrap();
        let (px, py) = positions(b, gw, gh, seed + 3);
        let (d_px, d_py) = (
            exec.to_device_u32(&px).unwrap(),
            exec.to_device_u32(&py).unwrap(),
        );
        let d_bias = exec.to_device(&bias).unwrap();
        let half = |w: &[f32], m: usize| HalfTensor {
            buf: exec.to_device_f16(w, "w").unwrap(),
            dims: vec![e, m],
        };
        let stacked = half(&w, 3 * e);
        let land = |tab: Option<&paddock_engine::gpu::Rope2dTable>| {
            let mut q16 = exec.alloc_f16(rows * e).unwrap();
            let mut k16 = exec.alloc_f16(rows * e).unwrap();
            let mut v16 = exec.alloc_f16(rows * e).unwrap();
            exec.qkv_rope2d_h(
                &stacked,
                &x16,
                &d_bias,
                (&d_px, &d_py),
                tab,
                (&mut q16, &mut k16, &mut v16),
                rows,
                (heads, hd),
                theta_scale,
                scale,
            )
            .unwrap();
            [q16, k16, v16].map(|p| exec.to_host_f16_len(&p, rows * e).unwrap())
        };
        let formed = land(None);
        let n_pos = gw.max(gh) + 1;
        let tab = exec.rope2d_table(n_pos, hd, theta_scale).unwrap();
        let read = land(Some(&tab));

        // the split chain: q, k, v GEMMs into f32 planes, then slot 1097
        let mut planes = Vec::new();
        for p in 0..3 {
            let wp = half(&w[p * e * e..(p + 1) * e * e], e);
            let mut y = exec.alloc(rows * e).unwrap();
            exec.matvec_batch_f16(&wp, &x16, &mut y, rows).unwrap();
            planes.push(y);
        }
        let bs: Vec<_> = (0..3)
            .map(|p| exec.to_device(&bias[p * e..(p + 1) * e]).unwrap())
            .collect();
        let mut q16 = exec.alloc_f16(rows * e).unwrap();
        let mut k16 = exec.alloc_f16(rows * e).unwrap();
        let mut v16 = exec.alloc_f16(rows * e).unwrap();
        exec.rope2d_qkv_h(
            (&planes[0], &planes[1], &planes[2]),
            (&bs[0], &bs[1], &bs[2]),
            (&d_px, &d_py),
            (&mut q16, &mut k16, &mut v16),
            rows,
            (heads, hd),
            theta_scale,
            scale,
        )
        .unwrap();
        let split = [q16, k16, v16].map(|p| exec.to_host_f16_len(&p, rows * e).unwrap());

        for (i, name) in ["q", "k", "v"].iter().enumerate() {
            same_bits(
                &format!("{tag} {name}: table vs formed"),
                &read[i],
                &formed[i],
            );
            same_bits(
                &format!("{tag} {name}: table vs split"),
                &read[i],
                &split[i],
            );
        }
        // a table built at another theta step is refused, never read
        let other = exec.rope2d_table(n_pos, hd, theta_scale * 0.5).unwrap();
        let mut q16 = exec.alloc_f16(rows * e).unwrap();
        let mut k16 = exec.alloc_f16(rows * e).unwrap();
        let mut v16 = exec.alloc_f16(rows * e).unwrap();
        assert!(
            exec.qkv_rope2d_h(
                &stacked,
                &x16,
                &d_bias,
                (&d_px, &d_py),
                Some(&other),
                (&mut q16, &mut k16, &mut v16),
                rows,
                (heads, hd),
                theta_scale,
                scale,
            )
            .is_err(),
            "{tag}: a mismatched table was read"
        );
    }
}
