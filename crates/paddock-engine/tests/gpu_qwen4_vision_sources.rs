//! Qwen4's picture tower from either source - the mmproj companion GGUF and
//! the FP8 checkpoint's own `model.visual.*` - is one tower: the same
//! pixel budget, the same resident bytes, and every picture row bit for bit.
//! The checkpoint's BF16 tensors are the mmproj's under other names (the
//! patch embedding split into its two temporal slices), so anything short of
//! byte identity is a name-map or layout bug in the checkpoint reader.
//!
//! Heavy: `QWEN4_MMPROJ=<mmproj GGUF>` and `QWEN4_FP8_DIR=<checkpoint dir>`.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu_model::qwen35::vision::VisionModel;
use paddock_models::mapped::MappedGguf;
use paddock_models::safetensors::ShardedSafetensors;

/// A deterministic picture with edges, gradients and texture.
fn picture(w: usize, h: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761);
    let mut px = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (s >> 27) as usize;
            let ring =
                ((x as i64 - w as i64 / 2).pow(2) + (y as i64 - h as i64 / 3).pow(2)) as usize;
            px.push(((x * 255 / w) ^ (ring >> 6)) as u8 ^ n as u8);
            px.push((y * 255 / h) as u8 + if (x / 24 + y / 24) % 2 == 0 { 40 } else { 0 });
            px.push(((x + 2 * y) % 251) as u8);
        }
    }
    px
}

#[test]
fn checkpoint_tower_is_the_mmproj_tower() {
    let (Ok(mmproj), Ok(dir)) = (
        std::env::var("QWEN4_MMPROJ"),
        std::env::var("QWEN4_FP8_DIR"),
    ) else {
        common::missing("QWEN4_MMPROJ + QWEN4_FP8_DIR (Qwen4's mmproj and its FP8 checkpoint)");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let map = MappedGguf::open(std::path::Path::new(&mmproj)).unwrap();
    let a = VisionModel::load(exec.clone(), &map).unwrap();
    let dir = std::path::Path::new(&dir);
    let st = ShardedSafetensors::open_dir(dir).unwrap();
    let b = VisionModel::load_hf(exec.clone(), &st, dir).unwrap();
    assert_eq!(a.weight_bytes(), b.weight_bytes(), "resident tower bytes");
    assert_eq!(a.image_mean, b.image_mean);
    assert_eq!(a.image_std, b.image_std);
    let (ba, bb) = (a.budget(), b.budget());
    assert_eq!(
        (ba.min_pixels, ba.max_pixels),
        (bb.min_pixels, bb.max_pixels),
        "pixel budget"
    );

    // a page-ish, a wide strip and a small square, each alone and the two
    // same-size ones as one batched pass
    for &(w, h) in &[(1240usize, 1754usize), (1600, 320), (448, 448)] {
        let rgb = picture(w, h, (w * 31 + h) as u32);
        let (img, tw, th) = a.preprocess_rgb(&rgb, w, h);
        let (img_b, tw_b, th_b) = b.preprocess_rgb(&rgb, w, h);
        assert_eq!((tw, th), (tw_b, th_b), "{w}x{h}: resize target");
        assert!(
            img.iter()
                .zip(&img_b)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        let rgb2 = picture(w, h, 7 + w as u32);
        let (img2, _, _) = a.preprocess_rgb(&rgb2, w, h);
        let batch = [(&img[..], tw, th), (&img2[..], tw, th)];
        let oa = a.encode_batch(&batch).unwrap();
        let ob = b.encode_batch(&batch).unwrap();
        for (k, (x, y)) in oa.iter().zip(&ob).enumerate() {
            assert_eq!((x.nx, x.ny), (y.nx, y.ny));
            let hx = exec.to_host(&x.embd).unwrap();
            let hy = exec.to_host(&y.embd).unwrap();
            let diff = hx
                .iter()
                .zip(&hy)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count();
            assert_eq!(
                diff,
                0,
                "{w}x{h} picture {k}: {diff} of {} rows' values differ",
                hx.len()
            );
        }
        eprintln!(
            "{w}x{h} -> {tw}x{th}: {} picture rows x2, both sources bit-identical",
            oa[0].nx * oa[0].ny
        );
    }
}
