//! The layer tails that land as their projection's mmq rows (slots
//! 1075-1076) against the two passes they replace, byte for byte: the GDN
//! gated norm then `quantize_q8_mmq`, and the attention output's sigmoid gate
//! then `quantize_q8_mmq` - every record, the padded rows' zeros included.
//! Qwen4-35B-A3B's shapes: 32 value heads of 128, a 4096-wide attention
//! output; 300 rows (a ragged second 128-row group).

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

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

#[test]
fn quantizing_tails_are_the_pass_then_the_quantize() {
    let Some(e) = common::gpu() else { return };
    let (n, hv, vd, qd) = (300usize, 32usize, 128usize, 4096usize);
    let rows_pad = n.next_multiple_of(128);
    // a non-zero canary everywhere, so a record left unwritten shows
    let canary = vec![0x5au8; (hv * vd).max(qd) / 128 * rows_pad * 144];

    let x = e.to_device(&det(n * hv * vd, 1, 4.0)).unwrap();
    let z = e.to_device(&det(n * hv * vd, 2, 8.0)).unwrap();
    let w = e.to_device(&det(vd, 3, 1.0)).unwrap();
    let mut core = e.alloc(n * hv * vd).unwrap();
    e.q4x_gdn_gated_norm(&x, &z, &w, &mut core, None, n * hv, vd, 1e-6)
        .unwrap();
    let mut want = e.to_device_u8(&canary).unwrap();
    e.quantize_q8_mmq(&core, &mut want, hv * vd, n).unwrap();
    let mut got = e.to_device_u8(&canary).unwrap();
    if !e
        .q4x_gdn_gated_norm_q8mmq(&x, &z, &w, &mut got, n, hv, vd, 1e-6)
        .unwrap()
    {
        common::missing("pack has no quantizing tails (slots 1075-1076)");
        return;
    }
    let len = hv * vd / 128 * rows_pad * 144;
    assert!(
        e.to_host_u8_len(&want, len).unwrap() == e.to_host_u8_len(&got, len).unwrap(),
        "gated norm: the records differ from norm + quantize"
    );

    let a = e.to_device(&det(n * qd, 4, 3.0)).unwrap();
    let g = e.to_device(&det(n * qd, 5, 10.0)).unwrap();
    let mut gated = e.to_device(&e.to_host(&a).unwrap()).unwrap();
    e.mul_sigmoid(&mut gated, &g, n * qd).unwrap();
    let mut want = e.to_device_u8(&canary).unwrap();
    e.quantize_q8_mmq(&gated, &mut want, qd, n).unwrap();
    let mut got = e.to_device_u8(&canary).unwrap();
    assert!(e.q4x_mul_sigmoid_q8mmq(&a, &g, &mut got, qd, n).unwrap());
    let len = qd / 128 * rows_pad * 144;
    assert!(
        e.to_host_u8_len(&want, len).unwrap() == e.to_host_u8_len(&got, len).unwrap(),
        "sigmoid gate: the records differ from mul_sigmoid + quantize"
    );
    eprintln!(
        "gated norm and sigmoid gate: mmq records byte-identical ({n} rows, padded to {rows_pad})"
    );
}
