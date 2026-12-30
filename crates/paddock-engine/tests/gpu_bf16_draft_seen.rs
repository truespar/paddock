//! The speculative draft's second vocabulary (slot 1172, `bf16_draft_seen`):
//! a draft row's pick over the lm_head prefix and its slot's seen ids is the
//! pick a whole-vocabulary argmax would make over those ids - the lowest id
//! among the best. Integer weights and activations keep every logit exact in
//! whatever order a kernel sums, so the test holds the pick to its ties as
//! well: a seen id level with the prefix's best stays with the prefix (the
//! lower id), and of level seen ids the lowest wins.
//!
//! Gated on: CUDA device + a pack carrying slot 1172.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

use paddock_engine::gpu::QuantTensor;
use paddock_models::ggml_type::GgmlType;

/// `n` integers in `[-span, span]`, deterministic per seed.
fn ints(n: usize, seed: u64, span: i64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) % (2 * span as u64 + 1)) as i64 - span) as f32
        })
        .collect()
}

/// Lowest index of the largest value.
fn argmax(v: impl Iterator<Item = f32>) -> usize {
    let (mut bi, mut bv) = (0, f32::NEG_INFINITY);
    for (i, x) in v.enumerate() {
        if x > bv {
            (bi, bv) = (i, x);
        }
    }
    bi
}

#[test]
fn draft_seen_pick_is_the_whole_vocabulary_argmax_over_its_ids() {
    let Some(e) = common::gpu() else { return };
    if !e.has_bf16_draft_seen() {
        common::missing("pack has no bf16_draft_seen (slot 1172; rebuild packs/cuda)");
        return;
    }
    // Qwen4's hidden size; a head small enough to check on the host
    let (in_dim, vocab, prefix, cap, slots) = (2048usize, 6000usize, 1024usize, 512usize, 5usize);
    let mut w = ints(vocab * in_dim, 0x5eed, 2);
    // rows 0..6 draft for slots 0, 1, 2, 2, 3, 4 (two rows share slot 2)
    let row_slot = [0usize, 1, 2, 2, 3, 4];
    let rows = row_slot.len();
    let x = ints(rows * in_dim, 0xd1a7, 2);
    let dot = |w: &[f32], id: usize, r: usize| -> f32 {
        (0..in_dim)
            .map(|k| w[id * in_dim + k] * x[r * in_dim + k])
            .sum()
    };
    let best_prefix =
        |w: &[f32], r: usize| -> usize { argmax((0..prefix).map(|id| dot(w, id, r))) };
    // the slots' seen ids, ascending, past the prefix:
    // 0: none - the prefix's pick stands
    // 1: row 1's prefix best, copied, and two zero rows - level with the
    //    prefix, which keeps it
    // 2: a full list (cap) of plain rows, for two rows
    // 3: two copies of twice row 4's prefix best - both beat it, the lower id
    //    wins
    // 4: 37 plain rows
    let mut seen: Vec<Vec<usize>> = vec![Vec::new(); slots];
    seen[1] = vec![prefix + 7, prefix + 300, prefix + 4000];
    seen[2] = (0..cap).map(|j| prefix + 3 + j * 9).collect();
    seen[3] = vec![prefix + 50, prefix + 51];
    seen[4] = (0..37).map(|j| prefix + 100 + j * 101).collect();
    let row = |w: &[f32], id: usize| w[id * in_dim..(id + 1) * in_dim].to_vec();
    let b1 = row(&w, best_prefix(&w, 1));
    w[(prefix + 7) * in_dim..(prefix + 8) * in_dim].copy_from_slice(&b1);
    for id in [prefix + 300, prefix + 4000] {
        w[id * in_dim..(id + 1) * in_dim].fill(0.0);
    }
    let b4: Vec<f32> = row(&w, best_prefix(&w, 4))
        .iter()
        .map(|v| 2.0 * v)
        .collect();
    for id in [prefix + 50, prefix + 51] {
        w[id * in_dim..(id + 1) * in_dim].copy_from_slice(&b4);
    }
    // the host's picks: the prefix's, then the whole-vocabulary argmax over
    // the prefix and the row's slot's ids, packed as the kernel packs it
    let logits: Vec<f32> = (0..rows)
        .flat_map(|r| (0..prefix).map(move |id| (r, id)))
        .map(|(r, id)| dot(&w, id, r))
        .collect();
    let picks: Vec<u32> = (0..rows).map(|r| best_prefix(&w, r) as u32).collect();
    let want: Vec<u32> = (0..rows)
        .map(|r| {
            let ids = &seen[row_slot[r]];
            let p = picks[r] as usize;
            let mut best = (dot(&w, p, r), p as u32);
            for (j, &id) in ids.iter().enumerate() {
                let v = dot(&w, id, r);
                if v > best.0 {
                    best = (v, (prefix + j) as u32);
                }
            }
            best.1
        })
        .collect();
    // the planted cases came out as planted
    assert_eq!(want[0], picks[0], "slot 0 has no ids");
    assert_eq!(want[1], picks[1], "a level seen id stays with the prefix");
    assert_eq!(want[4], prefix as u32, "of level seen ids the lowest wins");

    let plane = QuantTensor {
        bytes: e
            .to_device_u8(
                &w.iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap(),
        ty: GgmlType::Bf16,
        dims: vec![in_dim, vocab],
    };
    let mut ids_host = vec![0u32; slots * cap];
    for (s, ids) in seen.iter().enumerate() {
        for (j, &id) in ids.iter().enumerate() {
            ids_host[s * cap + j] = id as u32;
        }
    }
    let cnt_host: Vec<u32> = seen.iter().map(|v| v.len() as u32).collect();
    let d_ids = e.to_device_u32(&ids_host).unwrap();
    let d_cnt = e.to_device_u32(&cnt_host).unwrap();
    let mut d_ext = e.alloc(rows * cap).unwrap();
    // every row at once, then each row alone (a one-slot draft)
    let check = |rs: &[usize], d_ext: &mut cudarc::driver::CudaSlice<f32>| {
        let d_x = e
            .to_device(
                &rs.iter()
                    .flat_map(|&r| x[r * in_dim..(r + 1) * in_dim].to_vec())
                    .collect::<Vec<f32>>(),
            )
            .unwrap();
        let d_logits = e
            .to_device(
                &rs.iter()
                    .flat_map(|&r| logits[r * prefix..(r + 1) * prefix].to_vec())
                    .collect::<Vec<f32>>(),
            )
            .unwrap();
        let mut d_pick = e
            .to_device_u32(&rs.iter().map(|&r| picks[r]).collect::<Vec<u32>>())
            .unwrap();
        let d_rows = e
            .to_device_u32(&rs.iter().map(|&r| row_slot[r] as u32).collect::<Vec<u32>>())
            .unwrap();
        let n_max = rs.iter().map(|&r| seen[row_slot[r]].len()).max().unwrap();
        assert!(
            e.bf16_draft_seen(
                &plane,
                &d_x,
                &d_logits,
                prefix,
                (&d_ids, &d_cnt, cap),
                &d_rows,
                d_ext,
                &mut d_pick,
                rs.len(),
                n_max,
            )
            .unwrap()
        );
        let got = e.to_host_u32(&d_pick).unwrap();
        let want_rs: Vec<u32> = rs.iter().map(|&r| want[r]).collect();
        assert_eq!(got, want_rs, "rows {rs:?}");
    };
    check(&(0..rows).collect::<Vec<_>>(), &mut d_ext);
    for r in 0..rows {
        check(&[r], &mut d_ext);
    }
    eprintln!(
        "draft seen: {rows} rows over {slots} slots (0 - {cap} ids), picks {want:?} \
         against prefix picks {picks:?} - exact"
    );
}
