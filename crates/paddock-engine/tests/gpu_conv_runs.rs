//! The one-launch runs conv (pack slot 1052) against the per-run form a
//! verify walk ran before it, bit for bit: each run's rows through
//! `causal_conv1d_silu` over [its slot's window ; the run], and the window
//! shifted to the last k-1 pre-conv rows of that sequence. The GDN conv sits
//! in front of a row-exact verify's recurrence, so a value may not move.
//!
//! Runs are ragged (1..=9 rows, the verify's chunk range, plus a 2-row run
//! shorter than the window) over slots in scattered order, at Qwen4's conv
//! width (8192 channels, k 4) and a channel count that leaves a partial block.
//!
//! Gated on: CUDA device + built pack carrying the slot.

// Test code: a failed assumption stops the test where it happened.
#![allow(clippy::unwrap_used)]

mod common;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn det(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| (lcg(&mut s) as f32 / (1u64 << 31) as f32) - 0.5)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn runs_conv_matches_per_run_conv() {
    let Some(e) = common::gpu() else { return };
    let k = 4usize;
    let km1 = k - 1;
    for conv_dim in [8192usize, 1000] {
        // (slot, rows): scattered slots, ragged lengths, one run shorter
        // than the window
        let runs: [(usize, usize); 6] = [(5, 2), (0, 9), (3, 1), (7, 4), (1, 6), (2, 3)];
        let n_slots = 8usize;
        let n: usize = runs.iter().map(|r| r.1).sum();
        let x = det(n * conv_dim, 3 + conv_dim as u64);
        let w = det(conv_dim * k, 9);
        let win0 = det(n_slots * km1 * conv_dim, 17);
        let d_x = e.to_device(&x).unwrap();
        let d_w = e.to_device(&w).unwrap();

        // reference: per run, conv over [window ; run] and keep the run's rows
        let mut want = vec![0.0f32; n * conv_dim];
        let mut want_win = win0.clone();
        let mut off = 0usize;
        for &(slot, len) in &runs {
            let wbase = slot * km1 * conv_dim;
            let mut ext = win0[wbase..wbase + km1 * conv_dim].to_vec();
            ext.extend_from_slice(&x[off * conv_dim..(off + len) * conv_dim]);
            let d_ext = e.to_device(&ext).unwrap();
            let mut d_out = e.alloc((km1 + len) * conv_dim).unwrap();
            e.causal_conv1d_silu(&d_ext, &d_w, &mut d_out, km1 + len, conv_dim, k)
                .unwrap();
            let got = e.to_host(&d_out).unwrap();
            want[off * conv_dim..(off + len) * conv_dim].copy_from_slice(&got[km1 * conv_dim..]);
            want_win[wbase..wbase + km1 * conv_dim].copy_from_slice(&ext[len * conv_dim..]);
            off += len;
        }

        let mut roff = Vec::new();
        let mut rlen = Vec::new();
        let mut rslot = Vec::new();
        let mut off = 0usize;
        for &(slot, len) in &runs {
            roff.push(off as u32);
            rlen.push(len as u32);
            rslot.push(slot as u32);
            off += len;
        }
        let d_roff = e.to_device_u32(&roff).unwrap();
        let d_rlen = e.to_device_u32(&rlen).unwrap();
        let d_rslot = e.to_device_u32(&rslot).unwrap();
        let mut d_win = e.to_device(&win0).unwrap();
        let mut d_out = e.to_device(&vec![f32::NAN; n * conv_dim]).unwrap();
        let took = e
            .conv_runs_silu(
                &mut d_win,
                &d_x,
                &d_w,
                &mut d_out,
                &d_roff,
                &d_rlen,
                &d_rslot,
                runs.len(),
                conv_dim,
                k,
            )
            .unwrap();
        if !took {
            common::missing("pack has no one-launch runs conv (slot 1052)");
            return;
        }
        let got = e.to_host(&d_out).unwrap();
        assert_eq!(
            bits(&got),
            bits(&want),
            "[{conv_dim} channels] runs conv parted from the per-run conv"
        );
        let got_win = e.to_host(&d_win).unwrap();
        assert_eq!(
            bits(&got_win),
            bits(&want_win),
            "[{conv_dim} channels] runs conv left another window"
        );
        eprintln!(
            "conv runs [{conv_dim} channels, {} runs, {n} rows]: bit-identical",
            runs.len()
        );
    }
}
