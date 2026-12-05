//! Kolibri 1.1 (Aleph Alpha's official GGUF) on the laguna body's Kolibri
//! flavor: Kolibri 1 with sparse attention in its full layers, K / V shared
//! between them and two dense lead layers.
//!
//! - `kolibri11_round_nvfp4_is_the_rule`: slot 1015 against the NVFP4
//!   rounding its sparse layers were trained with (scale = e4m3(max(amax / 6,
//!   2^-9)), value = scale * e2m1(x / scale), both ties to even and
//!   saturated), bit for bit, over values that sit on the ties, below the
//!   scale floor and past the saturation. Light.
//! - `kolibri11_q4km_vs_reference` (PADDOCK_HEAVY_TESTS + the Q4_K_M file +
//!   `KOLIBRI11_GOLDENS`): every position of the reference's sequences
//!   teacher-forced through the batched lane's prefill, its top-1 against
//!   the same-weights reference model's (the repo's Kolibri 1.1 reference script:
//!   the GGUF's own weights dequantized, every op in f32) - gated like the
//!   other reference-model lanes: the agreement band (`KOLIBRI11_FLOOR`,
//!   default 0.92) and the clear misses (rows the reference calls by a
//!   margin of 0.5 or more, at most 3%). The band is the lane's numeric
//!   class, measured: Kolibri 1 through the same lane against the same
//!   reference (its dense, unrounded arm) on the same four texts scores
//!   92.9% top-1 with 1.4% clear misses - int8 activations on the k-quant
//!   GEMMs and the experts against f32 everywhere. The selection amplifies
//!   it with the context: the reference against itself under a 1e-5
//!   relative perturbation of its embeddings agrees 98.0% below 2184
//!   positions, 94.2% to 16400 and 92.9% at a 24K tail - where this lane
//!   (decode ticks past the pool size) measured 90.0% with 2.4% clear
//!   misses, so run that length at `KOLIBRI11_FLOOR=0.88`. Long sequences take
//!   `KOLIBRI11_CTX` (the load's context) and `PADDOCK_PF_ROWS_WIDE` past
//!   their length (one walk holds every row); `KOLIBRI11_DECODE=K` also
//!   walks each sequence's last K positions as decode ticks, teacher-forced
//!   from a prefill of the rest - the decode lane's selection against the
//!   same rows.
//!
//! No other engine serves Kolibri 1.1 on this box (Aleph Alpha's vLLM plugin
//! needs compute capability 9.0 / 10.x, stock llama.cpp cannot load it), so
//! the reference model is the gate.

mod common;

use paddock_engine::generator::Generator;
use paddock_engine::gpu_model::laguna::GpuLaguna;
use paddock_models::mapped::MappedGguf;
use paddock_models::safetensors::SafetensorsFile;

/// The rule, on the host: nearest e4m3 of a positive x (ties to even,
/// saturated at 448), then e2m1 of each value over that scale.
fn e4m3(x: f32) -> f32 {
    // frexp's exponent (x is a normal f32 here: the scale floor is 2^-9)
    let e = ((x.to_bits() >> 23) & 0xff) as i32 - 126;
    let s = (e - 4).max(-9);
    let q = (x * 2f32.powi(-s)).round_ties_even();
    (q * 2f32.powi(s)).min(448.0)
}

fn e2m1(x: f32) -> f32 {
    let a = x.abs();
    let r: f32 = if a <= 0.25 {
        0.0
    } else if a < 0.75 {
        0.5
    } else if a <= 1.25 {
        1.0
    } else if a < 1.75 {
        1.5
    } else if a <= 2.5 {
        2.0
    } else if a < 3.5 {
        3.0
    } else if a <= 5.0 {
        4.0
    } else {
        6.0
    };
    r.copysign(x)
}

fn round_nvfp4(g: &[f32]) -> Vec<f32> {
    let amax = g.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let s = e4m3((amax / 6.0).max(1.0 / 512.0));
    g.iter().map(|&v| e2m1(v / s) * s).collect()
}

#[test]
fn kolibri11_round_nvfp4_is_the_rule() {
    let Some(exec) = common::gpu() else { return };
    if !exec.has_kolibri11_round_nvfp4() {
        common::missing("pack has no kolibri11_round_nvfp4 (slot 1015)");
        return;
    }
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let groups = 4096usize;
    let mut x = Vec::with_capacity(groups * 16);
    for g in 0..groups {
        // spans from below the 2^-9 scale floor to past the 448 saturation
        let mag = 2f32.powi((next() % 26) as i32 - 14);
        for j in 0..16 {
            let u = (next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            let mut v = u * mag;
            if g % 7 == 0 && j < 8 {
                // values on the e2m1 ties of the group's own scale
                let amax = mag * 6.0;
                let sc = e4m3((amax / 6.0).max(1.0 / 512.0));
                v = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0][j] * sc;
                if j == 7 {
                    v = amax;
                }
            }
            x.push(v);
        }
    }
    let want: Vec<f32> = x.chunks(16).flat_map(round_nvfp4).collect();
    let mut d = exec.to_device(&x).expect("upload");
    exec.kolibri11_round_nvfp4(&mut d, groups as u32)
        .expect("round");
    let got = exec.to_host(&d).expect("download");
    let differ = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    if differ > 0 {
        let i = got
            .iter()
            .zip(&want)
            .position(|(a, b)| a.to_bits() != b.to_bits())
            .expect("a difference");
        println!("first: x {} got {} want {}", x[i], got[i], want[i]);
    }
    assert_eq!(differ, 0, "{differ} of {} values off the rule", x.len());
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// (top-1, its margin over the runner-up)
fn top2(l: &[f32]) -> (usize, f32) {
    let mut best = (0usize, f32::MIN);
    let mut second = f32::MIN;
    for (i, &v) in l.iter().enumerate() {
        if v > best.1 {
            second = best.1;
            best = (i, v);
        } else if v > second {
            second = v;
        }
    }
    (best.0, best.1 - second)
}

#[test]
fn kolibri11_q4km_vs_reference() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("KOLIBRI11_GGUF", common::KOLIBRI11_Q4KM) else {
        common::missing("Kolibri-1.1-Q4_K_M.gguf");
        return;
    };
    let Some(gold) = std::env::var_os("KOLIBRI11_GOLDENS") else {
        common::missing("KOLIBRI11_GOLDENS (the reference script's goldens)");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let floor: f64 = std::env::var("KOLIBRI11_FLOOR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.92);
    let g = SafetensorsFile::open(std::path::Path::new(&gold)).expect("goldens");
    let map = MappedGguf::open(&path).expect("open gguf");
    let ctx: usize = std::env::var("KOLIBRI11_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let decode: usize = std::env::var("KOLIBRI11_DECODE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut m = GpuLaguna::load(exec, &map, ctx).expect("load");
    m.enable_batch(1).expect("enable_batch");
    let (mut agree, mut total, mut clear) = (0usize, 0usize, 0usize);
    // mean |our log-probability - theirs| of the reference's top-1 token and
    // of its runners-up: where top-1 agreement only counts near-tie flips,
    // this sees how far the distributions sit apart
    let (mut d_top, mut d_rest) = (0.0f64, 0.0f64);
    let mut s = 0;
    while let Some((_, ids)) = g.bytes(&format!("s{s}.ids")) {
        let ids: Vec<u32> = i32s(ids).into_iter().map(|t| t as u32).collect();
        let ti = i32s(g.bytes(&format!("s{s}.top_ids")).expect("top ids").1);
        let tl = f32s(g.bytes(&format!("s{s}.top_logits")).expect("top logits").1);
        let tlse = f32s(g.bytes(&format!("s{s}.lse")).expect("lse").1);
        let mut ours = Vec::with_capacity(ids.len());
        m.release_inactive_slots(&[false]);
        let walked = m.prefill_rows_logits(0, &ids, |r, l| {
            ours.push(top2(l));
            let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = l.iter().map(|&v| ((v - mx) as f64).exp()).sum();
            let lse = mx as f64 + sum.ln();
            for k in 0..8 {
                let ours = l[ti[r * 8 + k] as usize] as f64 - lse;
                let theirs = (tl[r * 8 + k] - tlse[r]) as f64;
                if k == 0 {
                    d_top += (ours - theirs).abs();
                } else {
                    d_rest += (ours - theirs).abs() / 7.0;
                }
            }
        });
        // (a sequence past one walk takes the decode leg alone)
        match walked {
            Ok(()) => {}
            Err(e) if e.to_string().contains("one walk holds") => {
                println!(
                    "s{s}: {} tokens - past one walk, the decode leg only",
                    ids.len()
                )
            }
            Err(e) => panic!("prefill: {e}"),
        }
        let (mut ag, mut cl) = (0usize, 0usize);
        // the prefill rows the decode leg walks again (its tail)
        let tail0 = ids.len().saturating_sub(decode + 1);
        let mut ag_tail = 0usize;
        for (r, &(t, _)) in ours.iter().enumerate() {
            let want = ti[r * 8] as usize;
            let margin = tl[r * 8] - tl[r * 8 + 1];
            if t == want {
                ag += 1;
                ag_tail += usize::from(r >= tail0 && r + 1 < ids.len());
            } else if margin >= 0.5 {
                cl += 1;
                if cl <= 3 {
                    println!("  s{s} row {r}: ours {t} vs {want} (reference margin {margin:.2})");
                }
            }
        }
        if !ours.is_empty() {
            println!(
                "s{s}: {} rows, top-1 {ag}/{} = {:.2}%, clear misses {cl}",
                ids.len(),
                ids.len(),
                100.0 * ag as f64 / ids.len() as f64
            );
        }
        if decode > 0 && decode < ids.len() {
            // the rest prefilled, then the last `decode` positions one tick each
            let n0 = ids.len() - decode;
            m.release_inactive_slots(&[false]);
            let mut l = m.forward_prefill(0, &ids[..n0]).expect("prefill");
            let (mut dag, mut dcl) = (0usize, 0usize);
            for r in n0 - 1..ids.len() - 1 {
                let (t, _) = top2(&l);
                let want = ti[r * 8] as usize;
                if t == want {
                    dag += 1;
                } else if tl[r * 8] - tl[r * 8 + 1] >= 0.5 {
                    dcl += 1;
                }
                l = m
                    .forward_batch(&[ids[r + 1]], &[(r + 1) as u32])
                    .expect("decode");
            }
            println!(
                "s{s} decode: {decode} ticks from {n0}, top-1 {dag}/{decode} = {:.2}%, clear misses \
                 {dcl} (the prefill rows there: {ag_tail}/{decode})",
                100.0 * dag as f64 / decode as f64
            );
            agree += dag;
            total += decode;
            clear += dcl;
        }
        agree += ag;
        total += ours.len();
        clear += cl;
        s += 1;
    }
    assert!(total > 0, "no sequences in the goldens");
    let rate = agree as f64 / total as f64;
    println!(
        "all: {agree}/{total} = {:.2}%, clear misses {clear}; mean |d logprob| top-1 {:.4}, \
         runners-up {:.4}",
        100.0 * rate,
        d_top / total as f64,
        d_rest / total as f64
    );
    assert!(rate >= floor, "top-1 {rate:.4} under the {floor} band");
    assert!(
        clear * 100 <= 3 * total,
        "{clear} clear misses in {total} rows"
    );
}

/// The selection (slots 1016-1020) against its definition on a synthetic
/// cache past the pool size: 20000 positions of one slot behind a shuffled
/// block table, NVFP4-rounded keys, five queries from the dense span to past
/// 1024 complete blocks. The pool and the picks must be the reference's -
/// near-ties apart (the tensor cores sum the 128-wide dots in their own
/// order) - and the attention over the kernel's own picks the reference's
/// within the f16 query's rounding; four key splits through the combine the
/// one-split result.
#[test]
fn kolibri11_selection_is_the_definition() {
    use half::f16;
    let Some(exec) = common::gpu() else { return };
    if !exec.has_kolibri11_select() {
        common::missing("pack has no Kolibri 1.1 selection (slots 1016-1020)");
        return;
    }
    let (hd, n_kv, nh) = (128usize, 4usize, 48usize);
    let kv_dim = n_kv * hd;
    let n = 20000usize;
    let bps = n.div_ceil(16) + 1;
    let (top_k, blocks) = (2048usize, 1024usize);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    // the block table: a shuffle
    let mut perm: Vec<u32> = (0..bps as u32).collect();
    for i in (1..perm.len()).rev() {
        let j = ((rnd() * 0.5 + 0.5) * (i as f32 + 1.0)) as usize % (i + 1);
        perm.swap(i, j);
    }
    // keys NVFP4-rounded (the store's class), values plain f16
    let mut kpos = vec![0f32; n * kv_dim];
    for g in kpos.chunks_mut(16) {
        let raw: Vec<f32> = (0..16).map(|_| rnd() * 2.0).collect();
        g.copy_from_slice(&round_nvfp4(&raw));
    }
    let vpos: Vec<f32> = (0..n * kv_dim).map(|_| rnd()).collect();
    let to_pool = |x: &[f32]| {
        let mut b = vec![0u8; bps * 16 * kv_dim * 2];
        for p in 0..n {
            let blk = perm[p / 16] as usize;
            for e in 0..kv_dim {
                let h = f16::from_f32(x[p * kv_dim + e]).to_bits().to_le_bytes();
                let at = ((blk * 16 + p % 16) * kv_dim + e) * 2;
                b[at..at + 2].copy_from_slice(&h);
            }
        }
        b
    };
    let kpool = exec.to_device_u8(&to_pool(&kpos)).expect("k");
    let vpool = exec.to_device_u8(&to_pool(&vpos)).expect("v");
    let bt = exec.to_device_u32(&perm).expect("bt");
    // every complete block's summary
    let ends: Vec<u32> = (0..n / 16).map(|j| (j * 16 + 15) as u32).collect();
    let mut summ = exec.alloc_f16(bps * hd).expect("summ");
    let d_ends = exec.to_device_u32(&ends).expect("ends");
    let d_zero = exec.to_device_u32(&vec![0u32; ends.len()]).expect("slots");
    exec.kolibri11_block_summary(
        &kpool,
        &mut summ,
        (&d_ends, &d_zero),
        (&bt, bps),
        kv_dim,
        ends.len(),
    )
    .expect("summaries");
    let pos = [100u32, 2100, 9000, 16500, 19999];
    let r = pos.len();
    let q: Vec<f32> = (0..r * nh * hd).map(|_| rnd()).collect();
    let d_q = exec.to_device(&q).expect("q");
    let d_pos = exec.to_device_u32(&pos).expect("pos");
    let d_slots = exec.to_device_u32(&vec![0u32; r]).expect("slots");
    let mut qr = exec.alloc_f16(r * 12 * hd).expect("qr");
    exec.kolibri11_q_route(&d_q, &mut qr, nh * hd, r)
        .expect("q route");
    let w = 1.0 / (12.0 * (hd as f32).sqrt());
    let mut bscores = exec.alloc(r * bps).expect("bscores");
    exec.kolibri11_index_scores(
        &qr,
        (&summ, 2),
        (&d_pos, &d_slots),
        (&bt, bps, kv_dim),
        None,
        w,
        (&mut bscores, bps),
        r,
        bps,
    )
    .expect("block scores");
    let mut pool = exec.alloc_u32(r * (blocks + 1)).expect("pool");
    exec.kolibri11_topk(
        (&bscores, bps),
        2,
        &d_pos,
        None,
        blocks,
        (&mut pool, blocks + 1),
        r,
    )
    .expect("pool select");
    let mut scores = exec.alloc(r * blocks * 16).expect("scores");
    exec.kolibri11_index_scores(
        &qr,
        (&kpool, 1),
        (&d_pos, &d_slots),
        (&bt, bps, kv_dim),
        Some((&pool, blocks + 1)),
        w,
        (&mut scores, blocks * 16),
        r,
        blocks * 16,
    )
    .expect("token scores");
    let mut sel = exec.alloc_u32(r * (top_k + 1)).expect("sel");
    exec.kolibri11_topk(
        (&scores, blocks * 16),
        1,
        &d_pos,
        Some((&pool, blocks + 1)),
        top_k,
        (&mut sel, top_k + 1),
        r,
    )
    .expect("pick select");
    let mut out1 = exec.alloc(r * nh * hd).expect("out");
    let geo = (nh, n_kv, 1.0 / (hd as f32).sqrt());
    exec.kolibri11_sparse_attn(
        &d_q,
        (&kpool, &vpool),
        (&d_pos, &d_slots),
        (&bt, bps, kv_dim),
        (&sel, top_k + 1),
        geo,
        &mut out1,
        None,
        r,
    )
    .expect("attention");
    let ns = 4usize;
    let mut po = exec.alloc(nh * r * ns * hd).expect("po");
    let mut pm = exec.alloc(nh * r * ns * 2).expect("pm");
    let mut out4 = exec.alloc(r * nh * hd).expect("out4");
    exec.kolibri11_sparse_attn(
        &d_q,
        (&kpool, &vpool),
        (&d_pos, &d_slots),
        (&bt, bps, kv_dim),
        (&sel, top_k + 1),
        geo,
        &mut out4,
        Some((&mut po, &mut pm, ns)),
        r,
    )
    .expect("split attention");
    let sinks = exec.to_device(&vec![f32::NEG_INFINITY; nh]).expect("sinks");
    exec.attn_combine_batch(&po, &pm, &sinks, &mut out4, nh, hd, ns, r)
        .expect("combine");

    // the prompt passes' arms (slots 1021-1023) over the same rows: the
    // row-tiled scorer + mode 0 picks are slot 1018's mode 1 under the pool
    // size, and the 4-row union attention is slot 1020's within the sums' order
    let union_check = exec.has_kolibri11_union().then(|| {
        let mut sc0 = exec.alloc(r * blocks * 16).expect("scores");
        exec.kolibri11_index_scores_rows(
            &qr,
            &kpool,
            (&d_pos, &d_slots),
            (&bt, bps, kv_dim),
            w,
            (&mut sc0, blocks * 16),
            r,
            blocks * 16,
        )
        .expect("row-tiled scores");
        let mut sel0 = exec.alloc_u32(r * (top_k + 1)).expect("sel0");
        exec.kolibri11_topk(
            (&sc0, blocks * 16),
            0,
            &d_pos,
            None,
            top_k,
            (&mut sel0, top_k + 1),
            r,
        )
        .expect("mode 0 picks");
        let groups = r.div_ceil(paddock_engine::gpu::UNION_ROWS);
        let cap = groups * paddock_engine::gpu::UNION_CAP;
        let (mut ur, mut um, mut uc) = (
            exec.alloc_u32(cap).expect("urow"),
            exec.alloc_u8(cap).expect("umask"),
            exec.alloc_u32(groups).expect("ucount"),
        );
        exec.kolibri11_union(
            (&d_pos, &d_slots),
            (&bt, bps),
            (&sel, top_k + 1),
            r,
            (&mut ur, &mut um, &mut uc),
        )
        .expect("union");
        let mut ou = exec.alloc(r * nh * hd).expect("out");
        exec.kolibri11_union_attn(
            &d_q,
            (&kpool, &vpool, kv_dim),
            (&ur, &um, &uc),
            geo,
            r,
            &mut ou,
        )
        .expect("union attention");
        (
            exec.to_host_u32(&sel0).expect("sel0"),
            exec.to_host(&ou).expect("union out"),
        )
    });
    let pool_h = exec.to_host_u32(&pool).expect("pool");
    let sel_h = exec.to_host_u32(&sel).expect("sel");
    let o1 = exec.to_host(&out1).expect("out");
    let o4 = exec.to_host(&out4).expect("out4");
    // the reference, row by row
    let rq = |i: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(12 * hd);
        for g in q[i * nh * hd..i * nh * hd + 12 * hd].chunks(16) {
            v.extend(round_nvfp4(g));
        }
        v
    };
    let score = |qr: &[f32], k: &[f32]| -> f64 {
        (0..12)
            .map(|h| {
                let d: f64 = (0..hd).map(|e| qr[h * hd + e] as f64 * k[e] as f64).sum();
                d.max(0.0)
            })
            .sum::<f64>()
            * w as f64
    };
    // the top k of (item, score), ties to the earlier item, ascending
    let top = |mut c: Vec<(u32, f64)>, k: usize| -> Vec<u32> {
        c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut t: Vec<u32> = c.into_iter().take(k).map(|x| x.0).collect();
        t.sort();
        t
    };
    let diff = |a: &[u32], b: &[u32]| a.iter().filter(|x| b.binary_search(x).is_err()).count();
    for (i, &p) in pos.iter().enumerate() {
        let p = p as usize;
        let qri = rq(i);
        let complete = (p + 1) / 16;
        let summ_b = |b: usize| -> Vec<f32> {
            let mean: Vec<f32> = (0..hd)
                .map(|e| (0..16).fold(0f32, |s, t| s + kpos[(b * 16 + t) * kv_dim + e]) * 0.0625)
                .collect();
            mean.chunks(16).flat_map(round_nvfp4).collect()
        };
        let want_pool = top(
            (0..complete)
                .map(|b| (b as u32, score(&qri, &summ_b(b))))
                .collect(),
            blocks,
        );
        let got_pool =
            &pool_h[i * (blocks + 1) + 1..i * (blocks + 1) + 1 + pool_h[i * (blocks + 1)] as usize];
        let cands: Vec<(u32, f64)> = want_pool
            .iter()
            .flat_map(|&b| (0..16).map(move |t| b as usize * 16 + t))
            .filter(|&k| k >= 8 && k + 128 <= p)
            .map(|k| (k as u32, score(&qri, &kpos[k * kv_dim..k * kv_dim + hd])))
            .collect();
        let want_sel = top(cands, top_k);
        let base = i * (top_k + 1);
        let got_sel = &sel_h[base + 1..base + 1 + sel_h[base] as usize];
        let (dp, ds) = (diff(&want_pool, got_pool), diff(&want_sel, got_sel));
        // the attention over the kernel's own picks
        let r0 = p.saturating_sub(127);
        let mut keys: Vec<usize> = (0..8.min(r0)).collect();
        keys.extend(r0..=p);
        keys.extend(got_sel.iter().map(|&k| k as usize));
        let mut err = 0f64;
        for h in 0..nh {
            let g = h / 12;
            let qh: Vec<f32> = q[(i * nh + h) * hd..(i * nh + h + 1) * hd]
                .iter()
                .map(|&v| f16::from_f32(v).to_f32())
                .collect();
            let sc: Vec<f64> = keys
                .iter()
                .map(|&k| {
                    (0..hd)
                        .map(|e| {
                            qh[e] as f64
                                * f16::from_f32(kpos[k * kv_dim + g * hd + e]).to_f32() as f64
                        })
                        .sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|&v| (v - mx).exp()).collect();
            let l: f64 = ex.iter().sum();
            for e in 0..hd {
                let o: f64 = keys
                    .iter()
                    .zip(&ex)
                    .map(|(&k, &x)| {
                        x * f16::from_f32(vpos[k * kv_dim + g * hd + e]).to_f32() as f64
                    })
                    .sum::<f64>()
                    / l;
                err = err.max((o - o1[(i * nh + h) * hd + e] as f64).abs());
            }
        }
        let split: f32 = o1[i * nh * hd..(i + 1) * nh * hd]
            .iter()
            .zip(&o4[i * nh * hd..(i + 1) * nh * hd])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        println!(
            "p {p}: pool {} of {} off, picks {} of {} off, attention max |err| {err:.2e}, 4 splits vs 1 {split:.2e}",
            dp,
            want_pool.len(),
            ds,
            want_sel.len()
        );
        assert_eq!(got_pool.len(), want_pool.len(), "p {p}: pool size");
        assert_eq!(got_sel.len(), want_sel.len(), "p {p}: picks");
        assert!(
            dp <= 2 && ds * 200 <= want_sel.len().max(1),
            "p {p}: the selection parts from the definition"
        );
        assert!(err < 3e-3, "p {p}: attention {err:.2e} off the reference");
        assert!(split < 1e-4, "p {p}: the split fold parts by {split:.2e}");
        if let Some((sel0, ou)) = &union_check {
            let un: f32 = o1[i * nh * hd..(i + 1) * nh * hd]
                .iter()
                .zip(&ou[i * nh * hd..(i + 1) * nh * hd])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            println!("  union attention vs the row's {un:.2e}");
            assert!(un < 1e-4, "p {p}: the union attention parts by {un:.2e}");
            if (p + 1) / 16 <= blocks {
                assert_eq!(
                    &sel0[base..base + 1 + sel_h[base] as usize],
                    &sel_h[base..base + 1 + sel_h[base] as usize],
                    "p {p}: mode 0 picks are not the pooled path's under the pool size"
                );
            }
        }
    }
}

/// The prefix cache across the sparse layers (heavy + the Q4_K_M file +
/// `KOLIBRI11_TEXT`, a long text): a prompt past the pool size prefilled
/// cold, its slot released (the radix keeps its blocks - and the block
/// summaries beside them), then the same prompt on the other slot, and one
/// whose last 40 tokens were rewritten: each resumes off the cache and lands
/// the cold walk's last-row pick, its logits within the class's noise of it.
#[test]
fn kolibri11_q4km_prefix_resumes() {
    if !common::heavy() {
        return;
    }
    let Some(path) = common::model("KOLIBRI11_GGUF", common::KOLIBRI11_Q4KM) else {
        common::missing("Kolibri-1.1-Q4_K_M.gguf");
        return;
    };
    let Some(text) = std::env::var_os("KOLIBRI11_TEXT") else {
        common::missing("KOLIBRI11_TEXT (a long text file)");
        return;
    };
    let Some(exec) = common::gpu_arc() else {
        return;
    };
    let map = MappedGguf::open(&path).expect("open gguf");
    let tok = paddock_tokenizer::GgufTokenizer::from_gguf(map.gguf()).expect("tokenizer");
    let body = std::fs::read_to_string(text).expect("text");
    let mut a = tok
        .encode(&format!("<|im_start|>user\n{body}"))
        .expect("encode");
    a.truncate(20000);
    let tail = tok
        .encode("\nFasse den Text in einem Satz zusammen.<|im_end|>\n<|im_start|>assistant\n")
        .expect("encode");
    a.extend(&tail);
    let mut b = a[..a.len() - 40].to_vec();
    b.extend(
        tok.encode("\nWelche Orte nennt der Text?<|im_end|>\n<|im_start|>assistant\n")
            .expect("encode"),
    );
    let mut m = GpuLaguna::load(exec, &map, 32768).expect("load");
    // b cold, then a fresh lane (an empty radix): a cold, then each resumed
    m.enable_batch(2).expect("enable_batch");
    let cold_b = m.forward_prefill(0, &b).expect("cold b");
    assert_eq!(m.take_prefill_reused(0), 0, "a first prompt is cold");
    m.enable_batch(2).expect("enable_batch again");
    let cold_a = m.forward_prefill(0, &a).expect("cold a");
    assert_eq!(m.take_prefill_reused(0), 0, "a fresh lane is cold");
    m.release_inactive_slots(&[false, false]);
    let warm_b = m.forward_prefill(1, &b).expect("warm b");
    let reused_b = m.take_prefill_reused(1);
    m.release_inactive_slots(&[false, false]);
    let warm_a = m.forward_prefill(1, &a).expect("warm a");
    let reused_a = m.take_prefill_reused(1);
    println!(
        "a {} tokens resumed at {reused_a}; b (a's last 40 rewritten) {} resumed at {reused_b}",
        a.len(),
        b.len()
    );
    assert!(reused_a + 512 >= a.len(), "a must resume near its end");
    assert!(
        reused_b > 0 && reused_b + 40 <= b.len(),
        "b must resume before its rewrite"
    );
    let check = |what: &str, cold: &[f32], warm: &[f32]| {
        let (tc, gap) = top2(cold);
        let (tw, _) = top2(warm);
        let dmax = cold
            .iter()
            .zip(warm)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!(
            "{what}: cold top1 {tc} (margin {gap:.3}) resumed top1 {tw}, max |diff| {dmax:.4}"
        );
        assert!(
            tc == tw || gap < 0.5,
            "{what}: the resumed walk picks differently"
        );
        assert!(dmax < 3.0, "{what}: resumed logits part by {dmax}");
    };
    check("a", &cold_a, &warm_a);
    check("b", &cold_b, &warm_b);
}
