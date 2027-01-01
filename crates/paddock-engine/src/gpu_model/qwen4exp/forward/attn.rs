//! The attention sublayer of a walk: the gated q / k / v projections, the
//! K/V appends, and the core that attends - QSA's sparse walk or the dense
//! kernels - over the pool's pages (the trunk) or the MTP head's own planes.

use super::*;

/// An MTP chain step's view under index sharing (`mtp::share_on`): its rows
/// attend to what step 0's last row of their slot attended - that row's
/// selection and its tail up to its position - while their own K / V and
/// index keys still land at their own positions. That is how vLLM serves the
/// head (`index_share_for_mtp_iteration`): a chain step never attends to the
/// chain's own rows, the drafts above step 0's, itself included.
pub(super) struct ChainSee<'a> {
    /// step 0's last-row head position, one a chain row
    pub(super) pos: &'a [u32],
    /// step 0 attended through the indexer, and its selections and counts
    /// sit staged in `d_qsa_sel` / `d_qsa_cnt`, one a chain row
    pub(super) staged: bool,
}

/// Gated full attention, dense path. The QSA sparse walk is a later rung and
/// is exact anyway while the visible window stays inside the indexer budget.
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_pass(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &super::super::AttnW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    kc: &mut CudaSlice<u8>,
    vc: &mut CudaSlice<u8>,
    // the layer's QSA indexer state (compressed keys, raw ring); None where
    // the lane keeps none (an old pack, an MTP head off GB10)
    idx: Option<(&mut CudaSlice<half::bf16>, &mut CudaSlice<f32>)>,
    // this walk attends through QSA (needs `idx`); else the dense kernels
    qsa: bool,
    // `kc` / `vc` hold NVFP4 head rows (`KV4`, the trunk's pools); the MTP
    // head's own planes keep `KV()`
    kv4: bool,
    max_ctx: usize,
    // the block table `kc` / `vc` / the index are read through, and its
    // stride: the pool's (the trunk) or the MTP head's own
    tab: &CudaSlice<u32>,
    bps: usize,
    n: usize,
    phase: Phase,
    runs: &[Run],
    // a mixed walk's leading decode rows (see `walk_lead`); `runs` is then
    // just the prompt runs behind them
    lead: usize,
    // the sequence position of a single-sequence walk's first row (a runs
    // walk's runs carry their own)
    row0: usize,
    fork_ok: bool,
    // append the rows' K / V and index keys and stop: the MTP head's fed
    // rows, whose only product is the cache (by rows where the pack has that,
    // at any depth: a code may then lie a step beside the full pass's)
    kv_only: bool,
    // an MTP chain step's view under index sharing (`ChainSee`)
    see: Option<&ChainSee>,
) -> Result<(), GpuModelError> {
    let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
    let (kv_dim, q_dim) = (nkv * hd, nh * hd);
    let yarn = yarn_params(c);
    let mine = hc::arrive(e, sc, stage, |sc, stage, rows| {
        let on = fork_ok && !kv_only;
        Ok(on && stage.input_rows(e, &w.q, &mut sc.d_qg, rows)?)
    })?;
    // a sparse walk of the decode band, where the pack has it by rows (not
    // on a tensor-parallel rank: its heads are its share of them)
    let idx = match idx {
        Some(held) if (qsa || kv_only) && !kv4 && mine.is_none() && e.tp().is_none() => {
            if let Some(run) = qsa_row::takes(w, sc, stage, n, phase, runs) {
                return qsa_row::attn_pass(
                    e,
                    c,
                    w,
                    sc,
                    stage,
                    (kc, vc),
                    held,
                    max_ctx,
                    (tab, bps),
                    (n, run),
                    fork_ok,
                    kv_only,
                    see,
                );
            }
            Some(held)
        }
        other => other,
    };
    // q and the k/v pair are independent from `d_bi` down to the attention
    // kernel: same fork shape as the GDN and MoE blocks above.
    // One-launch q|k|v (slot 424, the rival's qkv_proj shape): q rows first,
    // then k, then v with equal widths -- exactly the export's row-routing
    // contract (r < oq -> Y, < oq+okv -> Yk, else Yv). Main stream, before
    // the fork; per-segment bit-identity with the separate launches is the
    // export's documented contract. bf16 route only.
    let bf16_route = !(stage.f16_ok && n >= super::super::f16_min_batch() && n <= stage.f16_max);
    let fused_qkv = n >= 2
        && bf16_route
        && !stage.inv
        && !stage.exact_band
        && super::super::fuse_attn_qkv_on()
        && e.has_bf16_qkv_gemm()
        && match &w.qkv_f {
            Some(f) => {
                e.bf16_qkv_gemm(
                    f,
                    &sc.d_bi,
                    &mut sc.d_qg,
                    &mut sc.d_k,
                    &mut sc.d_v,
                    c.attn_q_rows(),
                    kv_dim,
                    n,
                )?;
                true
            }
            None => false,
        };
    // a row-exact walk forks only where both branches' planes run their
    // multi-row twins (a one-row fallback stages through `stage`)
    let twins = !stage.row_exact || [&w.q, &w.k, &w.v].iter().all(|p| p.exact_twin(e));
    let attn_forked = fork_ok && twins && super::super::gdn_fork_enabled() && e.side_fork().is_ok();
    // until the join no plane may stage rows one at a time (`DenseStage::forked`)
    stage.forked = attn_forked;
    // the launch over the narrow planes projected the indexer's rows too
    let mut indexed = false;
    if attn_forked {
        if !fused_qkv {
            // the three narrow planes in one launch, where a stream takes them
            let three = &mut [
                (&w.k, &mut sc.d_k),
                (&w.v, &mut sc.d_v),
                (&w.idx_qk, &mut sc.d_idx_qk),
            ];
            let planes = if idx.is_some() { 3 } else { 2 };
            if DensePlane::matmul_together(e, &mut three[..planes], &sc.d_bi, n, stage)? {
                indexed = idx.is_some();
            } else {
                bi_matmul(e, &w.k, &sc.d_bi, None, &mut sc.d_k, n, stage)?;
                bi_matmul(e, &w.v, &sc.d_bi, None, &mut sc.d_v, n, stage)?;
            }
        }
        // k_norm carries the +1 already (Gemma (1+w), folded at load)
        e.rmsnorm_batch(&sc.d_k, &w.k_norm.buf, &mut sc.d_kn, hd, c.eps, n * nkv)?;
        e.imrope(
            &mut sc.d_kn,
            &sc.d_mrope,
            n,
            nkv,
            hd,
            c.rotary_dim,
            yarn,
            MROPE_SECTIONS,
        )?;
        kv_append(
            e,
            &sc.d_kn,
            kc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            nkv,
            hd,
            n,
            kv4,
        )?;
        kv_append(
            e,
            &sc.d_v,
            vc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            nkv,
            hd,
            n,
            kv4,
        )?;
        e.side_end()?;
        if !kv_only {
            if !fused_qkv {
                bi_rest(e, &w.q, &sc.d_bi, &mut sc.d_qg, n, mine.as_ref(), stage)?;
            }
            e.split_qg(&sc.d_qg, &mut sc.d_q, &mut sc.d_agate, n, nh, hd)?;
            e.rmsnorm_batch(&sc.d_q, &w.q_norm.buf, &mut sc.d_qn, hd, c.eps, n * nh)?;
            e.imrope(
                &mut sc.d_qn,
                &sc.d_mrope,
                n,
                nh,
                hd,
                c.rotary_dim,
                yarn,
                MROPE_SECTIONS,
            )?;
        }
        e.side_join()?;
        stage.forked = false;
    } else {
        // Close the window before the q matmul: attn-qmm opened at whatever
        // lap last closed before this function, so it billed the layer's
        // pre-attention work too. With this, attn-qmm is the q GEMM and the
        // activation quantize `kq_matmul` runs inside it - and nothing else -
        // which is what the bench's 353 us for this plane compares against.
        pm_lap(e, "attn-pre");
        let bq = !fused_qkv && bi_preq(e, sc, &[&w.q, &w.k, &w.v], c.hidden, n, stage)?;
        // q | gate land split off the pre-quantized rung (slot 1082)
        if !kv_only {
            let qgs = (&mut sc.d_qg, &mut sc.d_q, &mut sc.d_agate);
            let wq = (!fused_qkv).then_some(&w.q);
            qg_split(
                e,
                wq,
                &sc.d_bi,
                bq.then_some(&sc.d_hcq),
                qgs,
                n,
                (nh, hd),
                stage,
            )?;
        }
        pm_lap(e, "attn-qmm");
        if !fused_qkv {
            bi_matmul(
                e,
                &w.k,
                &sc.d_bi,
                bq.then_some(&sc.d_hcq),
                &mut sc.d_k,
                n,
                stage,
            )?;
            bi_matmul(
                e,
                &w.v,
                &sc.d_bi,
                bq.then_some(&sc.d_hcq),
                &mut sc.d_v,
                n,
                stage,
            )?;
        }
        // Split the projections from the passes that follow them: attn-qkv is
        // 1.62 ms a layer and holds three narrow GEMMs plus six full-plane
        // passes (split, 2 norms, 2 mrope, 2 append), and which half carries
        // the cost decides whether the lever is a fused-QKV plane (concat_q8 +
        // one wide GEMM) or a fused post-pass (the slot-309 shape).
        pm_lap(e, "attn-proj");
        // q_norm/k_norm carry the +1 already (Gemma (1+w), folded at load)
        if !kv_only {
            e.rmsnorm_batch(&sc.d_q, &w.q_norm.buf, &mut sc.d_qn, hd, c.eps, n * nh)?;
        }
        e.rmsnorm_batch(&sc.d_k, &w.k_norm.buf, &mut sc.d_kn, hd, c.eps, n * nkv)?;
        if !kv_only {
            e.imrope(
                &mut sc.d_qn,
                &sc.d_mrope,
                n,
                nh,
                hd,
                c.rotary_dim,
                yarn,
                MROPE_SECTIONS,
            )?;
        }
        e.imrope(
            &mut sc.d_kn,
            &sc.d_mrope,
            n,
            nkv,
            hd,
            c.rotary_dim,
            yarn,
            MROPE_SECTIONS,
        )?;
        kv_append(
            e,
            &sc.d_kn,
            kc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            nkv,
            hd,
            n,
            kv4,
        )?;
        kv_append(
            e,
            &sc.d_v,
            vc,
            &sc.d_pos,
            &sc.d_slots,
            tab,
            bps,
            nkv,
            hd,
            n,
            kv4,
        )?;
    }
    pm_lap(e, "attn-qkv");
    // the indexer's compressed keys are cache as much as K / V are, so a
    // fed-rows walk writes them too before it stops
    let cache = match idx {
        Some((cache, ring)) => {
            qsa_index(e, c, w, sc, stage, cache, ring, tab, bps, n, indexed)?;
            pm_lap(e, "attn-qsa-index");
            Some(cache)
        }
        None => None,
    };
    if kv_only {
        return Ok(());
    }
    // a chain step under index sharing sees what step 0 saw: from here on
    // its rows' positions are step 0's, which ends their tails there (the
    // appends above wrote at their own)
    if let Some(see) = see {
        e.upload_u32(see.pos, &mut sc.d_pos)?;
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let sparse = match cache {
        Some(cache) if qsa => {
            match see {
                Some(s) if s.staged => qsa_attend_selected(
                    e,
                    c,
                    sc,
                    kc,
                    vc,
                    tab,
                    bps,
                    n,
                    scale,
                    kv4,
                    stage.tick_rows(),
                    None,
                )?,
                _ => qsa_attend(
                    e,
                    c,
                    sc,
                    cache,
                    kc,
                    vc,
                    max_ctx,
                    tab,
                    bps,
                    n,
                    scale,
                    kv4,
                    stage.tick_rows(),
                    // a single-sequence prompt walk's rows below the QSA line
                    // are a prefix: they skip QSA for the dense kernel - from
                    // the even position before the line, since the pair
                    // kernel pairs (even, even + 1) by position and the first
                    // deep row's partner sits just below it (a runs walk
                    // keeps every row, so the pair forms there too). Where
                    // no dense kernel can take them - a pack without the f16
                    // one, an NVFP4 pool - every row stays
                    stage.inv.then(|| match phase {
                        Phase::Prefill if !kv4 && dense_takes_below(e, hd) => {
                            (QSA_DENSE_EXACT & !1).saturating_sub(row0).min(n)
                        }
                        _ => 0,
                    }),
                )?,
            }
            pm_lap(e, "attn-qsa");
            true
        }
        _ => false,
    };
    if sparse && stage.inv && !kv4 {
        dense_below_qsa(e, c, sc, kc, vc, tab, bps, n, phase, runs, row0, scale)?;
    }
    if kv4 && !sparse {
        return Err(GpuModelError::Unsupported(
            "qwen4exp: a dense attention walk over an NVFP4 KV pool (the lane pins QSA)".into(),
        ));
    }
    if sparse {
        // the QSA output is in d_attn, where the dense kernels would put it
    } else if matches!(phase, Phase::PrefillRuns) && stage.row_exact {
        // A decode-exact verify walk: every row is a decode tick's row - one
        // query at its own position against its slot's keys, its K/V
        // appended above - so the decode attention's own dispatch covers
        // them, and each row's output is the one the tick computes (the
        // dense planes are row-exact the same way). Rows of one slot repeat
        // its slot; the decode kernels take every row independently.
        attn_core(
            e,
            c,
            sc,
            kc,
            vc,
            max_ctx,
            tab,
            bps,
            n,
            Phase::DecodeBatch,
            &[],
            scale,
        )?;
    } else if matches!(phase, Phase::PrefillRuns) && lead > 0 {
        // A mixed walk: the decode rows lead, one per slot at its own
        // position, so the decode attention's dispatch (the class a decode
        // tick runs, split-KV where elected) covers rows [0, lead) exactly -
        // every row's K/V was appended above, before any read. The prompt
        // runs behind them take the tiled prefill kernel through a tile table
        // staged over those runs alone.
        attn_core(
            e,
            c,
            sc,
            kc,
            vc,
            max_ctx,
            tab,
            bps,
            lead,
            Phase::DecodeBatch,
            &[],
            scale,
        )?;
        if !runs.is_empty() {
            attn_core(e, c, sc, kc, vc, max_ctx, tab, bps, n, phase, runs, scale)?;
        }
    } else {
        attn_core(e, c, sc, kc, vc, max_ctx, tab, bps, n, phase, runs, scale)?;
    }
    pm_lap(e, "attn-core");
    // the gate lands as the o projection's rows (bi_q.rs): the multiply was a
    // full round trip of d_attn and the quantize another read of it
    attn_gate_out(e, sc, &w.o, n, q_dim, stage)?;
    pm_lap(e, "attn-out");
    Ok(())
}

/// Whether the dense prefill route is the f16 kernel, which reads any row
/// range of a walk (`dense_below_qsa`).
fn dense_takes_below(e: &GpuExecutor, hd: usize) -> bool {
    hd == 256
        && e.pack_version() >= [0, 25, 0]
        && super::super::attn_pf16_enabled()
        && e.has_attn_prefill_f16_paged()
}

/// A batch-invariant prompt walk that attends through QSA: a row takes QSA
/// only past `QSA_DENSE_EXACT` visible tokens (`qsa_for`'s own line), so the
/// rows at or below it - a shallow prompt packed beside a deep one, or a deep
/// prompt's own head - re-attend here on the dense kernel their own walk
/// runs, each prompt's shallow rows one launch. Below the line QSA selects
/// every block, so this is the same attention; what it fixes is which
/// kernel's association a row gets, which otherwise followed the deepest
/// row beside it. Only where the dense route is the f16 prefill kernel.
#[allow(clippy::too_many_arguments)]
fn dense_below_qsa(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    kc: &CudaSlice<u8>,
    vc: &CudaSlice<u8>,
    tab: &CudaSlice<u32>,
    bps: usize,
    n: usize,
    phase: Phase,
    runs: &[Run],
    row0: usize,
    scale: f32,
) -> Result<(), GpuModelError> {
    let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
    if !dense_takes_below(e, hd) {
        return Ok(());
    }
    // rows [off, off + k) of the walk see at most QSA_DENSE_EXACT tokens
    let below = |row0: usize, len: usize| len.min(QSA_DENSE_EXACT.saturating_sub(row0));
    let spans: Vec<(usize, usize)> = match phase {
        Phase::PrefillRuns => runs.iter().map(|r| (r.off, below(r.row0, r.len))).collect(),
        Phase::Prefill => vec![(0, below(row0, n))],
        _ => Vec::new(),
    };
    for (off, k) in spans.into_iter().filter(|&(_, k)| k > 0) {
        e.attn_prefill_f16_paged_at(
            &sc.d_qn,
            kc,
            vc,
            &sc.d_sinks,
            &mut sc.d_attn,
            &sc.d_pos,
            &sc.d_slots,
            off,
            tab,
            bps,
            nh,
            nkv,
            hd,
            nkv * hd,
            0,
            k,
            scale,
            KV(),
        )?;
    }
    Ok(())
}

/// The attention core of `attn_pass`: rows [0, n) against the carried KV,
/// dispatched by `phase` (decode kernels read one query row per slot, the
/// prefill tile walks the run table staged for `runs`). K/V for every row
/// is appended before this runs. Output rows land in `d_attn`. Every arm is
/// a paged kernel reading `kc` / `vc` through `tab` - the pool's table, or
/// the MTP head's own over its dense planes - each the
/// bit-identical twin of the dense-strip kernel this lane took before its KV
/// was paged (gate: tests/gpu_paged_attn_modes.rs).
#[allow(clippy::too_many_arguments)]
fn attn_core(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    kc: &CudaSlice<u8>,
    vc: &CudaSlice<u8>,
    max_ctx: usize,
    tab: &CudaSlice<u32>,
    bps: usize,
    n: usize,
    phase: Phase,
    runs: &[Run],
    scale: f32,
) -> Result<(), GpuModelError> {
    let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
    let kv_dim = nkv * hd;
    // tcgen05 decode attention (pack slot 431, the <256,6> instantiation built
    // for qwen3.8's 24q/4kv/hd256 - the same geometry). Needs e4m3 pools
    // (PADDOCK_Q38FN_KV8=1): its TMA maps assume 1-byte elements. It reads
    // the table only for the pages under each row's keys (the window below
    // bounds its tick table, not its reach). The effective window is the CONSTANT
    // max_ctx+16, never a live band - this walk is graph-captured, and a
    // window derived from live positions would bake into a replay (qwen35
    // precedent, including the +16 exact-multiple corner). Sinks here are
    // -1e30 (= the no-op fold the kernel's contract ignores), so dropping
    // them is exact. FINAL-output contract: rows land in d_attn, no combine.
    // A numerics CLASS change (tcgen05 MMA vs the SIMT f32 walk) - judged on
    // quality, kill switch PADDOCK_Q38FN_ATTN_TC5=0. Declines (rc -2/-3)
    // fall through to the arms below.
    // This model is 24q/2kv (config.json num_key_value_heads = 2, G=12 - Not
    // the qwen3.8-dense 4kv the campaign notes carry). G=12 cannot ride the
    // kernel's 8-row M tile, so each physical kv head presents as two virtual
    // G=6 heads: q rows, cells and the output already index by kvh*G+g, which
    // the virtual numbering makes exactly right, and the pack infers the
    // physical head for the KV pool offset from the kv_dim mismatch
    // (kvh_div = nkv_virt*hd/kv_dim). Doubles the cells too: batch*4 CTAs.
    let nkv_virt = if nkv > 0 && nh == nkv * 12 {
        nkv * 2
    } else {
        nkv
    };
    let tc5_done = matches!(phase, Phase::Decode | Phase::DecodeBatch)
        && super::super::attn_tc5_enabled()
        && KV() == KvDtype::Fp8E4m3
        && hd == 256
        && nkv_virt > 0
        && nh == nkv_virt * 6
        && max_ctx.is_multiple_of(16)
        && e.has_attn_decode_tc5_paged()
        && {
            let ok = e.attn_decode_tc5_paged(
                &sc.d_qn,
                kc,
                vc,
                &sc.d_sinks,
                &mut sc.d_attn,
                &sc.d_pos,
                Some(&sc.d_slots),
                tab,
                bps,
                nh,
                nkv_virt,
                hd,
                kv_dim,
                max_ctx + 16,
                n,
                scale,
                KV(),
            )?;
            if ok {
                super::super::witness_once("attn-tc5", n, nh, hd);
            }
            ok
        };
    if !tc5_done {
        match phase {
            // The single-slot entry reads `slots[0]` for every row (its own
            // documented contract: "slots uniform across rows, true for every
            // prefill path"), so a wave has to take the per-TILE entry or every
            // run silently attends to the first run's cache. Measured before the
            // fix: run 0 exact, runs 1 and 2 off by 0.66-0.79 logits with the
            // grouped MoE lane off, i.e. not a numeric-class artefact.
            // Every run in ONE tensor-core launch: the paged dispatcher's hd256
            // v4 arm at G=12 (pack >= 0.25; older bodies send G=12 to a tile
            // that ignores a run table) behind the walk's run table, grid.z
            // over runs, each CTA re-aimed at its run - K/V staged once per
            // (kv head, 4-token tile) for all 12 q heads, HMMA for S and PV, O
            // in f32. The single-slot walk takes the same arm, so a prompt
            // attends through the same arithmetic in a wave, a chunked span or
            // alone (bench/attn_prefill_runs_q4x_gb10_bench.cu: a 3 x 1300-row
            // wave 27.0 -> 2.5 ms a layer, 2 x 512 mixed spans 13.6 -> 1.2).
            // The registration is process state in the pack: armed for this
            // one call, disarmed whatever it returned.
            Phase::PrefillRuns
                if hd == 256
                    && super::super::attn_pf16_enabled()
                    && e.pack_version() >= [0, 25, 0]
                    && e.kernels_pf_runs_available()
                    && e.has_attn_prefill_f16_paged() =>
            {
                let maxn = runs.iter().map(|r| r.len).max().unwrap_or(0);
                e.pf_runs_register(Some((&sc.d_run_offs, runs.len() as u32, maxn as u32)))?;
                let walked = e.attn_prefill_f16_paged(
                    &sc.d_qn,
                    kc,
                    vc,
                    &sc.d_sinks,
                    &mut sc.d_attn,
                    &sc.d_pos,
                    &sc.d_slots,
                    tab,
                    bps,
                    nh,
                    nkv,
                    hd,
                    kv_dim,
                    0,
                    n,
                    scale,
                    KV(),
                );
                e.pf_runs_register(None)?;
                walked?
            }
            Phase::PrefillRuns => {
                // the tile table is staged once per walk (`stage_inputs_runs`);
                // a tile that spills past its run's end is masked row by row
                // (`slots[b] == slot`), and the spilled rows are covered by their
                // own run's tiles - the kernel writes nothing for a foreign row
                e.attn_prefill_batch_paged(
                    &sc.d_qn,
                    kc,
                    vc,
                    &sc.d_sinks,
                    &mut sc.d_attn,
                    &sc.d_pos,
                    &sc.d_slots,
                    tab,
                    bps,
                    &sc.d_tile_row0,
                    &sc.d_tile_slot,
                    n_qtiles(runs),
                    nh,
                    nkv,
                    hd,
                    kv_dim,
                    0,
                    n,
                    scale,
                    KV(),
                )?
            }
            // The tensor-core prefill for a 256-wide head: the paged
            // dispatcher's v4 arm at G=12 on pack >= 0.25 (f16 or e4m3 pool,
            // K/V staged once per kv head for all 12 q heads, O in f32 - the
            // multi-run walks take the same arm, see above), P6i's WMMA tile on
            // an older body (f16 only: S and O on f16 fragments loaded straight
            // from the cache). The tiled f32 walk below stages every K/V tile
            // per (q head, 16-query tile) block - 12 q heads re-reading each kv
            // head's bytes - and dots 16 keys over 32 lanes: 2048 fresh rows
            // 21.7 ms a layer against v4's 1.9 and the WMMA tile's 2.2
            // (bench/attn_prefill_runs_q4x_gb10_bench.cu). A numerics CLASS
            // change against it (f16 Q/K/V inputs), judged by the golden;
            // `PADDOCK_Q38FN_ATTN_PF16=0` is the A/B.
            Phase::Prefill
                if hd == 256
                    && (KV() == KvDtype::Fp16 || e.pack_version() >= [0, 25, 0])
                    && super::super::attn_pf16_enabled()
                    && e.has_attn_prefill_f16_paged() =>
            {
                e.attn_prefill_f16_paged(
                    &sc.d_qn,
                    kc,
                    vc,
                    &sc.d_sinks,
                    &mut sc.d_attn,
                    &sc.d_pos,
                    &sc.d_slots,
                    tab,
                    bps,
                    nh,
                    nkv,
                    hd,
                    kv_dim,
                    0,
                    n,
                    scale,
                    KV(),
                )?
            }
            Phase::Prefill => e.attn_prefill_paged(
                &sc.d_qn,
                kc,
                vc,
                &sc.d_sinks,
                &mut sc.d_attn,
                &sc.d_pos,
                &sc.d_slots,
                tab,
                bps,
                nh,
                nkv,
                hd,
                kv_dim,
                0,
                n,
                scale,
                KV(),
            )?,
            // one query row per slot against that slot's carried cache - the same
            // entry either way; it already takes a slot vector and `n` rows
            // The parallel-score walk (slot 536) where the pack carries it. Same
            // grid and the same result class; it just stops parking seven of eight
            // warps at a barrier while one does the dot product.
            // `PADDOCK_Q38FN_ATTN_PS=0` restores the shipped walk.
            // SPLIT-KV fmha (slot 545): grid.z KV slices + a sink-seeded merge
            // pass. At c1 the un-split form is 24 CTAs on 148 SMs (39 us/layer
            // vs the rival's 9.1). Own numeric class; `PADDOCK_Q38FN_FMHA_SP=S`
            // arms it, battery judges.
            Phase::Decode | Phase::DecodeBatch
                if e.has_attn_paged_modes()
                    && super::super::attn_fmha_sp() >= 2
                    && super::super::attn_fmha_enabled()
                    && n <= 64
                    && (hd == 128 || hd == 256) =>
            {
                e.attn_decode_fmha_sp_paged(
                    &sc.d_qn,
                    kc,
                    vc,
                    &sc.d_sinks,
                    &mut sc.d_attn,
                    &mut sc.d_fmha_part,
                    &sc.d_pos,
                    Some(&sc.d_slots),
                    tab,
                    bps,
                    nh,
                    nkv,
                    hd,
                    kv_dim,
                    0,
                    n,
                    super::super::attn_fmha_sp(),
                    scale,
                    KV(),
                )?
            }
            // FMHA-style decode attention (slot 537), preferred where the pack
            // carries it: per-warp key streams with (m, l, acc) in registers, so
            // the tile walk's ~3 barriers per 16 keys disappear and shared drops
            // from 32.9 KB to 8.25 KB. head_dim 128/256 only - the register
            // layout needs (head_dim/32) % 4 == 0.
            // `PADDOCK_Q38FN_ATTN_FMHA=0` falls back to the walk below.
            Phase::Decode | Phase::DecodeBatch
                if e.has_attn_paged_modes()
                    && super::super::attn_fmha_enabled()
                    && (hd == 128 || hd == 256) =>
            {
                e.attn_decode_fmha_paged(
                    &sc.d_qn,
                    kc,
                    vc,
                    &sc.d_sinks,
                    &mut sc.d_attn,
                    &sc.d_pos,
                    Some(&sc.d_slots),
                    tab,
                    bps,
                    nh,
                    nkv,
                    hd,
                    kv_dim,
                    0,
                    n,
                    scale,
                    KV(),
                )?
            }
            Phase::Decode | Phase::DecodeBatch
                if e.has_attn_paged_modes() && super::super::attn_ps_enabled() =>
            {
                e.attn_decode_batch_ps_paged(
                    &sc.d_qn,
                    kc,
                    vc,
                    &sc.d_sinks,
                    &mut sc.d_attn,
                    &sc.d_pos,
                    Some(&sc.d_slots),
                    tab,
                    bps,
                    nh,
                    nkv,
                    hd,
                    kv_dim,
                    0,
                    n,
                    scale,
                    KV(),
                )?
            }
            Phase::Decode | Phase::DecodeBatch => e.attn_decode_batch_paged(
                &sc.d_qn,
                kc,
                vc,
                &sc.d_sinks,
                &mut sc.d_attn,
                &sc.d_pos,
                Some(&sc.d_slots),
                tab,
                bps,
                nh,
                nkv,
                hd,
                kv_dim,
                0,
                n,
                scale,
                KV(),
            )?,
        }
    }
    Ok(())
}
