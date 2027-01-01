//! The planes a walk works in: the scratch every per-row buffer of a walk of
//! up to `t` rows lives in, and the halves its blocks run over where they do.

use super::*;

impl Halves {
    pub(super) fn new(
        e: &GpuExecutor,
        c: &Qwen4ExpConfig,
        t: usize,
    ) -> Result<Self, GpuModelError> {
        let codes = if super::super::walks_in_s8(e, c) {
            Some(Codes {
                bi: e.s8_rows(t, c.hidden)?,
                wide: e.s8_rows(t, c.gdn_z_rows().max(c.attn_o_in()))?,
            })
        } else {
            None
        };
        Ok(Self {
            bi: e.alloc_f16(t * c.hidden)?,
            out: e.alloc_f16(t * c.hidden)?,
            zg: e.alloc_f16(t * c.gdn_z_rows())?,
            codes,
        })
    }
}

impl Scratch {
    pub(super) fn new(
        e: &Arc<GpuExecutor>,
        c: &Qwen4ExpConfig,
        // rows per walk: every per-row plane
        t: usize,
        // the context: only the identity block table over the KV spans it
        ctx: usize,
        slots: usize,
        // the GGUF lane's k-quant dense planes (the hc rebuild / mmq-combine
        // planes, the low-M arm's absence)
        kq_lanes: bool,
        // a Q8_0 / k-quant expert seat anywhere (trunk or MTP head): its walks
        // read int8 activations - ~15 KB per token of max_ctx (2 GB at 128k),
        // so a stub when no seat reads them
        q8_experts: bool,
        // an NVFP4 expert seat - the only seat the W4A4 pair (slot 631) reads
        nvf4_experts: bool,
    ) -> Result<Self, GpuModelError> {
        let nvf4_lane = nvf4_experts;
        // QSA planes: scores for as many rows as fit QSA_SCORE_BYTES at this
        // context's block count
        let qsa_cap = ctx.div_ceil(QSA_BLOCK).max(1);
        let qsa_k = (c.idx_budget / c.idx_compress.max(1)).max(1);
        let qsa_rb = (qsa::QSA_SCORE_BYTES / (qsa_cap * 4))
            .max(qsa::QSA_SCORE_MIN_ROWS)
            .clamp(1, t.max(1));
        let (h, hw, hc) = (c.hidden, c.hc_width(), c.hc_count);
        let kv_dim = c.n_kv_heads * c.head_dim;
        let q_dim = c.n_heads * c.head_dim;
        let vdim = c.gdn_v_heads * c.gdn_v_dim;
        let kdim = c.gdn_v_heads * c.gdn_k_dim;
        let mut lowm_refused = false;
        let d_lowm_warm: CudaSlice<f32> = {
            // slot 544 stores a full 64-row TILE, not 64 scalars: memcheck
            // flags a 4-byte write 1 past a 64-float y here, which fails
            // the whole load under compute-sanitizer. Slack, not 64.
            let mut yd: CudaSlice<f32> = e.alloc(256)?;
            // Warm up only where the arm can exist at all. Two gates, both
            // structural rather than discovered by launching:
            //   - the pack nulls slots 543/544 on every die but sm_100 (the
            //     kernel is tcgen05/TMEM), so `has_lowm` is the per-device
            //     truth - a 5060 Ti used to see "warm-up refused (801)" on
            //     every Flash-Next load for an arm it could never take;
            //   - the arm consumes `DensePlane::Dual` (the safetensors
            //     lane's bf16+f16 twin); the GGUF lane's dense planes are
            //     k-quant, so there is nothing for it to serve there.
            // A pack that has the entry and still refuses is the case worth
            // a warning: that is a real launch failure on a die the pack
            // claims to serve, and the lane goes off rather than the model.
            if !kq_lanes && e.has_lowm() {
                let w = e.f16_to_device(&vec![half::f16::from_f32(0.0); 64 * 128])?;
                let xd: CudaSlice<f32> = e.alloc(128)?;
                match e.lowm_warmup(&w, &xd, &mut yd) {
                    Ok(_) => e.synchronize()?,
                    Err(err) => {
                        lowm_refused = true;
                        tracing::warn!(
                            "qwen4exp: low-M cluster warm-up refused ({err}) - lane off"
                        );
                        eprintln!("[q4x] low-M cluster warm-up refused ({err}) - lane off");
                    }
                }
            } else {
                lowm_refused = true;
                tracing::debug!(
                    "qwen4exp: low-M cluster arm absent (pack entry {}, k-quant dense planes {}) - arm off",
                    e.has_lowm(),
                    kq_lanes
                );
            }
            yd
        };
        // a prompt walk's hc state in f16, and what its mixes then need to run
        // in one launch each
        let h16 = e.has_hc_h16() && hc::hc_h16_enabled();
        // a tensor-parallel rank keeps the passes: the chain's planes are
        // whole, and the rank's mixes meet its peers' through the wire
        let hc_room = if h16 && !kq_lanes && e.tp().is_none() {
            e.f16_hc_room(t, super::super::hc_shape(c))?
        } else {
            None
        };
        let moe_walk = if nvf4_lane && hc_room.is_some() {
            e.nvf4_moe_walk_room(t, super::super::moe_shape(c))?
        } else {
            None
        };
        let attn_walk = match &hc_room {
            Some(_) => attn_walk::room(e, c, t, slots)?,
            None => None,
        };
        let halves = match &hc_room {
            Some(_) => Some(Halves::new(e, c, t)?),
            None => None,
        };
        Ok(Self {
            d_tok: e.alloc_u32(t)?,
            d_pos: e.alloc_u32(t)?,
            d_mrope: e.alloc_u32(4 * t)?,
            d_slots: e.alloc_u32(t)?,
            d_idx_qk: e.alloc(t * (c.idx_heads + c.idx_kv_heads) * c.idx_head_dim)?,
            d_idx_q: e.alloc(t * c.idx_heads * c.idx_head_dim)?,
            d_idx_stage: e.alloc(t * c.idx_head_dim)?,
            d_idx_spos: e.alloc_u32(4 * t)?,
            d_idx_bpos: e.alloc_u32(4 * t)?,
            d_qsa_scores: e.alloc(qsa_rb * qsa_cap)?,
            d_qsa_gmax: e.alloc_u32(if e.has_qsa_gmax() {
                qsa_rb * qsa_cap.div_ceil(16)
            } else {
                1
            })?,
            d_qsa_sel: e.alloc_u32(t * qsa_k)?,
            d_qsa_cnt: e.alloc_u32(t)?,
            d_qsa_po: e.alloc(t * q_dim)?,
            d_qsa_pml: e.alloc(t * c.n_heads * 2)?,
            qsa_room: qsa_row::room(e, c)?,
            qsa_rb,
            d_x: e.alloc(t * h)?,
            d_h: e.alloc(t * hw)?,
            d_h16: h16.then(|| e.alloc_f16(t * hw)).transpose()?,
            h16: false,
            rows: Vec::new(),
            dealt: Vec::new(),
            coming: None,
            leaving: None,
            d_part: e.alloc(
                e.tp()
                    .map_or(1, |l| t.div_ceil(l.at.ranks).next_multiple_of(128) * h),
            )?,
            d_xn: e.alloc(t * hw)?,
            halves,
            out_h16: false,
            hc_room,
            hc_words: if kq_lanes
                || !super::super::dense_class_from_env().images()
                || paddock_models::dev_var_os!("PADDOCK_Q38FN_DUMP").is_some()
            {
                None
            } else {
                e.nvf4_hc_chain_words(super::super::hc_shape(c))?
            },
            // + hc: the folded inject rows land in this plane's tail at batch 1
            d_m: e.alloc(t * c.hc_lowrank + c.hc_count)?,
            d_gate: e.alloc(t * hw)?,
            d_bi: e.alloc(t * h)?,
            d_inj: e.alloc(t * hc)?,
            d_mix: e.alloc(t * h)?,
            d_qkv: e.alloc(t * c.gdn_qkv_rows())?,
            d_zg: e.alloc(t * c.gdn_z_rows())?,
            d_ab: e.alloc(t * 2 * c.gdn_v_heads)?,
            d_g: e.alloc(t * c.gdn_v_heads)?,
            d_beta: e.alloc(t * c.gdn_v_heads)?,
            d_conv: e.alloc(t * c.gdn_qkv_rows())?,
            d_dq: e.alloc(t * kdim)?,
            d_dk: e.alloc(t * kdim)?,
            d_dv: e.alloc(t * vdim)?,
            d_dattn: e.alloc(t * vdim)?,
            d_core: e.alloc(t * vdim)?,
            d_qg: e.alloc(t * c.attn_q_rows())?,
            d_q: e.alloc(t * q_dim)?,
            d_agate: e.alloc(t * q_dim)?,
            d_k: e.alloc(t * kv_dim)?,
            d_v: e.alloc(t * kv_dim)?,
            d_qn: e.alloc(t * q_dim)?,
            d_kn: e.alloc(t * kv_dim)?,
            d_attn: e.alloc(t * q_dim)?,
            d_sinks: e.alloc_no_sinks(c.n_heads)?,
            // + 1 row: the folded shared-expert gate
            // (a row's stride: the stream's whole tiles of 16)
            d_logits: e.alloc(t * (c.n_expert + 1).next_multiple_of(16))?,
            // slot 596's norms take 2 floats a (token, head), slot 604's
            // pre-pass 4 ({exp(g), beta, q norm, k norm})
            d_dnrn: e.alloc(t * c.gdn_v_heads * 4)?,
            d_gdn_blk: e.alloc(gdn_blk::scratch(e, c, t, slots))?,
            // down z-split partials: [rows<=64][ceil(k/2)][embd], or those of
            // a one-launch walk: [rows<=64][k][embd]
            d_moe_part: e.alloc(crate::gpu::MOE_BAND_ROWS * c.n_active * c.hidden)?,
            // decode-only scratch: 64 rows x heads x S<=16 x (256+2) ~ 25 MB
            d_fmha_part: e.alloc(64 * c.n_heads * 16 * (256 + 2))?,
            // slot-544 contract: the low-M kernel's first cluster launch
            // must happen on a quiet context (cluster_fork_probe law) -
            // here, at model build, before any fork or capture exists.
            d_lowm_warm,
            lowm_refused,
            d_zero_bias: e.alloc(c.n_expert)?,
            // widest split-K out_dim this model routes is the router row set
            // sized by the RUNTIME split (env can raise it above the const;
            // the 0-const sized a zero-length scratch and split-8 panicked)
            d_skp: e.alloc((c.n_expert + 1) * (sk_split().max(2) as usize))?,
            d_skc: e.alloc_u32(c.n_expert + 1)?,
            d_idx: e.alloc_u32(t * c.n_active)?,
            d_gu_cols: e.alloc_u32(2 * (1 + t * c.n_active))?,
            d_route_tk: e.alloc_u32(crate::gpu::ROUTE_FRONT_TICKETS)?,
            d_xq: e.alloc_i8(if q8_experts { t * h } else { 1 })?,
            d_xs: e.alloc(if q8_experts { t * h / 32 } else { 1 })?,
            d_ssums: e.alloc(if q8_experts {
                t * h.max(c.n_active * c.moe_ff) / 16
            } else {
                1
            })?,
            d_fq: e.alloc_i8(if q8_experts {
                t * c.n_active * c.moe_ff
            } else {
                1
            })?,
            d_fs: e.alloc(if q8_experts {
                t * c.n_active * c.moe_ff / 32
            } else {
                1
            })?,
            // moe_align CSR: max_blocks = ceil((rows + n_expert*(bm-1))/bm).
            // The block COUNT peaks at the smallest group (bm = 8), but the
            // sorted arrays carry bm entries per block and every expert's
            // padding grows with bm - so their LENGTH peaks at the largest
            // group the election picks (16, `kq_moe_group_for`). Sized at 8 x
            // 8 they were n_expert*8 entries short of a full-height 16-row
            // walk: a 4096-row walk overran them by 4096 entries, silently at
            // 128K context and as an illegal address at 262K (2026-09-24).
            d_msrow: e.alloc_u32(if q8_experts {
                moe_sorted_capacity(t * c.n_active, c.n_expert)
            } else {
                1
            })?,
            d_msslot: e.alloc_u32(if q8_experts {
                moe_sorted_capacity(t * c.n_active, c.n_expert)
            } else {
                1
            })?,
            d_mbexp: e.alloc_u32(if q8_experts {
                grp_align_blocks(t * c.n_active, c.n_expert, 8)
            } else {
                1
            })?,
            d_dpart: e.alloc(if q8_experts {
                t * c.n_active * MOE_DOWN_CHUNK
            } else {
                1
            })?,
            // W4A4 routed arm (slot 631), PREFILL widths only: the activation
            // pair and the pair's nvf4 intermediate. Sized on the nvf4 seat,
            // so a k-quant lane pays one byte each.
            d_xq4: e.alloc_i8(if nvf4_lane { t * c.hidden / 2 } else { 1 })?,
            d_xs4: e.alloc_u8(if nvf4_lane { t * c.hidden / 16 } else { 1 })?,
            xq4_ready: false,
            moe_walk,
            attn_walk,
            d_nfq: e.alloc_u8(if nvf4_lane {
                moe_nvf4::sorted_rows(t * c.n_active, c.n_expert) * (c.moe_ff / 2)
            } else {
                1
            })?,
            d_nfs: e.alloc_u8(if nvf4_lane {
                moe_nvf4::sorted_rows(t * c.n_active, c.n_expert) * (c.moe_ff / 16)
            } else {
                1
            })?,
            d_nvf4_part: e.alloc(if nvf4_lane {
                t.min(NVF4_BS_MAX_ROWS) * moe_nvf4::part_floats(c)
            } else {
                1
            })?,
            // (whatever the trunk's seats: a draft head's may be FP8)
            moe_band: if super::super::moe_band_on() {
                e.moe_band_room((h, c.moe_ff, c.n_expert, c.n_active))?
            } else {
                None
            },
            d_srow32: e.alloc_u32(if q8_experts || nvf4_lane {
                moe_nvf4::sorted_rows(t * c.n_active, c.n_expert)
            } else {
                1
            })?,
            // the W4A4 pair reads the SAME bm=32 CSR, so all THREE planes
            // follow the same condition - changing only `d_srow32` left these
            // two at length 1 on the safetensors lane while moe_align wrote
            // nb*32 and nb entries into them (the second illegal address this
            // arm produced)
            d_sslot32: e.alloc_u32(if q8_experts || nvf4_lane {
                moe_nvf4::sorted_rows(t * c.n_active, c.n_expert)
            } else {
                1
            })?,
            d_bexp32: e.alloc_u32(if q8_experts || nvf4_lane {
                grp_align_blocks(t * c.n_active, c.n_expert, 32)
            } else {
                1
            })?,
            d_sfq: e.alloc_i8(if q8_experts {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32 * c.moe_ff
            } else {
                1
            })?,
            d_sfs: e.alloc(if q8_experts {
                grp_align_blocks(t * c.n_active, c.n_expert, 32) * 32 * (c.moe_ff / 32)
            } else {
                1
            })?,
            d_emap: e.alloc_u32(if q8_experts { 2 * c.n_expert } else { 1 })?,
            d_hcaux: if kq_lanes && e.has_q4x_hc_rebuild() {
                (0..2 * c.n_layer)
                    .map(|_| e.alloc(c.hc_width() + t * c.hc_count))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                Vec::new()
            },
            d_injp: e.alloc(if kq_lanes && e.has_q4x_combine_norm_q8mmq_nsi() {
                t * c.hc_count * c.hc_count
            } else {
                1
            })?,
            d_hcq: e.alloc_u8(if kq_lanes && e.has_q4x_combine_norm_q8mmq() {
                super::super::hc_preq_bytes(c.hc_width(), t.min(super::super::HC_PREQ_MAX_ROWS))
            } else {
                1
            })?,
            d_topw: e.alloc(t * c.n_active)?,
            d_act: e.alloc(t * c.n_active * c.moe_ff)?,
            d_par: e.alloc_u32(t.max(1) * 4)?,
            d_tpar: e.alloc_u32(t.max(1) * 4)?,
            d_ids: e.alloc_u32(t.max(1))?,
            d_shg: e.alloc(t * c.shared_ff)?,
            d_shu: e.alloc(t * c.shared_ff)?,
            d_shd: e.alloc(t * h)?,
            d_shgate: e.alloc(t)?,
            d_emb: e.alloc(t * c.ple_embed)?,
            d_ple_ids: e.alloc_u32(t * c.ple_heads())?,
            d_run_off: e.alloc_u32(slots.max(1))?,
            d_run_len: e.alloc_u32(slots.max(1))?,
            d_run_slot: e.alloc_u32(slots.max(1))?,
            d_run_cont: e.alloc_u32(slots.max(1))?,
            d_run_cut_row: e.alloc_u32(3 * slots.max(1))?,
            d_run_cut_blob: e.alloc_u32(3 * slots.max(1))?,
            d_run_offs: e.alloc_u32(slots.max(1) + 1)?,
            d_tile_row0: e.alloc_u32(t / PD_APF_TQ + slots.max(1) + 1)?,
            d_tile_slot: e.alloc_u32(t / PD_APF_TQ + slots.max(1) + 1)?,
            d_pkey: e.alloc(t * hw)?,
            d_pval: e.alloc(t * h)?,
            d_gdn_ext_in: e.alloc(2 * (c.gdn_conv - 1) * c.gdn_qkv_rows())?,
            d_gdn_ext_out: e.alloc(2 * (c.gdn_conv - 1) * c.gdn_qkv_rows())?,
            d_ple_ext_in: e.alloc(2 * (c.ple_conv - 1) * PLE_DILATION * hw)?,
            d_ple_ext_out: e.alloc(2 * (c.ple_conv - 1) * PLE_DILATION * hw)?,
            d_pkn: e.alloc(t * hw)?,
            d_pqn: e.alloc(t * hw)?,
            d_pgv: e.alloc(t * hw)?,
            d_pconv: e.alloc(t * hw)?,
            // one row per SLOT: the batched tick emits a distribution per live
            // sequence. Sized by slots, not max_tokens - a 248320-wide vocab at
            // 4096 rows would be 4 GB.
            d_fin: e.alloc(slots * h)?,
            d_out: e.alloc(slots * c.vocab)?,
            d_hpart: inv::head_part(e, c.vocab, slots)?,
            d_band: e.alloc(slots * c.vocab)?,
        })
    }
}
