//! The NVFP4 release into the lane's planes: projections of one input stacked
//! into one plane, the per-head key projections turned over (a query goes
//! through them backwards), the gates of the residual state laid out by
//! column. A tensor-parallel rank reads its cut of each layer.

use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaSlice;
use half::bf16;
use paddock_models::ggml_type::GgmlType;
use paddock_models::hyv4flash::{HyV4Block, HyV4FlashConfig};
use paddock_models::safetensors::ShardedSafetensors;

use super::draft::{Drafter, LIVE};
use super::engram::Tables;
use super::forward::{HEAD_ROWS, SPLIT_ROWS, SPLITS};
use super::pictures::Tower;
use super::{Attn, Engram, Ffn, HyV4FlashGpu, Index, Layer, Moe, Scratch, kv};
use crate::gpu::{GpuExecutor, HY4_TURN_PART, HY4_WIDTH, Hy4Read, QuantTensor, mla_part};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::DensePlane;
use crate::gpu_model::qwen35::vision::VisionModel;
use crate::gpu_model::st_load::{
    MidScale, bf16_bytes, f32_tensor, nvf4_expert_stack, nvf4_moe_cal,
};

pub(super) fn bad(what: impl std::fmt::Display) -> GpuModelError {
    GpuModelError::Unsupported(format!("hy_v4_flash: {what}"))
}

/// How to seat the model.
#[derive(Clone, Debug)]
pub struct LoadOpts {
    pub max_ctx: usize,
    /// rows a pass takes
    pub rows: usize,
    /// some of the layers alone (gates); None = all of them
    pub layers: Option<Vec<usize>>,
    /// the picture tower too
    pub pictures: bool,
}

pub(super) fn bf16s(b: &[u8]) -> Vec<bf16> {
    let (pairs, _) = b.as_chunks::<2>();
    pairs
        .iter()
        .map(|c| bf16::from_bits(u16::from_le_bytes(*c)))
        .collect()
}

/// One checkpoint view and the device it goes to.
pub(super) struct Src<'a> {
    pub e: &'a GpuExecutor,
    pub st: &'a ShardedSafetensors,
}

impl Src<'_> {
    pub(super) fn norm(&self, name: &str, n: usize) -> Result<CudaSlice<bf16>, GpuModelError> {
        Ok(self
            .e
            .to_device_bf16(&bf16s(bf16_bytes(self.st, name, n)?))?)
    }

    pub(super) fn f32s(&self, name: &str, n: usize) -> Result<CudaSlice<f32>, GpuModelError> {
        Ok(self.e.to_device(&f32_tensor(self.st, name, n)?)?)
    }

    pub(super) fn plane(
        &self,
        bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<DensePlane, GpuModelError> {
        Ok(DensePlane::Bf16(QuantTensor {
            bytes: self.e.to_device_u8(bytes)?,
            ty: GgmlType::Bf16,
            dims: vec![cols, rows],
        }))
    }

    /// Projections of one `cols`-wide input, stacked: (name, rows) each.
    pub(super) fn rows(
        &self,
        parts: &[(String, usize)],
        cols: usize,
    ) -> Result<DensePlane, GpuModelError> {
        let mut cat = Vec::with_capacity(parts.iter().map(|p| p.1).sum::<usize>() * cols * 2);
        for (name, rows) in parts {
            cat.extend_from_slice(bf16_bytes(self.st, name, rows * cols)?);
        }
        self.plane(&cat, cat.len() / 2 / cols, cols)
    }

    /// Projections into one output that is their sum, their inputs side by
    /// side: (name, columns) each.
    pub(super) fn cols(
        &self,
        parts: &[(String, usize)],
        rows: usize,
    ) -> Result<DensePlane, GpuModelError> {
        let planes = parts
            .iter()
            .map(|(name, cols)| Ok((bf16_bytes(self.st, name, rows * cols)?, cols * 2)))
            .collect::<Result<Vec<_>, GpuModelError>>()?;
        let wide: usize = planes.iter().map(|p| p.1).sum();
        let mut cat = Vec::with_capacity(rows * wide);
        for r in 0..rows {
            for (b, w) in &planes {
                cat.extend_from_slice(&b[r * w..(r + 1) * w]);
            }
        }
        self.plane(&cat, rows, wide / 2)
    }

    /// A read of the state: `fold [gates][4 x width]` turned to `[gates][width][4]`.
    fn read(
        &self,
        (pfx, gates): (&str, usize),
        norm: &str,
        scales: usize,
    ) -> Result<Hy4Read, GpuModelError> {
        let w = HY4_WIDTH;
        let f = f32_tensor(self.st, &format!("{pfx}_fn"), gates * 4 * w)?;
        let mut fold = vec![0.0f32; f.len()];
        for (g, row) in f.chunks_exact(4 * w).enumerate() {
            for (s, stream) in row.chunks_exact(w).enumerate() {
                for (c, v) in stream.iter().enumerate() {
                    fold[(g * w + c) * 4 + s] = *v;
                }
            }
        }
        let mut sb = [0.0f32; 10];
        sb[..scales].copy_from_slice(&f32_tensor(self.st, &format!("{pfx}_scale"), scales)?);
        sb[2..2 + gates].copy_from_slice(&f32_tensor(self.st, &format!("{pfx}_base"), gates)?);
        Ok(Hy4Read {
            fold: self.e.to_device(&fold)?,
            gates,
            sb,
            norm: self.norm(norm, w)?,
        })
    }

    /// The attention under `p`, with a pooled index or without; `at` and `sel`
    /// as [`Attn`] has them.
    pub(super) fn attn(
        &self,
        c: &HyV4FlashConfig,
        p: &str,
        (heads, sparse): (usize, bool),
        (at, sel): (usize, usize),
    ) -> Result<Attn, GpuModelError> {
        let (w, a) = (c.hidden, &c.attn);
        let ix = format!("{p}.compressed_indexer");
        let x = &c.index;
        let mut inp = vec![
            (format!("{p}.q_a_proj.weight"), a.q_lora),
            (format!("{p}.kv_a_proj_with_mqa.weight"), a.kv_lora + a.rope),
            (format!("{p}.linear_gate.weight"), heads * a.v_dim),
        ];
        let mut qb = vec![(format!("{p}.q_b_proj.weight"), heads * a.qk_dim())];
        if sparse {
            inp.push((format!("{ix}.token_key_projection.weight"), x.dim));
            inp.push((format!("{ix}.head_weight_projection.weight"), x.n_heads));
            qb.push((format!("{ix}.query_projection.weight"), x.n_heads * x.dim));
        }
        // a head's rows: its plain key, then its value
        let kv = bf16s(bf16_bytes(
            self.st,
            &format!("{p}.kv_b_proj.weight"),
            heads * a.kv_b_rows() * a.kv_lora,
        )?);
        let mut k = vec![bf16::ZERO; heads * a.kv_lora * a.nope];
        let mut v = Vec::with_capacity(heads * a.v_dim * a.kv_lora);
        for (h, rows) in kv.chunks_exact(a.kv_b_rows() * a.kv_lora).enumerate() {
            let (key, value) = rows.split_at(a.nope * a.kv_lora);
            let to = &mut k[h * a.kv_lora * a.nope..][..a.kv_lora * a.nope];
            for (n, row) in key.chunks_exact(a.kv_lora).enumerate() {
                for (d, x) in row.iter().enumerate() {
                    to[d * a.nope + n] = *x;
                }
            }
            v.extend_from_slice(value);
        }
        let index = if sparse {
            let d = x.dim;
            Some(Index {
                token_norm: self.norm(&format!("{ix}.token_key_norm.weight"), d)?,
                value: self.f32s(&format!("{ix}.key_value_projection.weight"), d * d)?,
                gate: self.f32s(&format!("{ix}.key_gate_projection.weight"), d * d)?,
                ape: self.f32s(&format!("{ix}.intra_group_ape"), x.ratio * d)?,
                key_norm: self.f32s(&format!("{ix}.key_norm.weight"), d)?,
            })
        } else {
            None
        };
        Ok(Attn {
            inp: self.rows(&inp, w)?,
            q_norm: self.norm(&format!("{p}.q_a_layernorm.weight"), a.q_lora)?,
            c_norm: self.norm(&format!("{p}.kv_a_layernorm.weight"), a.kv_lora)?,
            qb: self.rows(&qb, a.q_lora)?,
            k: self.e.to_device_bf16(&k)?,
            v: self.e.to_device_bf16(&v)?,
            sink: self.f32s(&format!("{p}.learnable_sink_param"), heads)?,
            out: self.cols(&[(format!("{p}.o_proj.weight"), heads * a.v_dim)], w)?,
            post: self.norm(&format!("{p}.post_proj_norm.weight"), w)?,
            index,
            heads,
            at,
            sel,
        })
    }

    fn ffn(&self, c: &HyV4FlashConfig, il: usize) -> Result<(Ffn, CudaSlice<bf16>), GpuModelError> {
        let w = c.hidden;
        let p = format!("model.layers.{il}.mlp");
        let name = |n: &str| format!("{p}.{n}.weight");
        if c.dense[il] {
            let gu = [(name("gate_proj"), c.ffn), (name("up_proj"), c.ffn)];
            let ffn = Ffn::Dense(Box::new((
                self.rows(&gu, w)?,
                self.cols(&[(name("down_proj"), c.ffn)], w)?,
            )));
            return Ok((ffn, self.norm(&name("post_fc2_norm"), w)?));
        }
        let (ne, ff, sf, lat) = (c.n_expert, c.moe_ff, c.shared_ff, c.latent);
        let inp = [
            (name("gate"), ne),
            (name("shared_experts.gate_proj"), sf),
            (name("shared_experts.up_proj"), sf),
            (name("routed_expert_down_proj"), lat),
        ];
        let out = [
            (name("routed_expert_up_proj"), lat),
            (name("shared_experts.down_proj"), sf),
        ];
        let expert = |role: &str, rows, cols| {
            nvf4_expert_stack(
                self.e,
                self.st,
                |x| format!("{p}.experts.{x}.{role}"),
                ne,
                rows,
                cols,
            )
        };
        let cal = nvf4_moe_cal(
            self.e,
            self.st,
            |x| format!("{p}.experts.{x}"),
            ne,
            MidScale::Layer,
        )?;
        let moe = Moe {
            inp: self.rows(&inp, w)?,
            bias: self.f32s(&format!("{p}.gate.e_score_correction_bias"), ne)?,
            gate: expert("gate_proj", ff, lat)?,
            up: expert("up_proj", ff, lat)?,
            down: expert("down_proj", lat, ff)?,
            cal: cal.ok_or_else(|| bad(format!("{p}: experts without input scales")))?,
            out: self.cols(&out, w)?,
        };
        Ok((
            Ffn::Moe(Box::new(moe)),
            self.norm(&name("combine_output_norm"), w)?,
        ))
    }

    fn engram(&self, c: &HyV4FlashConfig, il: usize) -> Result<Option<Engram>, GpuModelError> {
        let g = &c.engram;
        let Some(at) = g.layers.iter().position(|&l| l == il) else {
            return Ok(None);
        };
        // `dealt_turn` counts on a sublayer's sums ahead of an Engram
        if il == 0 {
            return Err(bad("an Engram in the first layer"));
        }
        let w = c.hidden;
        let p = format!("model.layers.{il}.engram_layer");
        let f = |n: String| f32_tensor(self.st, &format!("{p}.{n}"), w);
        let mut kv = vec![(format!("{p}.value_proj.weight"), w)];
        // a column's constants, four to a row: value bias and scale; key
        // biases; key norm x query norm; the streams' own scales
        let mut cols = vec![0.0f32; 16 * w];
        let mut put = |k: usize, v: Vec<f32>| {
            v.iter()
                .enumerate()
                .for_each(|(i, v)| cols[16 * i + k] = *v)
        };
        put(0, f("value_proj.bias".into())?);
        put(1, f("unified_pre_gamma".into())?);
        for s in 0..c.streams {
            kv.push((format!("{p}.key_projs.{s}.weight"), w));
            put(4 + s, f(format!("key_projs.{s}.bias"))?);
            let (nk, nq) = (
                f(format!("norm_key.{s}.weight"))?,
                f(format!("norm_query.{s}.weight"))?,
            );
            put(8 + s, nk.iter().zip(&nq).map(|(k, q)| k * q).collect());
            put(12 + s, f(format!("unified_per_hc_scales.{s}"))?);
        }
        let mut norm = Vec::with_capacity(g.cols() * g.dim);
        for h in 0..g.cols() {
            let n = format!("{p}.lookup_per_head_norms.{h}.weight");
            norm.extend(bf16s(bf16_bytes(self.st, &n, g.dim)?));
        }
        Ok(Some(Engram {
            at,
            norm: self.e.to_device_bf16(&norm)?,
            kv: self.rows(&kv, g.cols() * g.dim)?,
            cols: self.e.to_device(&cols)?,
        }))
    }
}

/// `theta ^ (-2 j / d)` for the `d / 2` pairs of the rotary part.
fn frequencies(theta: f32, d: usize) -> Vec<f32> {
    (0..d / 2)
        .map(|j| f64::from(theta).powf(-2.0 * j as f64 / d as f64) as f32)
        .collect()
}

/// What the kernels are written for; another size is another model.
fn check(c: &HyV4FlashConfig) -> Result<(), GpuModelError> {
    let (a, x, g) = (&c.attn, &c.index, &c.engram);
    let fits = c.hidden == HY4_WIDTH
        && c.streams == 4
        && (a.kv_lora, a.nope, a.rope, a.v_dim) == (512, 192, 64, 256)
        && (x.n_heads, x.dim, x.ratio) == (16, 128, 4)
        && (g.cols(), g.dim) == (16, 96)
        && c.mrope == [12, 10, 10]
        && c.heads_sparse.is_multiple_of(16)
        && c.heads_window.is_multiple_of(16)
        && c.latent.is_multiple_of(256)
        && c.n_expert_used <= 16
        && c.moe_ff.is_multiple_of(128);
    if fits {
        Ok(())
    } else {
        Err(bad("a shape its kernels are not written for"))
    }
}

/// Rows of `[rows][n]` picks the experts' blocks take, padding included.
pub(super) fn blocks(pairs: usize, n_expert: usize, bm: usize) -> usize {
    (pairs + n_expert * (bm - 1)).div_ceil(bm).min(pairs)
}

fn scratch(
    e: &GpuExecutor,
    c: &HyV4FlashConfig,
    rows: usize,
    sels: usize,
) -> Result<Scratch, GpuModelError> {
    let (w, a, x) = (c.hidden, &c.attn, &c.index);
    let heads = c.heads_sparse.max(c.heads_window);
    let most = if c.dense.contains(&true) { c.ffn } else { 0 };
    let index_in = x.dim + x.n_heads;
    let pa = (a.q_lora + a.kv_lora + a.rope + heads * a.v_dim + index_in)
        .max(2 * most)
        .max(c.n_expert + 2 * c.shared_ff + c.latent);
    let pb = heads * a.qk_dim() + x.n_heads * x.dim;
    let mid = (heads * a.v_dim).max(most).max(c.latent + c.shared_ff);
    let pairs = rows * c.n_expert_used;
    let sorted = [32, 64]
        .map(|bm| blocks(pairs, c.n_expert, bm) * bm)
        .into_iter()
        .max()
        .unwrap_or(0);
    let g = &c.engram;
    let split = SPLIT_ROWS.min(rows);
    let ranks = e.tp().map(|l| l.at.ranks);
    Ok(Scratch {
        rows,
        ids: e.alloc_u32(rows)?,
        row_sp: e.alloc_u32(rows)?,
        pos3: e.alloc_u32(rows * 3)?,
        run_of: e.alloc_u32(rows)?,
        run_len: e.alloc_u32(rows)?,
        every: e.to_device_u32(&(0..rows as u32).collect::<Vec<_>>())?,
        near: e.alloc_u32(rows)?,
        far: e.alloc_u32(rows)?,
        far_sp: e.alloc_u32(rows)?,
        h: e.alloc(rows * 4 * w)?,
        gates: e.alloc(rows * 4)?,
        turn: e.alloc(split * HY4_TURN_PART)?,
        x: e.stream_alloc_bf16(rows * w)?,
        y: e.alloc(rows * w)?,
        sums: ranks.map(|r| e.alloc(rows.div_ceil(r) * w)).transpose()?,
        pa: e.alloc(rows * pa)?,
        qc: e.stream_alloc_bf16(rows * a.q_lora)?,
        pb: e.alloc(rows * pb)?,
        q: e.stream_alloc_bf16(rows * heads * (a.kv_lora + a.rope))?,
        lat: e.stream_alloc_bf16(rows * heads * a.kv_lora)?,
        mid: e.stream_alloc_bf16(rows * mid)?,
        part: e.alloc(mla_part(split, heads, SPLITS))?,
        scores: None,
        sel: e.alloc_i32(sels * rows * (x.groups - 1))?,
        count: e.alloc_u32(rows)?,
        eids: e.alloc_u32(pairs)?,
        ewts: e.alloc(pairs)?,
        xq: e.alloc_i8(rows * c.latent / 2)?,
        xs: e.alloc_u8(rows * c.latent / 16)?,
        srow: e.alloc_u32(sorted)?,
        sslot: e.alloc_u32(sorted)?,
        bexp: e.alloc_u32(blocks(pairs, c.n_expert, 32))?,
        fq: e.alloc_u8(sorted * c.moe_ff / 2)?,
        fs: e.alloc_u8(sorted * c.moe_ff / 16)?,
        epart: e.alloc(pairs * c.latent)?,
        eg_at: e.alloc_u32(rows)?,
        eg_raw: e.stream_alloc_bf16(rows * g.cols() * g.dim)?,
        eg_in: e.alloc(rows * g.cols() * g.dim)?,
        eg_in16: e.stream_alloc_bf16(rows * g.cols() * g.dim)?,
        eg_kv: e.alloc(rows * 5 * w)?,
        head_x: e.stream_alloc_bf16(HEAD_ROWS * w)?,
        head_part: None,
        logits: e.alloc(HEAD_ROWS * c.vocab)?,
        picks: e.alloc_u32(HEAD_ROWS)?,
        d_par: e.alloc_u32(HEAD_ROWS * 4)?,
        d_tpar: e.alloc_u32(HEAD_ROWS * 4)?,
    })
}

/// What one of `ranks` cards will hold of the layers `held` and the rest of
/// the checkpoint `wanted`: its share of everything but the Engram tables,
/// which stay in the machine's memory, and the picture tower whole. The planes
/// are padded and some are on every card, 2.5% measured on two.
fn card_bytes(
    st: &ShardedSafetensors,
    held: &[usize],
    ranks: usize,
    wanted: impl Fn(&str) -> bool,
) -> u64 {
    let layer = |n: &str| -> Option<usize> {
        let n = n.strip_prefix("model.layers.")?;
        n.split('.').next()?.parse().ok()
    };
    let (mut shared, mut whole) = (0, 0);
    for n in st.names() {
        if ["lookup_table", "multi_head_embedding.embedding.weight"]
            .iter()
            .any(|t| n.ends_with(t))
            || layer(n).is_some_and(|l| !held.contains(&l))
            || !wanted(n)
        {
            continue;
        }
        let bytes = st.bytes(n).map_or(0, |(_, b)| b.len() as u64);
        *(if n.starts_with("vit.") {
            &mut whole
        } else {
            &mut shared
        }) += bytes;
    }
    (shared / ranks as u64 + whole) / 1000 * 1025
}

impl HyV4FlashGpu {
    /// Load the release at `dir`, or on a rank of a tensor-parallel group its
    /// part, with one slot seated.
    pub fn load(e: Arc<GpuExecutor>, dir: &Path, o: &LoadOpts) -> Result<Self, GpuModelError> {
        let whole = HyV4FlashConfig::read(dir).map_err(|x| bad(x.to_string()))?;
        check(&whole)?;
        if !(e.has_mla() && e.has_hy4() && e.has_column_ops() && e.has_bf16_gemm_inv16())
            || !e.has_nvf4_moe_gu_swiglu_lim()
        {
            return Err(bad("this kernel pack or card does not run it"));
        }
        let c = match e.tp() {
            Some(l) => whole.for_rank(l.at).map_err(|x| bad(x.to_string()))?,
            None => whole,
        };
        check(&c)?;
        let max_ctx = o.max_ctx.min(c.max_ctx);
        let st = ShardedSafetensors::open_dir(dir).map_err(|x| bad(x.to_string()))?;
        let before = e.process_mem_used().unwrap_or(0);
        let held: Vec<usize> = match &o.layers {
            Some(l) => l.clone(),
            None => (0..c.n_layer).collect(),
        };
        // the drafter comes with the layers it follows
        let drafts = c.draft.as_ref().filter(|d| {
            e.has_hy4_draft()
                && d.taps.iter().all(|t| held.contains(t))
                && std::env::var_os("PADDOCK_NO_SPEC").is_none()
        });
        let taps: &[usize] = drafts.map_or(&[], |d| &d.taps);
        let need = card_bytes(&st, &held, e.tp().map_or(1, |l| l.at.ranks), |n| {
            (o.pictures || !n.starts_with("vit.")) && (drafts.is_some() || !n.contains("dfly"))
        });
        e.vram_load_gate(need, "hy_v4_flash").map_err(|m| {
            bad(match e.tp() {
                Some(_) => m,
                None => format!("{m} Two cards hold it together: gpu = \"0,1\"."),
            })
        })?;
        // rounds pay at every width it drafts for, so the service may plan
        // them that wide
        const WIDE: &str = "PADDOCK_QWEN35_SPEC_PLANS_LIVE_MAX";
        if drafts.is_some() && std::env::var_os(WIDE).is_none() {
            crate::envset::set_env(WIDE, &LIVE.to_string());
        }
        let mut layers = Vec::with_capacity(held.len());
        let mut seen = [0usize; 2];
        for &il in &held {
            let view = st
                .cut_view(&format!("model.layers.{il}."), |n| c.tp_cut(n))
                .map_err(|x| bad(x.to_string()))?;
            let s = Src { e: &e, st: &view };
            let at = &mut seen[(c.blocks[il] == HyV4Block::Window) as usize];
            let p = format!("model.layers.{il}");
            let (ffn, ffn_post) = s.ffn(&c, il)?;
            layers.push(Layer {
                il,
                engram: s.engram(&c, il)?,
                attn_in: s.read(
                    (&format!("{p}.hc_attn_layer.hc_pre.hc"), 8),
                    &format!("{p}.input_layernorm.weight"),
                    2,
                )?,
                attn: {
                    let sparse = c.blocks[il] == HyV4Block::Sparse;
                    let sel = taps.iter().position(|&t| t == il).unwrap_or(taps.len());
                    let p = format!("{p}.self_attn");
                    s.attn(&c, &p, (c.heads(il), sparse), (*at, sel))?
                },
                ffn_in: s.read(
                    (&format!("{p}.hc_mlp_layer.hc_pre.hc"), 8),
                    &format!("{p}.post_attention_layernorm.weight"),
                    2,
                )?,
                ffn,
                ffn_post,
            });
            *at += 1;
        }
        let s = Src { e: &e, st: &st };
        let exit = s.read(("model.hc_head.hc_head", 4), "model.norm.weight", 1)?;
        let embed = QuantTensor {
            bytes: e.to_device_u8(bf16_bytes(
                &st,
                "model.embed_tokens.weight",
                c.vocab * c.hidden,
            )?)?,
            ty: GgmlType::Bf16,
            dims: vec![c.hidden, c.vocab],
        };
        // a rank holds, and computes, its share of the vocabulary's rows:
        // whole 64-row tiles, the last rank what is left
        let (rank, ranks) = e.tp().map_or((0, 1), |l| (l.at.rank, l.at.ranks));
        let tile = (c.vocab / ranks).next_multiple_of(64);
        let at_row = |r: usize| (r * tile).min(c.vocab);
        let head_widths: Vec<u32> = (0..ranks)
            .map(|r| (at_row(r + 1) - at_row(r)) as u32)
            .collect();
        let row = c.hidden * 2;
        let head = s.plane(
            &bf16_bytes(&st, "lm_head.weight", c.vocab * c.hidden)?
                [at_row(rank) * row..at_row(rank + 1) * row],
            at_row(rank + 1) - at_row(rank),
            c.hidden,
        )?;
        let draft = drafts
            .map(|d| {
                let sparse = |il: &&usize| c.blocks[**il] == HyV4Block::Sparse;
                let place = |t: &usize| held.iter().filter(sparse).position(|il| il == t);
                let at: Option<Vec<usize>> = d.taps.iter().map(place).collect();
                let at = at.ok_or_else(|| bad("a drafter that follows a window layer"))?;
                Drafter::load(&e, &st, (&c, d), &at, at_row(rank)..at_row(rank + 1))
            })
            .transpose()?;
        let inv = [
            e.to_device(&frequencies(c.theta_sparse, c.attn.rope))?,
            e.to_device(&frequencies(c.theta_window, c.attn.rope))?,
        ];
        // whole on every rank: a picture's rows are the same on all of them
        let tower = if o.pictures {
            let vm = VisionModel::load_hy(e.clone(), &st, dir)?;
            Some(Tower::new(vm, c.hidden))
        } else {
            None
        };
        let tables = Tables::open(st, &c)?;
        e.synchronize()?;
        tables.release_the_rest();
        tables.warm(&c.engram.layers, (rank, ranks));
        let weights_bytes = e.process_mem_used().unwrap_or(0).saturating_sub(before);

        let mut scratch = scratch(&e, &c, o.rows, taps.len() + 1)?;
        if ranks > 1 {
            scratch.head_part = Some(e.alloc(HEAD_ROWS * head_widths[rank] as usize)?);
        }
        let pages = (kv::pages(max_ctx), kv::window_pages(1, c.window, o.rows, 0));
        let kv = kv::Kv::alloc(&e, &c, &held, 1, max_ctx, pages)?;
        Ok(Self {
            exec: e,
            cfg: c,
            embed,
            layers,
            exit,
            head,
            head_widths,
            inv,
            tables,
            kv,
            prefix: None,
            draft,
            tower,
            scratch,
            stop: Default::default(),
            queue: Vec::new(),
            max_ctx,
            weights_bytes,
        })
    }
}
