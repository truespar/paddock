//! Hy4.1-flash (`hy_v4_flash`) checkpoint config.
//!
//! Tencent, 2026-12-22: 42 layers of gated MLA - every fourth sparse over a
//! pooled index, the rest a 512-token sliding window - with experts in a
//! latent space, a residual state of four streams, and at four layers an
//! Engram: rows of a 10-million-bucket table picked by hashing the last two
//! and three tokens. Safetensors only.
//!
//! The Engram layer numbers in the config count from one; the tensors, and
//! every index here, count from zero.

use std::ops::Range;
use std::path::Path;

use crate::numpy_rng::NumpyRng;
use crate::safetensors::StError;
use crate::tp::{Cut, TpRank};

/// What a layer's attention sees.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HyV4Block {
    /// what the pooled index picks, and the open group
    Sparse,
    /// the last `window` tokens
    Window,
}

/// The parts of a head that both kinds of layer share.
#[derive(Clone, Debug, PartialEq)]
pub struct HyV4Attn {
    pub q_lora: usize,
    pub kv_lora: usize,
    /// a query's (and key's) plain part, then its rotary part
    pub nope: usize,
    pub rope: usize,
    pub v_dim: usize,
}

impl HyV4Attn {
    pub fn qk_dim(&self) -> usize {
        self.nope + self.rope
    }
    /// `kv_b_proj` rows of one head: its plain key, then its value
    pub fn kv_b_rows(&self) -> usize {
        self.nope + self.v_dim
    }
}

/// The pooled index of a sparse layer.
#[derive(Clone, Debug, PartialEq)]
pub struct HyV4Index {
    pub n_heads: usize,
    pub dim: usize,
    /// tokens a group
    pub ratio: usize,
    /// groups a token sees, the open one included
    pub groups: usize,
}

/// The Engram layers' tables and how a token finds its rows.
#[derive(Clone, Debug, PartialEq)]
pub struct HyV4Engram {
    /// decoder layers that hold one, from zero
    pub layers: Vec<usize>,
    /// the longest n-gram hashed; the shortest is 2
    pub ngram: usize,
    pub heads: usize,
    /// values a row
    pub dim: usize,
    pub pad: u32,
    seed: u64,
    /// rows of each head's table, `[layer][(ngram - 1) * heads]`, shortest
    /// n-gram first
    pub primes: Vec<Vec<u32>>,
}

impl HyV4Engram {
    /// rows a token reads in one layer
    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }
    /// rows of layer `i`'s whole table
    pub fn rows(&self, i: usize) -> usize {
        self.primes[i].iter().map(|&p| p as usize).sum()
    }
}

/// The built-in block drafter (DFly2.1).
#[derive(Clone, Debug, PartialEq)]
pub struct HyV4Draft {
    pub n_layer: usize,
    /// tokens a block, the anchor included
    pub block: usize,
    pub ffn: usize,
    pub mask_token: u32,
    pub eps: f32,
    /// target layers whose picks and key/value cache each draft layer reads
    pub taps: Vec<usize>,
    /// the correction head: its inner width and rank
    pub corr_ff: usize,
    pub corr_rank: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HyV4FlashConfig {
    pub hidden: usize,
    pub n_layer: usize,
    pub vocab: usize,
    pub max_ctx: usize,
    pub eps: f32,
    pub blocks: Vec<HyV4Block>,
    pub heads_sparse: usize,
    pub heads_window: usize,
    pub window: usize,
    pub attn: HyV4Attn,
    pub theta_sparse: f32,
    pub theta_window: f32,
    /// rotary pairs that take the time / height / width position, interleaved
    pub mrope: [usize; 3],
    pub index: HyV4Index,
    /// layers with a plain feed-forward (the rest hold experts)
    pub dense: Vec<bool>,
    pub ffn: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub moe_ff: usize,
    pub shared_ff: usize,
    /// the width experts read and write
    pub latent: usize,
    pub moe_scale: f32,
    /// the routed experts' SwiGLU clamp
    pub swiglu_limit: f32,
    pub streams: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub engram: HyV4Engram,
    pub draft: Option<HyV4Draft>,
    pub bos: u32,
    pub eos: u32,
    pub image_token: u32,
    pub video_token: u32,
    /// set on one rank's config: which rank, and the whole model's
    pub tp: Option<Box<(TpRank, HyV4FlashConfig)>>,
}

fn bad(why: impl std::fmt::Display) -> StError {
    StError::Header(format!("hy_v4_flash: {why}"))
}

/// Typed reads of one config object.
struct Fields<'a>(&'a serde_json::Value);

impl Fields<'_> {
    fn get(&self, k: &str) -> Result<&serde_json::Value, StError> {
        self.0.get(k).ok_or_else(|| bad(format!("missing {k}")))
    }
    fn n(&self, k: &str) -> Result<usize, StError> {
        self.get(k)?
            .as_u64()
            .map(|x| x as usize)
            .ok_or_else(|| bad(format!("{k} is not a count")))
    }
    fn id(&self, k: &str) -> Result<u32, StError> {
        Ok(self.n(k)? as u32)
    }
    fn f(&self, k: &str) -> Result<f32, StError> {
        self.get(k)?
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| bad(format!("{k} is not a number")))
    }
    fn list(&self, k: &str) -> Result<&Vec<serde_json::Value>, StError> {
        self.get(k)?
            .as_array()
            .ok_or_else(|| bad(format!("{k} is not a list")))
    }
    fn ns(&self, k: &str) -> Result<Vec<usize>, StError> {
        self.list(k)?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| bad(format!("{k} holds something that is not a count")))
    }
    /// The graph has one form of each of these; another value is another model.
    fn must(&self, wants: &[(&str, serde_json::Value)]) -> Result<(), StError> {
        for (k, want) in wants {
            let is = self.get(k)?;
            if is != want {
                return Err(bad(format!("{k} is {is}, this engine reads {want}")));
            }
        }
        Ok(())
    }
}

impl HyV4FlashConfig {
    pub fn read(dir: &Path) -> Result<Self, StError> {
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?).map_err(bad)?;
        Self::from_json(&v)
    }

    fn from_json(v: &serde_json::Value) -> Result<Self, StError> {
        use serde_json::json;
        let top = Fields(v);
        top.must(&[("model_type", json!("hy_v4_flash"))])?;
        let t = Fields(top.get("text_config")?);
        t.must(&[
            ("use_mla", json!(true)),
            ("gated_mla", json!(true)),
            ("gating_type", json!("elementwise")),
            ("learnable_sink", json!(true)),
            ("qk_norm", json!(true)),
            ("full_nope", json!(false)),
            ("gate_groups", json!(1)),
            ("o_groups", json!(1)),
            ("sandwich_norm", json!(true)),
            ("dsa_skip_attn_post_norm", json!(false)),
            ("enable_ihc", json!(true)),
            ("use_compressed_indexer", json!(true)),
            ("compressed_indexer_key_pooling", json!("gated")),
            ("compressed_indexer_skip_fine_select", json!(true)),
            ("compressed_indexer_reuse_fine_indexer", json!(false)),
            ("moe_router_use_sigmoid", json!(true)),
            ("moe_router_enable_expert_bias", json!(true)),
            ("norm_topk_prob", json!(true)),
            ("n_group", json!(1)),
            ("hidden_act", json!("silu")),
            ("attention_bias", json!(false)),
            ("tie_word_embeddings", json!(false)),
            ("engram_fp8_embedding", json!(false)),
            ("engram_isolate_fffd_namespace", json!(false)),
        ])?;

        let n_layer = t.n("num_hidden_layers")?;
        let kinds = |k: &str| -> Result<Vec<&str>, StError> {
            let l = t.list(k)?;
            if l.len() != n_layer {
                return Err(bad(format!("{k}: {} for {n_layer} layers", l.len())));
            }
            Ok(l.iter().map(|x| x.as_str().unwrap_or("")).collect())
        };
        let blocks = kinds("layer_types")?
            .into_iter()
            .map(|k| match k {
                "sliding_attention" => Ok(HyV4Block::Window),
                "deepseek_sparse_attention" | "indexed_attention" | "sparse_attention" => {
                    Ok(HyV4Block::Sparse)
                }
                k => Err(bad(format!("unknown layer type {k:?}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let dense = kinds("mlp_layer_types")?
            .into_iter()
            .map(|k| match k {
                "dense" => Ok(true),
                "sparse" => Ok(false),
                k => Err(bad(format!("unknown feed-forward type {k:?}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(k) = kinds("indexer_types")?.into_iter().find(|k| *k != "full") {
            return Err(bad(format!("unknown indexer type {k:?}")));
        }

        let attn = HyV4Attn {
            q_lora: t.n("q_lora_rank")?,
            kv_lora: t.n("kv_lora_rank")?,
            nope: t.n("qk_nope_head_dim")?,
            rope: t.n("qk_rope_head_dim")?,
            v_dim: t.n("v_head_dim")?,
        };
        t.must(&[
            ("swa_qk_nope_head_dim", json!(attn.nope)),
            ("swa_qk_rope_head_dim", json!(attn.rope)),
            ("swa_v_head_dim", json!(attn.v_dim)),
        ])?;

        let ropes = Fields(t.get("rope_parameters")?);
        let rope = |k: &str| -> Result<(f32, Vec<usize>), StError> {
            let r = Fields(ropes.get(k)?);
            r.must(&[
                ("rope_type", json!("default")),
                ("mrope_interleaved", json!(true)),
            ])?;
            Ok((r.f("rope_theta")?, r.ns("mrope_section")?))
        };
        let (theta_sparse, sections) = rope("deepseek_sparse_attention")?;
        let (theta_window, same) = rope("sliding_attention")?;
        let mrope: [usize; 3] = sections
            .clone()
            .try_into()
            .map_err(|_| bad("mrope_section is not three counts"))?;
        if same != sections || 2 * mrope.iter().sum::<usize>() != attn.rope {
            return Err(bad("mrope_section does not cover the rotary part"));
        }

        let index = HyV4Index {
            n_heads: t.n("compressed_indexer_num_attention_heads")?,
            dim: t.n("compressed_indexer_head_dim")?,
            ratio: t.n("compressed_indexer_compress_ratio")?,
            groups: t.n("compressed_indexer_group_topk")?,
        };
        if index.groups < 2 || index.ratio < 2 {
            return Err(bad("an indexer of fewer than two groups or tokens"));
        }

        let moe_ff = t.n("moe_intermediate_size")?;
        let c = Self {
            hidden: t.n("hidden_size")?,
            n_layer,
            vocab: t.n("vocab_size")?,
            max_ctx: t.n("max_position_embeddings")?,
            eps: t.f("rms_norm_eps")?,
            blocks,
            heads_sparse: t.n("num_attention_heads")?,
            heads_window: t.n("swa_num_attention_heads")?,
            window: t.n("sliding_window")?,
            attn,
            theta_sparse,
            theta_window,
            mrope,
            index,
            dense,
            ffn: t.n("intermediate_size")?,
            n_expert: t.n("n_routed_experts")?,
            n_expert_used: t.n("num_experts_per_tok")?,
            moe_ff,
            shared_ff: moe_ff * t.n("n_shared_experts")?,
            latent: t.n("routed_expert_hidden_size")?,
            moe_scale: t.f("routed_scaling_factor")?,
            swiglu_limit: t.f("swiglu_limit")?,
            streams: t.n("hc_mult")?,
            hc_eps: t.f("hc_eps")?,
            hc_magnitude: t.f("hc_magnitude")?,
            engram: Self::read_engram(&t, n_layer)?,
            draft: Self::read_draft(&top, n_layer)?,
            bos: t.id("bos_token_id")?,
            eos: t.id("eos_token_id")?,
            image_token: top.id("image_token_id")?,
            video_token: top.id("video_token_id")?,
            tp: None,
        };
        if c.n_expert_used == 0 || c.n_expert_used > c.n_expert || c.window == 0 {
            return Err(bad("no experts a token, or no window"));
        }
        Ok(c)
    }

    fn read_engram(t: &Fields, n_layer: usize) -> Result<HyV4Engram, StError> {
        let ids = t.ns("engram_layer_ids")?;
        let (ngram, heads) = (
            t.n("engram_max_ngram_size")?,
            t.n("engram_n_head_per_ngram")?,
        );
        let wide = t.n("engram_n_embed_per_ngram")?;
        if ngram < 2 || heads == 0 || !wide.is_multiple_of(heads) {
            return Err(bad(format!(
                "an Engram of {heads} heads over {wide} values, n-grams up to {ngram}"
            )));
        }
        let sizes = Fields(t.get("engram_layer_head_vocab_sizes")?);
        let mut primes = Vec::new();
        for id in &ids {
            if !(1..=n_layer).contains(id) {
                return Err(bad(format!("Engram layer {id} of {n_layer}")));
            }
            let orders = sizes.list(&id.to_string())?;
            let flat: Option<Vec<u32>> = orders
                .iter()
                .flat_map(|o| o.as_array().into_iter().flatten())
                .map(|p| p.as_u64().and_then(|p| u32::try_from(p).ok()))
                .collect();
            let flat = flat.filter(|f| {
                orders.len() == ngram - 1
                    && f.len() == (ngram - 1) * heads
                    && f.iter().all(|&p| p > 0)
                    && f.iter().map(|&p| u64::from(p)).sum::<u64>() <= i32::MAX as u64
            });
            primes.push(flat.ok_or_else(|| bad(format!("Engram layer {id}: its table sizes")))?);
        }
        Ok(HyV4Engram {
            layers: ids.iter().map(|id| id - 1).collect(),
            ngram,
            heads,
            dim: wide / heads,
            pad: t.id("engram_pad_id")?,
            seed: t.n("engram_seed")? as u64,
            primes,
        })
    }

    fn read_draft(top: &Fields, n_layer: usize) -> Result<Option<HyV4Draft>, StError> {
        use serde_json::json;
        if top.0.get("dfly_num_hidden_layers").is_none() {
            return Ok(None);
        }
        let n = top.n("dfly_num_hidden_layers")?;
        top.must(&[
            ("dfly_attn_causal", json!(true)),
            ("dfly_attn_post_proj_norm", json!(true)),
            ("dfly_enable_logit_correction", json!(true)),
            ("dfly_enable_hidden_correction", json!(false)),
            ("dfly_enable_ihc", json!(false)),
            ("dfly_has_own_lm_head", json!(false)),
            ("dfly_mlp_type", json!("dense")),
            ("dfly_mtp_fusion", json!("fuse012")),
            ("dfly_sample_from_anchor", json!(true)),
        ])?;
        let taps = top.ns("dfly_target_kv_layers")?;
        if taps.len() != n || taps.iter().any(|&l| l >= n_layer) {
            return Err(bad("dfly_target_kv_layers does not name a layer each"));
        }
        top.must(&[("dfly_target_index_layer", json!(taps))])?;
        Ok(Some(HyV4Draft {
            n_layer: n,
            block: top.n("dfly_block_size")?,
            ffn: top.n("dfly_intermediate_size")?,
            mask_token: top.id("dfly_mask_token_id")?,
            eps: top.f("dfly_rms_norm_eps")?,
            taps,
            corr_ff: top.n("dfly_logit_correction_intermediate_size")?,
            corr_rank: top.n("dfly_logit_correction_rank")?,
        }))
    }

    /// Layer `il`'s attention heads (a rank's config: its own).
    pub fn heads(&self, il: usize) -> usize {
        match self.blocks[il] {
            HyV4Block::Sparse => self.heads_sparse,
            HyV4Block::Window => self.heads_window,
        }
    }

    /// The model one tensor-parallel rank serves: its share of every layer's
    /// heads and of every feed-forward's inner width, each expert cut in two
    /// like the rest. What is cached or decided for a token - the latent, the
    /// index, the router - is whole on every rank, so all pick alike.
    pub fn for_rank(&self, tp: TpRank) -> Result<Self, StError> {
        if self.tp.is_some() {
            return Err(bad("already one rank's config"));
        }
        // whole 16-wide NVFP4 blocks
        let moe_ff = 16 * tp.part(self.moe_ff / 16, "expert blocks")?.len();
        let draft = match &self.draft {
            Some(d) => Some(HyV4Draft {
                ffn: tp.part(d.ffn, "drafter columns")?.len(),
                ..d.clone()
            }),
            None => None,
        };
        Ok(Self {
            heads_sparse: tp.part(self.heads_sparse, "sparse heads")?.len(),
            heads_window: tp.part(self.heads_window, "window heads")?.len(),
            ffn: tp.part(self.ffn, "feed-forward columns")?.len(),
            shared_ff: tp.part(self.shared_ff, "shared-expert columns")?.len(),
            moe_ff,
            draft,
            tp: Some(Box::new((tp, self.clone()))),
            ..self.clone()
        })
    }

    /// What this rank holds of the checkpoint tensor `name`; `None` = all.
    pub fn tp_cut(&self, name: &str) -> Result<Option<Cut>, StError> {
        match self.tp.as_deref() {
            Some((tp, whole)) => whole.cut_for(*tp, name),
            None => Ok(None),
        }
    }

    fn cut_for(&self, tp: TpRank, name: &str) -> Result<Option<Cut>, StError> {
        // the vision tower names its planes alike and is held whole
        if !name.starts_with("model.") {
            return Ok(None);
        }
        let has = |m: &str| name.contains(m);
        let draft = has(".dfly_layers.");
        if has(".self_attn.") && !has(".compressed_indexer.") {
            // the drafter's layers read the sparse layers' cache, with as
            // many heads
            let n = match layer_of(name) {
                Some(il) if !draft && il < self.n_layer => self.heads(il),
                _ if draft => self.heads_sparse,
                _ => return Err(bad(format!("{name}: no such layer"))),
            };
            let r = tp.part(n, "attention heads")?;
            let of = |axis, d: usize| Some(Cut::one(axis, n * d, r.start * d..r.end * d));
            return Ok(if has(".q_b_proj.") {
                of(0, self.attn.qk_dim())
            } else if has(".kv_b_proj.") {
                of(0, self.attn.kv_b_rows())
            } else if has(".linear_gate.") {
                of(0, self.attn.v_dim)
            } else if name.ends_with(".learnable_sink_param") {
                of(0, 1)
            } else if has(".o_proj.") {
                of(1, self.attn.v_dim)
            } else {
                None // the latent projections and the norms
            });
        }
        let ff = if has(".mlp.experts.") {
            self.moe_ff
        } else if has(".mlp.shared_experts.") {
            self.shared_ff
        } else if draft && has(".mlp.") {
            self.draft.as_ref().map_or(0, |d| d.ffn)
        } else if has(".mlp.") {
            self.ffn
        } else {
            return Ok(None);
        };
        let part = || -> Result<Range<usize>, StError> { tp.part(ff, "feed-forward columns") };
        Ok(if has(".gate_proj.") || has(".up_proj.") {
            Some(Cut::one(0, ff, part()?))
        } else if has(".down_proj.") {
            Some(Cut::one(1, ff, part()?))
        } else {
            None // router, latent projections, norms
        })
    }
}

/// The `N` of `...layers.N....`.
fn layer_of(name: &str) -> Option<usize> {
    let (_, rest) = name.split_once("layers.")?;
    rest.split('.').next()?.parse().ok()
}

/// How a token's rows are found: the parts of the hash that need the
/// checkpoint's token map.
pub struct HyV4EngramHash {
    /// token id -> its class; a whole vocabulary of them
    pub classes: Vec<u32>,
    /// `[layer][ngram]`
    pub mults: Vec<Vec<i64>>,
    /// `[layer][cols]`: (rows of the head's table, its first row)
    pub heads: Vec<Vec<(u32, u32)>>,
    /// the class a token before the first one counts as
    pub pad: u32,
    /// token ids that read no rows
    skip: [u32; 3],
    /// what an id with its high bit set is: a picture's row, which a caller
    /// may know by more than that it is one
    image: u32,
}

impl HyV4EngramHash {
    /// `lookup` is the checkpoint's `lookup_table`, the same for every layer.
    pub fn new(c: &HyV4FlashConfig, lookup: &[i32]) -> Result<Self, StError> {
        let g = &c.engram;
        let pad = lookup.get(g.pad as usize).copied().unwrap_or(-1);
        if lookup.len() > c.vocab || pad < 0 || lookup.iter().any(|&x| x < 0) {
            return Err(bad("the Engram token map does not fit the vocabulary"));
        }
        let pad = pad as u32;
        let mut classes: Vec<u32> = lookup.iter().map(|&x| x as u32).collect();
        // ids the tokenizer never assigned count as padding
        classes.resize(c.vocab, pad);
        // The multipliers are odd, and small enough that a class times one
        // stays in 63 bits.
        let n_class = u64::from(lookup.iter().copied().max().unwrap_or(0) as u32) + 1;
        let bound = (i64::MAX as u64 / n_class / 2).max(1);
        let mults = g
            .layers
            .iter()
            .map(|il| {
                let mut rng = NumpyRng::new(g.seed + 10007 * (*il as u64 + 1));
                (0..g.ngram)
                    .map(|_| rng.below(bound) as i64 * 2 + 1)
                    .collect()
            })
            .collect();
        let heads = g
            .primes
            .iter()
            .map(|p| {
                p.iter()
                    .scan(0u32, |at, &p| {
                        *at += p;
                        Some((p, *at - p))
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            classes,
            mults,
            heads,
            pad,
            skip: [g.pad, c.image_token, c.video_token],
            image: c.image_token,
        })
    }

    /// The rows token `ids[at]` reads in Engram layer `layer`, into `out`;
    /// false, and nothing written, for a token that reads none.
    pub fn rows(&self, layer: usize, ids: &[u32], at: usize, out: &mut [u32]) -> bool {
        let class = |id: u32| {
            let id = if id >> 31 == 0 { id } else { self.image };
            self.classes.get(id as usize).copied()
        };
        if ids[at] >> 31 != 0 || self.skip.contains(&ids[at]) || class(ids[at]).is_none() {
            return false;
        }
        let (mults, heads) = (&self.mults[layer], &self.heads[layer]);
        let per = heads.len() / (mults.len() - 1);
        let (mut roll, mut over) = (0i64, false);
        for (back, m) in mults.iter().enumerate() {
            // past the first token, or past one outside the vocabulary,
            // everything further back counts as padding
            let c = at.checked_sub(back).and_then(|i| class(ids[i]));
            over |= c.is_none();
            let c = c.filter(|_| !over).unwrap_or(self.pad);
            roll ^= i64::from(c).wrapping_mul(*m);
            if back > 0 {
                let cols = (back - 1) * per..back * per;
                for (o, (rows, first)) in out[cols.clone()].iter_mut().zip(&heads[cols]) {
                    *o = first + roll.rem_euclid(i64::from(*rows)) as u32;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint() -> Option<std::path::PathBuf> {
        let d = std::env::var("HYV4FLASH_DIR").unwrap_or("/llms/hf/Hy4.1-flash-NVFP4".into());
        let p = std::path::PathBuf::from(d);
        p.join("config.json").exists().then_some(p)
    }

    #[test]
    fn reads_the_release() {
        let Some(dir) = checkpoint() else {
            eprintln!("SKIP: no Hy4.1-flash checkpoint");
            return;
        };
        let c = HyV4FlashConfig::read(&dir).expect("config parses");
        assert_eq!((c.hidden, c.n_layer, c.vocab), (3072, 42, 120832));
        let sparse: Vec<usize> = (0..42)
            .filter(|&l| c.blocks[l] == HyV4Block::Sparse)
            .collect();
        assert_eq!(sparse, [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]);
        assert_eq!((c.heads(1), c.heads(2), c.window), (32, 64, 512));
        assert_eq!((c.latent, c.moe_ff, c.shared_ff), (1536, 1536, 1536));
        assert_eq!(c.engram.layers, [1, 11, 21, 31]);
        assert_eq!((c.engram.cols(), c.engram.dim), (16, 96));
        assert_eq!(c.draft.as_ref().unwrap().taps, [25, 29, 33, 37, 41]);

        let st = crate::safetensors::ShardedSafetensors::open_dir(&dir).expect("opens");
        // the tables are as long as their heads' sizes say
        for (i, l) in c.engram.layers.iter().enumerate() {
            let n = format!("model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight");
            assert_eq!(
                st.bytes(&n).unwrap().0.shape,
                [c.engram.rows(i), c.engram.dim]
            );
        }
        // both ranks' cuts fit every tensor's stored shape and add up to it
        let ranks = [0, 1].map(|rank| c.for_rank(TpRank { rank, ranks: 2 }).unwrap());
        assert_eq!((ranks[0].heads(1), ranks[0].heads(2)), (16, 32));
        let mut cut = 0;
        for name in st.names() {
            let (t, _) = st.bytes(name).unwrap();
            let parts = ranks.each_ref().map(|r| r.tp_cut(name).unwrap());
            let [Some(a), Some(b)] = parts else {
                assert_eq!(parts, [None, None], "{name}");
                continue;
            };
            if t.shape.len() <= a.axis {
                continue; // an expert's scalars
            }
            assert_eq!(a.extent % t.shape[a.axis], 0, "{name} {:?} {a:?}", t.shape);
            assert_eq!((a.keep[0].start, b.keep[0].end), (0, a.extent), "{name}");
            assert_eq!(a.keep[0].end, b.keep[0].start, "{name}");
            cut += 1;
        }
        // 41 layers x 512 experts x (weight + block scales) x 3, and the
        // rest: 42 x 5 attention planes, 3 + 41 x 3 feed-forward planes, 5
        // drafter layers x 8
        assert_eq!(cut, 41 * 512 * 6 + 42 * 5 + 3 + 41 * 3 + 5 * 8);
    }

    fn toy() -> (HyV4FlashConfig, Vec<i32>) {
        let one = r#"{
            "model_type": "hy_v4_flash", "image_token_id": 60, "video_token_id": 61,
            "text_config": {
                "use_mla": true, "gated_mla": true, "gating_type": "elementwise",
                "learnable_sink": true, "qk_norm": true, "full_nope": false,
                "gate_groups": 1, "o_groups": 1, "sandwich_norm": true,
                "dsa_skip_attn_post_norm": false, "enable_ihc": true,
                "use_compressed_indexer": true, "compressed_indexer_key_pooling": "gated",
                "compressed_indexer_skip_fine_select": true,
                "compressed_indexer_reuse_fine_indexer": false,
                "moe_router_use_sigmoid": true, "moe_router_enable_expert_bias": true,
                "norm_topk_prob": true, "n_group": 1, "hidden_act": "silu",
                "attention_bias": false, "tie_word_embeddings": false,
                "engram_fp8_embedding": false, "engram_isolate_fffd_namespace": false,
                "num_hidden_layers": 2, "hidden_size": 64, "vocab_size": 64,
                "max_position_embeddings": 4096, "rms_norm_eps": 1e-5,
                "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
                "mlp_layer_types": ["dense", "sparse"], "indexer_types": ["full", "full"],
                "q_lora_rank": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8, "v_head_dim": 16, "swa_qk_nope_head_dim": 8,
                "swa_qk_rope_head_dim": 8, "swa_v_head_dim": 16,
                "num_attention_heads": 2, "swa_num_attention_heads": 4, "sliding_window": 8,
                "rope_parameters": {
                    "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 1e7,
                        "mrope_interleaved": true, "mrope_section": [2, 1, 1]},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1e4,
                        "mrope_interleaved": true, "mrope_section": [2, 1, 1]}},
                "compressed_indexer_num_attention_heads": 2, "compressed_indexer_head_dim": 8,
                "compressed_indexer_compress_ratio": 4, "compressed_indexer_group_topk": 4,
                "intermediate_size": 96, "n_routed_experts": 4, "num_experts_per_tok": 2,
                "moe_intermediate_size": 32, "n_shared_experts": 1,
                "routed_expert_hidden_size": 32, "routed_scaling_factor": 3.998,
                "swiglu_limit": 10.0, "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0,
                "engram_layer_ids": [2], "engram_max_ngram_size": 3,
                "engram_n_head_per_ngram": 2, "engram_n_embed_per_ngram": 8,
                "engram_pad_id": 3, "engram_seed": 0,
                "engram_layer_head_vocab_sizes": {"2": [[101, 103], [107, 109]]},
                "bos_token_id": 0, "eos_token_id": 1
            }
        }"#;
        let one = serde_json::from_str(one).unwrap();
        let c = HyV4FlashConfig::from_json(&one).expect("the toy config parses");
        // 50 ids in 40 classes; the pad id (3) is class 3
        (c, (0..50).map(|i| i % 40).collect())
    }

    #[test]
    fn hashes_what_came_before() {
        let (c, lookup) = toy();
        let h = HyV4EngramHash::new(&c, &lookup).unwrap();
        assert_eq!((h.classes.len(), h.pad), (64, 3));
        assert!(h.mults[0].iter().all(|m| m % 2 == 1));
        let rows = |ids: &[u32], at: usize| {
            let mut o = [u32::MAX; 4];
            h.rows(0, ids, at, &mut o).then_some(o)
        };
        let by_hand = |t: [i64; 3]| {
            let m = &h.mults[0];
            let two = t[0].wrapping_mul(m[0]) ^ t[1].wrapping_mul(m[1]);
            let three = two ^ t[2].wrapping_mul(m[2]);
            [
                two.rem_euclid(101) as u32,
                101 + two.rem_euclid(103) as u32,
                204 + three.rem_euclid(107) as u32,
                311 + three.rem_euclid(109) as u32,
            ]
        };
        // newest first; before the start is padding, and 45 is class 5
        assert_eq!(rows(&[7, 8, 45], 2), Some(by_hand([5, 8, 7])));
        assert_eq!(rows(&[7, 8, 45], 0), Some(by_hand([7, 3, 3])));
        // an id the map does not cover is padding, not a stop
        assert_eq!(rows(&[7, 55, 9], 2), Some(by_hand([9, 3, 7])));
        // one outside the vocabulary hides itself and all before it
        assert_eq!(rows(&[7, 99, 9], 2), Some(by_hand([9, 3, 3])));
        for skipped in [3, 60, 61, 99] {
            assert_eq!(rows(&[7, 8, skipped], 2), None, "{skipped}");
        }
        // an image token still counts for the tokens after it
        assert_eq!(rows(&[7, 60, 9], 2), Some(by_hand([9, 3, 7])));
        // whichever picture's row it is
        assert_eq!(rows(&[7, 8, 0x8000_0009], 2), None);
        assert_eq!(rows(&[7, 0x8000_0009, 9], 2), rows(&[7, 60, 9], 2));
    }

    #[test]
    fn refuses_another_graph() {
        let (c, _) = toy();
        assert!(c.for_rank(TpRank { rank: 0, ranks: 3 }).is_err());
        let half = c.for_rank(TpRank { rank: 1, ranks: 2 }).unwrap();
        assert_eq!((half.heads(0), half.heads(1), half.moe_ff), (1, 2, 16));
        assert!(half.for_rank(TpRank { rank: 0, ranks: 2 }).is_err());
        let cut = |n: &str| half.tp_cut(n).unwrap().map(|c| (c.axis, c.extent, c.keep));
        // a head's key rows and value rows sit together: one run a rank
        #[allow(clippy::single_range_in_vec_init)]
        let runs = vec![48..96];
        assert_eq!(
            cut("model.layers.1.self_attn.kv_b_proj.weight"),
            Some((0, 96, runs))
        );
        assert_eq!(
            cut("model.layers.1.mlp.routed_expert_down_proj.weight"),
            None
        );
        assert_eq!(
            cut("model.layers.0.self_attn.compressed_indexer.query_projection.weight"),
            None
        );
        assert_eq!(cut("vit.layers.0.self_attn.o_proj.weight"), None);
        assert!(
            half.tp_cut("model.layers.9.self_attn.o_proj.weight")
                .is_err()
        );
    }
}
