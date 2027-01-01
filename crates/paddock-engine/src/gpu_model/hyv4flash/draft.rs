//! The release's block drafter (DFly 2.1), and the rounds that verify what it
//! drafts.
//!
//! One pass of five small layers drafts seven tokens: the token the slot
//! decodes next and six masks, at the positions after what it holds. Its
//! layers keep no cache of their own. Each follows a sparse layer of the
//! target and writes its rows' keys into that layer's pages, behind the slot's
//! own, where the verify pass then writes the target's. A row sees what the
//! slot's last row picked there, the tokens since, and the block up to itself.
//! A short chain then walks the block once: each row's logits are corrected by
//! the token chosen for the row before it.
//!
//! So a slot needs two things of its last row: the target's final hidden, and
//! the groups it picked in the five layers. Every pass that lands a row's
//! logits keeps both, for the last [`SEATS`] of a slot's rows, since a round
//! knows which of its rows was the last only once it has been sampled.
//!
//! A verify pass is a tick of a few rows a slot and gives each the bits its
//! own tick would. Going back costs nothing: what lies past a slot's count is
//! written again before anything reads it (kv.rs `stand`).

use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use cudarc::driver::CudaSlice;
use half::bf16;
use paddock_models::hyv4flash::{HyV4Draft, HyV4FlashConfig};
use paddock_models::safetensors::ShardedSafetensors;

use super::forward::{Beside, Kind, Out, Run, SPLITS, Want, answer, ask, dense, land, project};
use super::load::{Src, bad, bf16s};
use super::{Attn, HyV4FlashGpu};
use crate::generator::{RowSample, SampledStep};
use crate::gpu::{
    Cols, GpuExecutor, HY4_WIDTH, HY4D_CHAIN, HY4D_NEAR, HY4D_PICK, Hy4dChain, Hy4dKept, Hy4dRows,
    Land, MlaRows, MlaSees, TpWire, hy4d_token,
};
use crate::gpu_model::gpt_oss::GpuModelError;
use crate::gpu_model::qwen4exp::DensePlane;
use crate::gpu_model::st_load::{bf16_bytes, f32_tensor};
use crate::sampler::DevicePlan;

/// Tokens a block drafts.
pub(super) const DRAFTS: usize = 7;
/// Rows of a verify run: the token the slot decodes, and the drafts.
pub(super) const SEATS: usize = DRAFTS + 1;
/// Slots a round drafts for.
pub(super) const LIVE: usize = 32;
/// Groups that can close between a slot's last row and its block's last.
const SINCE: usize = 2;
/// Keys a block of a draft row's attention takes: what a target row sees, and
/// the groups since.
const SPAN: usize = 288;

struct DraftLayer {
    norm: CudaSlice<bf16>,
    /// `at`: the pages of the layer it follows
    attn: Attn,
    ffn_norm: CudaSlice<bf16>,
    gu: DensePlane,
    down: DensePlane,
}

pub(crate) struct Drafter {
    layers: Vec<DraftLayer>,
    mask: u32,
    eps: f32,
    // the block's first rows take the target's last hidden in
    enorm: CudaSlice<bf16>,
    hnorm: CudaSlice<bf16>,
    fuse: DensePlane,
    /// `[3][width]`, a row's share of it
    gates: CudaSlice<bf16>,
    norm: CudaSlice<bf16>,
    // the chain, and its gate and up planes' half over a row's own hidden
    hidden_norm: CudaSlice<bf16>,
    pre: DensePlane,
    chain: Hy4dChain,
    /// a seat for each of a slot's last rows
    kept: Hy4dKept,
    /// verify all it drafts (gates)
    all: bool,
    /// rounds in a row not worth their drafting
    poor: u32,
    /// ticks to go without
    rest: AtomicU32,
    /// of the last blocks: how sure of each draft it was
    pub(super) sure: Vec<Vec<f32>>,
    /// of the last [`HyV4FlashGpu::verify_logits`]: slot, position
    round: Vec<(usize, usize)>,
    w: Work,
}

/// A round's planes, for [`LIVE`] blocks.
struct Work {
    /// of kept rows: the pass's row, and the seat
    src: CudaSlice<u32>,
    seat: CudaSlice<u32>,
    /// of a block: the group that was still open when its slot's row picked
    from: CudaSlice<u32>,
    sel: CudaSlice<i32>,
    x: CudaSlice<f32>,
    pre: CudaSlice<f32>,
    /// over a rank's own rows of the vocabulary
    logits: CudaSlice<f32>,
    step: CudaSlice<f32>,
    top: CudaSlice<f32>,
    /// every rank's picks by step, then the rows' confidences
    out: CudaSlice<f32>,
}

/// Rows of a round and what it takes, ms (two RTX PRO 6000 Max-Q, 1024 and 2048
/// tokens a stream): how many rows there are decides, not whose they are.
const ROUND_MS: [(usize, f32); 13] = [
    (1, 10.1),
    (2, 11.0),
    (4, 12.4),
    (8, 14.6),
    (16, 17.7),
    (24, 20.7),
    (32, 22.8),
    (48, 27.0),
    (64, 30.0),
    (96, 36.4),
    (128, 42.7),
    (192, 52.7),
    (256, 61.4),
];

/// ... and drafting for it: one stream's block, and each one more.
const DRAFT_MS: (f32, f32) = (1.5, 0.12);

fn round_ms(rows: usize) -> f32 {
    let i = ROUND_MS
        .partition_point(|r| r.0 < rows)
        .clamp(1, ROUND_MS.len() - 1);
    let ((r0, t0), (r1, t1)) = (ROUND_MS[i - 1], ROUND_MS[i]);
    t0 + (t1 - t0) * (rows as f32 - r0 as f32) / (r1 - r0) as f32
}

/// How many of each block's drafts to verify, and whether the round is then
/// worth its drafting. Rows are bought for tokens, and how many a draft brings
/// is the chance that it and all before it stay: the drafter's own confidences
/// multiplied, and squared, which is about as often as they did stay (six
/// transcripts: 0.03 of those at 0.15, 0.11 at 0.35, 0.25 at 0.55, 0.48 at 0.75,
/// 0.88 at 0.95). Likeliest first, as many as make the most tokens a second.
/// As deep beside a prompt's rows as alone: they are read whatever the round does.
fn worth(sure: &[Vec<f32>]) -> (Vec<usize>, bool) {
    let mut each: Vec<(f32, usize)> = Vec::new();
    for (b, of) in sure.iter().enumerate() {
        let mut all = 1.0;
        for p in of {
            all *= p * p;
            each.push((all, b));
        }
    }
    // a block's own fall from one to the next: a stable sort keeps their order
    each.sort_by(|a, b| b.0.total_cmp(&a.0));
    let live = sure.len();
    let drafting = DRAFT_MS.0 + DRAFT_MS.1 * live.saturating_sub(1) as f32;
    let rate = |tokens: f32, rows: usize| tokens / (drafting + round_ms(rows));
    let (mut best, mut take, mut tokens) = (rate(live as f32, live), 0, live as f32);
    for (i, (p, _)) in each.iter().enumerate() {
        tokens += p;
        let r = rate(tokens, live + i + 1);
        if r > best {
            (best, take) = (r, i + 1);
        }
    }
    let mut depth = vec![0; live];
    each[..take].iter().for_each(|e| depth[e.1] += 1);
    (depth, best > live as f32 / round_ms(live))
}

/// Rounds in a row that were not worth drafting for before it rests, and for
/// how many ticks.
const POOR: u32 = 4;
const REST: u32 = 32;

impl Drafter {
    /// `at`: the places of the layers it follows; `vocab`: this rank's rows.
    pub(super) fn load(
        e: &GpuExecutor,
        st: &ShardedSafetensors,
        (c, d): (&HyV4FlashConfig, &HyV4Draft),
        at: &[usize],
        vocab: Range<usize>,
    ) -> Result<Self, GpuModelError> {
        let w = c.hidden;
        let fits = (d.block, d.corr_ff, d.corr_rank) == (SEATS, HY4D_CHAIN.0, HY4D_CHAIN.1)
            && d.n_layer == at.len();
        if !fits {
            return Err(bad("a drafter its kernels are not written for"));
        }
        let mut layers = Vec::with_capacity(d.n_layer);
        for (i, &at) in at.iter().enumerate() {
            let p = format!("model.dfly_layers.{i}");
            let view = st
                .cut_view(&format!("{p}."), |n| c.tp_cut(n))
                .map_err(|x| bad(x.to_string()))?;
            let s = Src { e, st: &view };
            let mlp = |n: &str| (format!("{p}.mlp.{n}.weight"), d.ffn);
            layers.push(DraftLayer {
                norm: s.norm(&format!("{p}.input_layernorm.weight"), w)?,
                attn: s.attn(
                    c,
                    &format!("{p}.self_attn"),
                    (c.heads_sparse, false),
                    (at, i),
                )?,
                ffn_norm: s.norm(&format!("{p}.post_attention_layernorm.weight"), w)?,
                gu: s.rows(&[mlp("gate_proj"), mlp("up_proj")], w)?,
                down: s.cols(&[mlp("down_proj")], w)?,
            });
        }
        let s = Src { e, st };
        let p = "model.dfly_layers";
        let (ff, rank) = HY4D_CHAIN;
        // a correction's planes read [the row's hidden | the last token]
        let (mut pre, mut gu) = (Vec::new(), Vec::new());
        for n in ["gate_proj", "up_proj"] {
            let name = format!("{p}.logit_correction.{n}.weight");
            for row in bf16_bytes(st, &name, ff * 2 * w)?.chunks_exact(4 * w) {
                pre.extend_from_slice(&row[..2 * w]);
                gu.extend_from_slice(&row[2 * w..]);
            }
        }
        let mut gates = Vec::with_capacity(3 * w);
        for n in ["gate", "gate1", "gate2"] {
            gates.extend(bf16s(bf16_bytes(st, &format!("{p}.mtp_fusion.{n}"), w)?));
        }
        let up = bf16_bytes(
            st,
            &format!("{p}.logit_correction.out_proj.weight"),
            c.vocab * rank,
        )?;
        let bias = f32_tensor(st, &format!("{p}.confidence_head.proj.bias"), 1)?;
        let chain = Hy4dChain {
            norm: s.norm(&format!("{p}.logit_correction.embed_norm.weight"), w)?,
            gu: e.to_device_bf16(&bf16s(&gu))?,
            down: s.norm(&format!("{p}.logit_correction.down_proj.weight"), rank * ff)?,
            up: e.to_device_bf16(&bf16s(&up[vocab.start * rank * 2..vocab.end * rank * 2]))?,
            vocab: vocab.len(),
            v0: vocab.start,
            conf: s.norm(&format!("{p}.confidence_head.proj.weight"), w + rank)?,
            conf_bias: bias[0],
            scale: f32_tensor(st, &format!("{p}.logit_correction.slot_scale"), DRAFTS)?,
        };
        let (rows, ranks) = (LIVE * DRAFTS, e.tp().map_or(1, |l| l.at.ranks));
        let k = c.index.groups - 1;
        Ok(Self {
            mask: d.mask_token,
            eps: d.eps,
            enorm: s.norm(&format!("{p}.mtp_fusion.enorm.weight"), w)?,
            hnorm: s.norm(&format!("{p}.mtp_fusion.hnorm.weight"), w)?,
            fuse: s.rows(&[(format!("{p}.mtp_fusion.eh_proj.weight"), w)], 2 * w)?,
            gates: e.to_device_bf16(&gates)?,
            norm: s.norm(&format!("{p}.final_norm.weight"), w)?,
            hidden_norm: s.norm(&format!("{p}.logit_correction.hidden_norm.weight"), w)?,
            pre: s.plane(&pre, 2 * ff, w)?,
            chain,
            kept: kept(e, 1, layers.len(), k)?,
            all: paddock_models::dev_var_os!("PADDOCK_HY4_ALL_DRAFTS").is_some(),
            poor: 0,
            rest: AtomicU32::new(0),
            sure: Vec::new(),
            round: Vec::new(),
            w: Work {
                src: e.alloc_u32(256 * SEATS)?,
                seat: e.alloc_u32(256 * SEATS)?,
                from: e.alloc_u32(LIVE)?,
                sel: e.alloc_i32(layers.len() * rows * (k + SINCE))?,
                x: e.alloc(rows * w)?,
                pre: e.alloc(rows * 2 * ff)?,
                logits: e.alloc(rows * vocab.len())?,
                step: e.alloc(LIVE * (ff + rank))?,
                top: e.alloc(LIVE * HY4D_PICK)?,
                out: e.alloc(rows * (ranks * HY4D_PICK + 1))?,
            },
            layers,
        })
    }

    /// Seats for `slots` slots.
    pub(super) fn seat(&mut self, e: &GpuExecutor, slots: usize) -> Result<(), GpuModelError> {
        self.kept = kept(e, slots, self.kept.layers, self.kept.k)?;
        Ok(())
    }
}

fn kept(e: &GpuExecutor, slots: usize, layers: usize, k: usize) -> Result<Hy4dKept, GpuModelError> {
    let seats = slots * SEATS;
    Ok(Hy4dKept {
        x: e.stream_alloc_bf16(seats * HY4_WIDTH)?,
        sel: e.alloc_i32(layers * seats * k)?,
        seats,
        layers,
        k,
    })
}

/// A slot's block.
struct Block {
    slot: usize,
    /// the token the slot decodes next, and its position
    first: u32,
    at: usize,
    seat: usize,
}

impl HyV4FlashGpu {
    /// A pass has read the state out: each run's last wanted rows take their
    /// slot's seats.
    pub(super) fn keep(&mut self, runs: &[Run<'_>]) -> Result<(), GpuModelError> {
        let Some(d) = self.draft.as_mut() else {
            return Ok(());
        };
        let (mut src, mut seat, mut row) = (Vec::new(), Vec::new(), 0);
        for r in runs {
            row += r.ids.len();
            let n = match r.want {
                Want::None => 0,
                Want::Last => 1,
                Want::All => r.ids.len().min(SEATS),
            };
            let end = self.kv.len(r.slot);
            self.kv.kept[r.slot] = (end - n, n);
            for i in 0..n {
                let near = (end - n + i) / self.cfg.index.ratio < self.cfg.index.groups;
                src.push((row - n + i) as u32 | if near { HY4D_NEAR } else { 0 });
                seat.push((r.slot * SEATS + i) as u32);
            }
        }
        if src.is_empty() {
            return Ok(());
        }
        let (e, s) = (&self.exec, &self.scratch);
        e.m5_htod_at(&src, &mut d.w.src, 0)?;
        e.m5_htod_at(&seat, &mut d.w.seat, 0)?;
        let x = (None, Some(&s.x));
        let of = (&d.w.src, &d.w.seat);
        Ok(e.hy4d_keep(x, (&s.sel, s.rows), of, &mut d.kept, src.len())?)
    }

    /// The seat of `slot`'s last row, if the drafter has it.
    fn seat_of(&self, slot: usize) -> Option<usize> {
        let &(first, n) = self.kv.kept.get(slot)?;
        let last = self.kv.len(slot).checked_sub(1)?;
        (self.draft.is_some() && (first..first + n).contains(&last))
            .then(|| slot * SEATS + last - first)
    }

    /// Whether `slot`, which goes on at `pos`, can be drafted for.
    pub(super) fn warm(&mut self, slot: usize, pos: usize) -> Result<bool, GpuModelError> {
        if self.draft.is_none() || slot >= self.kv.slots {
            return Ok(false);
        }
        self.kv.stand(slot, pos)?;
        Ok(self.seat_of(slot).is_some())
    }

    /// Up to `k` drafts behind each slot's next token. None for one the
    /// drafter does not follow, or that has no room for a block.
    pub fn draft_blocks(
        &mut self,
        next: &[(usize, u32)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        let k = k.min(DRAFTS);
        let mut out = vec![Vec::new(); next.len()];
        let mut sure = vec![Vec::new(); next.len()];
        let (mut blocks, mut which) = (Vec::new(), Vec::new());
        for (i, &(slot, first)) in next.iter().enumerate() {
            let Some(seat) = self.seat_of(slot).filter(|_| blocks.len() < LIVE) else {
                continue;
            };
            let at = self.kv.len(slot);
            if at + SEATS > self.max_ctx || self.make_room(&[(slot, SEATS)]).is_err() {
                continue;
            }
            self.kv.reach(&self.exec, slot, SEATS)?;
            which.push(i);
            blocks.push(Block {
                slot,
                first,
                at,
                seat,
            });
        }
        if k > 0 && !blocks.is_empty() {
            let got = self.draft(&blocks, k)?;
            for (i, (ids, conf)) in which.into_iter().zip(got) {
                (out[i], sure[i]) = (ids, conf);
            }
        }
        if let Some(d) = self.draft.as_mut() {
            d.sure = sure;
        }
        Ok(out)
    }

    /// [`Self::draft_blocks`], cut to the drafts worth a row.
    pub(super) fn draft_round(
        &mut self,
        next: &[(usize, u32)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        let mut out = self.draft_blocks(next, k)?;
        if let Some(d) = self.draft.as_mut().filter(|d| !d.all) {
            let (depth, paid) = worth(&d.sure);
            for (of, n) in out.iter_mut().zip(depth) {
                of.truncate(n);
            }
            d.poor = if paid { 0 } else { d.poor + 1 };
            if d.poor >= POOR {
                d.poor = 0;
                d.rest.store(REST, Relaxed);
            }
        }
        Ok(out)
    }

    /// Whether the next round should draft. A rest ends with a look at how the
    /// text goes by then.
    pub(super) fn drafts_now(&self) -> bool {
        let less = |n: u32| n.checked_sub(1);
        let rest = self.draft.as_ref().map(|d| &d.rest);
        rest.is_some_and(|r| r.try_update(Relaxed, Relaxed, less).is_err())
    }

    /// Each block's first `k` picks, and how sure the drafter is of them.
    fn draft(
        &mut self,
        blocks: &[Block],
        k: usize,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>, GpuModelError> {
        let e = self.exec.clone();
        let Self {
            draft,
            scratch: s,
            kv,
            cfg: c,
            inv,
            embed,
            head,
            ..
        } = self;
        let d = draft.as_mut().ok_or_else(|| bad("no drafter"))?;
        let (b, q, w) = (blocks.len(), DRAFTS, HY4_WIDTH);
        let n = b * q;
        let inv = &inv[0];

        // the rows and what each sees
        let (mut ids, mut seat, mut from) = (Vec::new(), Vec::new(), Vec::new());
        let (mut row_sp, mut pos3, mut count) = (Vec::new(), Vec::new(), Vec::new());
        let (mut near, mut far) = (Vec::new(), Vec::new());
        for x in blocks {
            ids.push(x.first);
            seat.push(x.seat as u32);
            let open = (x.at - 1) / c.index.ratio;
            from.push(open as u32);
            let list = if open < c.index.groups {
                &mut near
            } else {
                &mut far
            };
            for pos in x.at..x.at + q {
                list.push(row_sp.len() as u32);
                row_sp.push((x.slot as u32) << 24 | pos as u32);
                pos3.extend(kv.pictures[x.slot].turn(pos));
                count.push((d.kept.k + pos / c.index.ratio - open) as u32);
            }
        }
        e.m5_htod_at(&ids, &mut s.ids, 0)?;
        e.m5_htod_at(&seat, &mut d.w.seat, 0)?;
        e.m5_htod_at(&row_sp, &mut s.row_sp, 0)?;
        e.m5_htod_at(&pos3, &mut s.pos3, 0)?;
        if !near.is_empty() {
            e.m5_htod_at(&near, &mut s.near, 0)?;
        }
        let sel_k = d.kept.k + SINCE;
        if !far.is_empty() {
            e.m5_htod_at(&far, &mut s.far, 0)?;
            e.m5_htod_at(&count, &mut s.count, 0)?;
            e.m5_htod_at(&from, &mut d.w.from, 0)?;
            let of = (&d.w.seat, &d.w.from);
            e.hy4d_sel(&d.kept, of, SINCE, &mut d.w.sel, (b, q))?;
        }

        // the block's first state
        let (norms, last) = ((&d.enorm, &d.hnorm, d.eps), (&d.kept, &d.w.seat));
        e.hy4d_seed(&embed.bytes, &s.ids, last, norms, land(&mut s.x), b)?;
        project(&e, &d.fuse, &s.x, &mut s.y, b)?;
        let fused = (&s.y, &d.gates);
        e.hy4d_open(&embed.bytes, (&s.ids, d.mask), fused, &mut s.h, (b, q))?;
        let bt = (&kv.sparse.bt, kv.sparse.stride);
        for (i, l) in d.layers.iter().enumerate() {
            let y = (i > 0).then_some((&s.y, None));
            e.hy4d_turn(&mut s.h, y, (&l.norm, d.eps), land(&mut s.x), n)?;

            let (a, pool) = (&l.attn, &mut kv.rows[l.attn.at]);
            ask(&e, a, (&c.attn, d.eps), inv, s, bt, pool, n)?;
            let rows = MlaRows {
                row_sp: &s.row_sp,
                pos3: &s.pos3,
                n,
            };
            let sel = e.plane_part(&mut d.w.sel, i * n * sel_k);
            let groups = MlaSees::Groups {
                sel: &sel,
                k: sel_k,
                count: &s.count,
            };
            for (list, rows_of, sees) in [
                (&s.near, near.len(), MlaSees::Last(0)),
                (&s.far, far.len(), groups),
            ] {
                if rows_of > 0 {
                    let split = Some((SPLITS, SPAN, &mut s.part));
                    let (list, sink) = (Some((list, rows_of)), (a.heads, &a.sink));
                    e.mla_attn(&s.q, sink, list, rows, sees, bt, pool, &mut s.lat, split)?;
                }
            }
            answer(&e, a, &c.attn, s, n)?;
            e.tp_reduce(&mut s.y, n * w, TpWire::F16)?;

            let (y, norm) = (Some((&s.y, Some(&a.post))), (&l.ffn_norm, d.eps));
            e.hy4d_turn(&mut s.h, y, norm, land(&mut s.x), n)?;
            dense(&e, (&l.gu, &l.down), s, n)?;
            e.tp_reduce(&mut s.y, n * w, TpWire::F16)?;
        }
        let to = Land {
            f: Some(&mut d.w.x),
            b: Some(&mut s.x),
        };
        e.hy4d_turn(&mut s.h, Some((&s.y, None)), (&d.norm, d.eps), to, n)?;

        // the head, over a rank's own rows of the vocabulary
        project(&e, head, &s.x, &mut d.w.logits, n)?;
        let x = Cols {
            y: &d.w.x,
            stride: w,
            off: 0,
        };
        e.rmsnorm_at(x, (&d.hidden_norm, d.eps), w, land(&mut s.x), n)?;
        project(&e, &d.pre, &s.x, &mut d.w.pre, n)?;

        let ranks = e.tp().map_or(1, |l| l.at.ranks);
        let (a_step, widths) = (b * ranks * HY4D_PICK, vec![HY4D_PICK as u32; ranks]);
        let mut conf = e.plane_part(&mut d.w.out, k * a_step);
        let rows = Hy4dRows {
            blocks: b,
            q,
            ids: &s.ids,
            pre: &d.w.pre,
            logits: &d.w.logits,
            x: &d.w.x,
        };
        for t in 0..k {
            let prev = e.plane_part(&mut d.w.out, t.saturating_sub(1) * a_step);
            let mut picks = e.plane_part(&mut d.w.out, t * a_step);
            let top = if ranks > 1 { &mut d.w.top } else { &mut *picks };
            e.hy4d_step(
                &embed.bytes,
                &d.chain,
                &rows,
                (&prev, ranks),
                (t, d.eps),
                &mut d.w.step,
                &mut conf,
                top,
            )?;
            if ranks > 1 {
                e.tp_gather(&d.w.top, &mut picks, b, &widths)?;
            }
        }
        let host: Vec<f32> = e.m5_to_host(&d.w.out, k * a_step + n)?;
        let (picks, sure) = host.split_at(k * a_step);
        let token = |x: usize, t: usize| {
            let of = &picks[t * a_step + x * ranks * HY4D_PICK..][..ranks * HY4D_PICK];
            let (each, _) = of.as_chunks::<HY4D_PICK>();
            let each = each
                .iter()
                .map(|p| u64::from(p[1].to_bits()) << 32 | u64::from(p[0].to_bits()));
            hy4d_token(each.max().unwrap_or(0))
        };
        let block = |x: usize| {
            let ids = (0..k).map(|t| token(x, t)).collect();
            (ids, sure[x * q..][..k].to_vec())
        };
        Ok((0..b).map(block).collect())
    }

    fn verify_runs<'a>(
        &mut self,
        reqs: &'a [(usize, usize, Vec<u32>)],
    ) -> Result<Vec<Run<'a>>, GpuModelError> {
        let mut runs = Vec::with_capacity(reqs.len());
        for (slot, pos, ids) in reqs {
            if ids.is_empty() || ids.len() > SEATS {
                return Err(bad(format!("a round of {} rows a slot", ids.len())));
            }
            self.kv.stand(*slot, *pos)?;
            runs.push(Run {
                slot: *slot,
                ids,
                want: Want::All,
            });
        }
        let adds: Vec<_> = reqs.iter().map(|r| (r.0, r.2.len())).collect();
        self.make_room(&adds)?;
        Ok(runs)
    }

    /// What of a round stays: `reqs[i]` its first token and `kept(i)` drafts.
    fn settle_round(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        kept: impl Fn(usize) -> usize,
    ) -> Result<(), GpuModelError> {
        for (i, (slot, pos, ids)) in reqs.iter().enumerate() {
            self.kv.guessed[*slot] = ids.len() - 1;
            self.kv.stand(*slot, pos + 1 + kept(i))?;
        }
        Ok(())
    }

    /// Each slot's next token and drafts, `(slot, position, tokens)`, every row
    /// sampled by its plan, flat in order. A slot keeps the drafts that are
    /// what the row before them drew.
    pub(super) fn verify(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
        plans: &[DevicePlan],
        beside: Option<Beside<'_>>,
    ) -> Result<Vec<u32>, GpuModelError> {
        let runs = self.verify_runs(reqs)?;
        let plans: Vec<(usize, RowSample)> = plans
            .iter()
            .map(|&p| RowSample::Device(p))
            .enumerate()
            .collect();
        let mut step = SampledStep {
            ids: Vec::with_capacity(plans.len()),
            host_rows: Vec::new(),
        };
        self.pass_beside(&runs, beside, &mut Out::Sampled(&plans, &mut step))?;
        let mut left = step.ids.as_slice();
        let mut kept = Vec::with_capacity(reqs.len());
        for (_, _, ids) in reqs {
            let (drew, rest) = left.split_at(ids.len());
            left = rest;
            let same = ids[1..].iter().zip(drew).take_while(|(a, b)| a == b);
            kept.push(same.count());
        }
        self.settle_round(reqs, |i| kept[i])?;
        Ok(step.ids)
    }

    /// [`Self::verify`] for a caller that samples: every row's logits, flat in
    /// order. All of its drafts stand until [`Self::take`] says which.
    pub(super) fn verify_logits(
        &mut self,
        reqs: &[(usize, usize, Vec<u32>)],
    ) -> Result<Vec<f32>, GpuModelError> {
        let runs = self.verify_runs(reqs)?;
        let mut out = Vec::with_capacity(reqs.iter().map(|r| r.2.len()).sum::<usize>());
        let mut each = |_: usize, _: usize, l: &[f32]| out.extend_from_slice(l);
        self.pass(&runs, Kind::Tick, &mut Out::Logits(&mut each))?;
        for (slot, _, ids) in reqs {
            self.kv.guessed[*slot] = ids.len() - 1;
        }
        if let Some(d) = self.draft.as_mut() {
            d.round = reqs.iter().map(|r| (r.0, r.1)).collect();
        }
        Ok(out)
    }

    /// Slot i of the last [`Self::verify_logits`] took `rows[i]` of its rows.
    pub(super) fn take(&mut self, rows: &[u32]) -> Result<(), GpuModelError> {
        let Some(d) = self.draft.as_mut() else {
            return Ok(());
        };
        for ((slot, pos), &rows) in std::mem::take(&mut d.round).into_iter().zip(rows) {
            self.kv.stand(slot, pos + rows as usize)?;
        }
        Ok(())
    }
}
