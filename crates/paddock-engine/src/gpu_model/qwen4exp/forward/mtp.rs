//! MTP drafting for Flash-Next: the separate head GGUF, its forward pass, and
//! the per-slot bookkeeping that keeps the head's cache in step with the trunk.
//!
//! The head (unsloth's `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`) is one
//! qwen4exp block plus the nextn glue; past the QSA window it attends through
//! an indexer of its own where it keeps one (`Mtp::idx`). Head row `p`
//! consumes the pair (the trunk's PRE-final-mixer 4-stream row at `p`, the
//! token at `p + 1`) and proposes the token at `p + 2`:
//!
//!   e     = fc_embedding(enorm(embed(tok[p+1])))     once per token
//!   h_s   = fc_hidden(hnorm(stream[p])_s)            per stream s
//!   x_s   = h_s + e                                  the head's 4-stream row
//!   x     = block_48(x)                              writes head KV row p
//!   draft = argmax(lm_head(head_mixer(x)))           the TARGET's lm_head
//!
//! A chain re-enters on its own output: step i reads the block output of step
//! i-1 in place of the trunk row it does not have. That shape is ds4's
//! (`ds4_qwen4exp_mtp.c` in the cudafast track engine, MIT) - studied for the
//! technique, none of its code is here. One reading is taken on its word for
//! Flash-Next: `hnorm` is a single statistic over the whole stream row, not
//! grouped. Qwen4's head groups it per stream (see `mtp_pass`).
//!
//! Bookkeeping. Per slot the head has written rows for positions `[base, end)`
//! and keeps the trunk rows for `[end, pos)` in a small stash - their next
//! token is not all known yet (the newest one's never is). While a slot is
//! tracked, `end + stash_n == pos`, and `stash_n >= 1` after any walk. A draft
//! feeds the whole stash plus the pending token in one head pass (the catch-up
//! rows and chain step 0 together), so the head's cache holds TRUNK rows for
//! every committed position and chain rows only above the frontier, where the
//! next feed rewrites them before anything reads them.
//!
//! `base` is where the head's cache starts: 0 for a fresh prompt, the resume
//! point on a prefix-cache hit the head holds no rows for (the prefix cache
//! does not carry the head's KV). The head indexes its cache and its RoPE by
//! `p - base`; rotary attention sees distances only, so that is exact over the
//! rows the head has - it just does not see the resumed prefix. That costs
//! draft quality, never correctness: the verify judges every token.
//!
//! Regions. What the prefix cache does not carry, the head keeps where it
//! was: a slot's rows live in one of `slots` regions of the head's planes,
//! reached through the head's own block table, and a released sequence's
//! region keeps its rows and the tokens they were computed from. A resume
//! that matches a kept sequence through its resume point takes those rows
//! back - the region itself for a continued conversation (a table rewrite,
//! nothing moves), a copy of the shared rows for a fork - and its head sees
//! the whole conversation again, but for the few rows the sequence had not
//! fed when it ended (`Regions::donor`). Rows are kept where that was
//! measured (`keep_on`); on another board a resume starts its head with no
//! rows behind it, as it did.

use std::ops::Range;
use std::path::Path;

use super::*;
use crate::gpu::{GpuError, TpWire};

/// Deepest chain a round drafts. A verify chunk (drafts + the pending token)
/// must fit the 9-row PLE ring for the rollback in spec.rs to be exact.
pub(crate) const MTP_MAX_DRAFT: usize = 7;
/// Trunk rows a slot can hold before the head has consumed them.
pub(super) const STASH_CAP: usize = 16;
/// Stash depth at which dense-tick rows are fed to the head.
const FLUSH_AT: usize = 8;
/// Widest head pass while seeding a prompt (sizes the sorted-MoE scratch).
const SEED_CHUNK: usize = 256;
/// Rows a kept sequence may hold past a resume point and still count as the
/// conversation that resumes (its region is taken whole); past this the
/// resume is a fork and the shared rows are copied, so the kept sequence
/// stays for its own next turn. A conversation resumes at its reply's newest
/// checkpoint, less than `every` rows behind its end (`reply_ckpt_every`),
/// and has a page beside that: two pages where every page has a checkpoint.
fn fork_slack(every: usize) -> usize {
    every + crate::kv_pool::BLOCK_TOKENS
}
/// The draft vocabulary: the head picks over ids `[0, DRAFT_VOCAB)` (plus the
/// added-token tail where the lane reads one), an eighth of the 248320-row
/// lm_head a draft step reads. BPE ids are merge-ordered, so the low ids are
/// the frequent tokens; the verify's full-vocabulary pick decides every
/// token, so the cut can cost acceptance, never correctness. Elected where it
/// was measured, Qwen4's NVFP4 lane on the boards of `elected_on`
/// (`nvf4_lane`); others draft over the whole vocabulary until measured.
const DRAFT_VOCAB: usize = 32768;

/// Where the draft vocabulary is cut, in ids (0: the whole vocabulary). `pin`
/// is `PADDOCK_Q38FN_DRAFT_VOCAB`'s value where it is set, `elected` whether
/// the lane takes [`DRAFT_VOCAB`] unpinned, `tail` the added ids a draft reads
/// beside the prefix. A pin that is no count of ids, or a cut that leaves no id
/// of the `vocab` out, is an error, never another cut.
fn draft_cut(pin: Option<&str>, elected: bool, tail: usize, vocab: usize) -> Result<usize, String> {
    let leaves_some = |p: usize| p.saturating_add(tail) < vocab;
    let Some(v) = pin.filter(|v| !v.is_empty()) else {
        return Ok(if elected && leaves_some(DRAFT_VOCAB) {
            DRAFT_VOCAB
        } else {
            0
        });
    };
    match v.parse::<usize>() {
        Ok(p) if p == 0 || leaves_some(p) => Ok(p),
        Ok(p) => Err(format!(
            "PADDOCK_Q38FN_DRAFT_VOCAB={p}: with the {tail} added ids the draft vocabulary \
             leaves none of the {vocab} out (0 drafts over all of them)"
        )),
        Err(_) => Err(format!(
            "PADDOCK_Q38FN_DRAFT_VOCAB={v:?} is not a count of ids"
        )),
    }
}
/// Most ids past the prefix a slot's draft also picks among (`Seen`), first
/// come: whole agentic transcripts of 50K - 160K tokens held 700 - 2600.
const SEEN_CAP: usize = 4096;

/// The draft's second vocabulary: per slot, the ids past `Mtp::draft_prefix`
/// its token stream has held. Merge order puts the names, words and markup a
/// conversation repeats past the prefix - "bash", "Hmm", most words of other
/// languages - and on agentic transcripts 7 to 8 % of the model's tokens lay
/// there, four in five of them seen earlier in their sequence. A draft step
/// picks the best of the prefix and these (`GpuExecutor::bf16_draft_seen`),
/// reading 4 KB of head a seen id where the whole vocabulary reads 1 GB.
struct Seen {
    host: Vec<SeenIds>,
    /// `[slots, SEEN_CAP]`, and each slot's count
    ids: CudaSlice<u32>,
    cnt: CudaSlice<u32>,
    /// a draft step's rows' slots, and the rows' seen ids' logits
    /// `[slots, SEEN_CAP]`
    rows: CudaSlice<u32>,
    ext: CudaSlice<f32>,
}

/// One slot's half of `Seen` on the host.
#[derive(Default)]
struct SeenIds {
    /// ascending
    ids: Vec<u32>,
    /// the stream entries read into `ids`
    read: usize,
    /// the device holds `ids`
    uploaded: bool,
}

impl SeenIds {
    /// Reads what `stream` (its 2-entry priming first) gained since the last
    /// call: its ids in `prefix..vocab`, the first `SEEN_CAP` of them. One
    /// shorter than what was read is a sequence whose start went unannounced,
    /// read afresh.
    fn follow(&mut self, stream: &[i64], prefix: usize, vocab: usize) {
        if stream.len() < self.read {
            *self = Self::default();
        }
        for &t in stream.get(self.read.max(2)..).unwrap_or(&[]) {
            if self.ids.len() >= SEEN_CAP {
                break;
            }
            let Ok(id) = u32::try_from(t) else { continue };
            if !(prefix..vocab).contains(&(id as usize)) {
                continue;
            }
            if let Err(at) = self.ids.binary_search(&id) {
                self.ids.insert(at, id);
                self.uploaded = false;
            }
        }
        self.read = stream.len();
    }
}

impl Seen {
    fn new(e: &GpuExecutor, slots: usize) -> Result<Self, GpuError> {
        Ok(Seen {
            host: (0..slots).map(|_| SeenIds::default()).collect(),
            ids: e.alloc_u32(slots * SEEN_CAP)?,
            cnt: e.alloc_u32(slots)?,
            rows: e.alloc_u32(slots)?,
            ext: e.alloc(slots * SEEN_CAP)?,
        })
    }

    /// The slot's sequence is gone: nothing of it counts as seen.
    fn forget(&mut self, slot: usize) {
        self.host[slot] = SeenIds::default();
    }

    /// A draft step's rows are `slots`' (row j drafts for `slots[j]`): read
    /// what each one's token stream gained since the last step into its ids,
    /// upload the ids that changed, and stage the rows' slots. Returns the
    /// most ids a row has (0: no row has any).
    fn stage(
        &mut self,
        e: &GpuExecutor,
        streams: &[Vec<i64>],
        slots: &[usize],
        prefix: usize,
        vocab: usize,
    ) -> Result<usize, GpuError> {
        let mut n_max = 0;
        for &s in slots {
            let h = &mut self.host[s];
            h.follow(&streams[s], prefix, vocab);
            if !h.uploaded {
                if !h.ids.is_empty() {
                    e.upload_u32_at(&h.ids, &mut self.ids, s * SEEN_CAP)?;
                }
                e.upload_u32_at(&[h.ids.len() as u32], &mut self.cnt, s)?;
                h.uploaded = true;
            }
            n_max = n_max.max(h.ids.len());
        }
        let rows: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
        e.upload_u32(&rows, &mut self.rows)?;
        Ok(n_max)
    }
}

pub(crate) struct Mtp {
    w: crate::gpu_model::qwen4exp::load_gguf::MtpWeights,
    /// the head block's KV, in the trunk's class: [slots, bps * 16, kv_dim],
    /// its own dense planes (the prefix cache never carries it)
    kv_k: CudaSlice<u8>,
    kv_v: CudaSlice<u8>,
    /// the head layer's own QSA indexer state, in the trunk's layout: the
    /// compressed keys on the planes' block ids `[slots * bps, 4, 128]` bf16
    /// and the raw-key ring `[slots, QSA_RING, 128]` f32. None on a pack
    /// without the QSA kernels and where `head_qsa_on` says no: the head then
    /// attends densely at any depth.
    idx: Option<(CudaSlice<half::bf16>, CudaSlice<f32>)>,
    /// the table the trunk's paged attention kernels read those planes
    /// through: page `j` of slot `s` is block `region[s] * bps + j`
    tab: CudaSlice<u32>,
    tab_host: Vec<u32>,
    bps: usize,
    /// slot -> the region of the planes its rows live in, and back: a
    /// permutation, so every slot always owns one region
    region: Vec<usize>,
    owner: Vec<usize>,
    /// per region, what it holds while its slot is idle: the released
    /// sequence's rows and tokens (see the module note on regions)
    kept: Vec<Option<Kept>>,
    /// slot holds a sequence (`mtp_begin` .. `mtp_clear`)
    live: Vec<bool>,
    /// release clock: the idle region a fresh sequence takes is the one
    /// released longest ago
    clock: u64,
    tracked: Vec<bool>,
    base: Vec<usize>,
    end: Vec<usize>,
    stash_n: Vec<usize>,
    /// trunk stream rows not yet fed: [slots, STASH_CAP, hc_width]
    stash: CudaSlice<f32>,
    /// the chain's carry: the head block's output row from the last step -
    /// one a slot for the multi-slot chain (`mtp_chain_multi`), row 0 for the
    /// per-slot one
    multi: CudaSlice<f32>,
    /// the shared draft pass's row copies, two a slot (`Copies`)
    desc: CudaSlice<u64>,
    /// The round's view under index sharing (`ChainSee`), one a chain row in
    /// the carry's order: step 0's last row's head position and, where step 0
    /// attended through the indexer (`share_qsa`), its selection `[rows, k]`
    /// and count. Every later step of the round attends to these in place of
    /// its own. `share_slots` is whose rows they are: a chain over other
    /// slots does not take them (`view_fits`).
    share_sel: CudaSlice<u32>,
    share_cnt: CudaSlice<u32>,
    share_pos: Vec<u32>,
    share_slots: Vec<u32>,
    share_qsa: bool,
    logits: CudaSlice<f32>,
    pick: CudaSlice<u32>,
    /// all zeros: the inject that makes the hyper-connection combine a plain
    /// add (its weight is 2 * sigmoid(inj / hc), exactly 1.0 at 0)
    zero_inj: CudaSlice<f32>,
    wide: Q8Wide,
    seed_chunk: usize,
    /// ...and of one that only feeds a prompt's rows (`mtp_seed`), which runs
    /// no experts
    feed_rows: usize,
    /// Draft vocabulary shortlist: the head's pick is taken over ids
    /// `[0, draft_prefix)` and the added-token tail `[vocab - draft_tail,
    /// vocab)` only, reading just those lm_head rows. 0 = the whole vocab.
    /// BPE ids are merge-ordered, so the low ids are the frequent tokens; the
    /// tail comes from the file's own token types. The draft only proposes -
    /// the verify's full-vocab argmax decides every token - so a shortlist can
    /// cost acceptance, never correctness.
    draft_prefix: usize,
    draft_tail: usize,
    /// The ids past the prefix each slot's sequence has held, which its
    /// drafts pick among too (`Seen`). None on a GGUF head, a whole-vocabulary
    /// draft, or a pack without the pick.
    seen: Option<Seen>,
    /// Scheduler hints (`Generator::spec_fuse_hint` / `spec_warm_hint`): is
    /// speculation the plan for the current width at all? Feeding this head is
    /// not free (every decode row is stashed, and every drain runs a head
    /// pass), so on a tick no round will consume, that work is pure loss.
    /// Measured at 8 live slots (2026-09-17): a k=0 tick with the head fed
    /// took 45.6 ms against ~26 ms with no head attached, which is the whole
    /// c8 margin.
    ///
    /// Default true: a backend must behave as before until the scheduler says
    /// otherwise, and the hints arrive once per tick.
    pub(super) feed: bool,
    pub(super) warm_prefills: bool,
    /// Canonical rejection sampling (PADDOCK_SPEC_RS). `None` when the arm is
    /// off, which is the default and costs nothing - the buffers below are the
    /// arm, exactly as gemma4 does it.
    pub(crate) rs: Option<RsBufs>,
    /// True for the duration of one chain that is drafting under RS: the round
    /// had draws for this slot and the buffers are primed. Per round, not per
    /// attach, because a greedy slot in an otherwise sampled tick still draws
    /// inv_t 0 and must take the argmax path.
    #[allow(dead_code)]
    pub(crate) rs_active: bool,
}

/// A released sequence's head rows: positions `[base, end)` of `tokens`, at
/// rows `0..end - base` of its region. Row `p` read the token at `p + 1`, so
/// a sequence that takes them back must match `tokens` through its resume
/// point.
struct Kept {
    tokens: Vec<u32>,
    base: usize,
    end: usize,
    /// `Mtp::clock` at release
    at: u64,
}

/// Canonical-RS device state for the Flash-Next head.
///
/// Why this exists: the chain's picks are device argmaxes, so a slot sampling
/// at temperature > 0 cannot take them without changing the emitted
/// distribution - which is why `service::run_batched`'s greedy gate sends every
/// sampled request down the dense path, and why this family measured 29.3 tok/s
/// on real traffic against 35+ on a greedy benchmark (2026-09-19). The fix is
/// the canonical rule: draft sampled from the drafter softmax q, accept with
/// probability min(1, p/q), recover from the residual. Same emitted
/// distribution as sampling without a drafter - lossless, not an approximation.
///
/// The q-store holds the fp16 exp mass of each chain row so the verify's
/// resolve can read q back for the row it is accepting against; `qsum` carries
/// the exact f32 normalizer, and 0 there marks a greedy (argmax) row so mixed
/// greedy/sampled rounds resolve correctly in one pass.
// Fields are read by the batched chain and the verify resolve, which land with
// the async round (see the module note on `rs_active`); allow until then so the
// arm can be reviewed and built in isolation.
#[allow(dead_code)]
pub(crate) struct RsBufs {
    /// [MTP_MAX_DRAFT, rows, vocab] fp16 exp mass: q of each chain row
    pub(crate) qstore: CudaSlice<u16>,
    /// exact f32 sums of the stored rows; 0 marks a greedy (argmax) row
    pub(crate) qsum: CudaSlice<f32>,
    /// per-chain-row 1/T for the draft draw (0 = argmax)
    pub(crate) invt: CudaSlice<f32>,
    /// [k, rows] per-step draft-draw uniforms, from the slot's own seed stream
    pub(crate) uplane: CudaSlice<f32>,
    /// device chain-step counter (reset per round, +1 per step)
    pub(crate) step: CudaSlice<u32>,
    /// verify-resolve params, 8 u32 words per drafted row
    pub(crate) par: CudaSlice<u32>,
}

/// Drafted-row ceiling the RS resolve param buffer is sized for. The service's
/// row budget is 32 on this family and a chunk is at most `VERIFY_MAX_CHUNK`,
/// so 256 is an order of magnitude of headroom.
#[allow(dead_code)]
pub(crate) const RS_PAR_ROWS: usize = 256;

/// PADDOCK_SPEC_RS=1 arms canonical rejection sampling. Off by default: the
/// arm is new on this arch (2026-09-19) and has not been through a
/// distribution-equivalence gate here, so it must be asked for by name.
#[allow(dead_code)]
pub(crate) fn spec_rs_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_SPEC_RS").is_some())
}

/// Whether a released sequence keeps its head rows and a resume looks for
/// them. Elected where it was measured (`elected_on`): on another board every
/// resume starts its head cold, as it did. In a development build
/// `PADDOCK_Q4X_MTP_NO_KEEP=1` does that anywhere (the A/B arm of the
/// regions).
fn keep_on(e: &GpuExecutor) -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::super::elected_on(e, "keep")
        && *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_MTP_NO_KEEP").is_none())
}

/// Whether a chain's steps attend to what step 0 attended (`ChainSee`).
/// Elected where it was measured (`elected_on`): on another board every step
/// selects and attends on its own, its tail running up to its own row, as it
/// did. In a development build `PADDOCK_Q4X_MTP_NO_SHARE=1` does that anywhere
/// (the A/B arm).
fn share_on(e: &GpuExecutor) -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::super::elected_on(e, "share")
        && *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_MTP_NO_SHARE").is_none())
}

/// `PADDOCK_Q4X_DRAFT_NO_SEEN=1`: a draft picks over the prefix alone, as it
/// did before it took its sequence's own ids too (the A/B arm of `Seen`).
fn seen_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_DRAFT_NO_SEEN").is_none())
}

/// Whether the head keeps an indexer of its own (`Mtp::idx`). Elected where
/// it was measured (`elected_on`): another board's head attends to every row
/// at any depth, as it did. In a development build `PADDOCK_Q4X_MTP_DENSE=1`
/// does that anywhere (the A/B arm).
fn head_qsa_on(e: &GpuExecutor) -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::super::elected_on(e, "share")
        && *V.get_or_init(|| paddock_models::dev_var_os!("PADDOCK_Q4X_MTP_DENSE").is_none())
}

/// Head rows a resume can take back (`Regions::donor`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Donor {
    region: usize,
    base: usize,
    end: usize,
    /// kept by a released sequence, not live in another slot
    idle: bool,
}

/// What the choice of a slot's region reads of the head (`Mtp`'s fields of
/// the same names): the regions' bookkeeping without their planes.
struct Regions<'a> {
    region: &'a [usize],
    owner: &'a [usize],
    live: &'a [bool],
    base: &'a [usize],
    end: &'a [usize],
    kept: &'a [Option<Kept>],
}

impl Mtp {
    fn regions(&self) -> Regions<'_> {
        Regions {
            region: &self.region,
            owner: &self.owner,
            live: &self.live,
            base: &self.base,
            end: &self.end,
            kept: &self.kept,
        }
    }
}

/// Where a sequence that begins at `start` puts its head rows, given the
/// donor a resume found ([`Regions::donor`]), the rows past `start` a kept
/// one may hold and still be the conversation that resumes (`slack`,
/// [`fork_slack`]) and the idle region it would take beside a region
/// (`idle`, [`Regions::idle_region`]): the region, the donor whose shared
/// rows it copies in, and the first row it then holds.
fn place(
    donor: Option<Donor>,
    start: usize,
    slack: usize,
    idle: impl Fn(Option<usize>) -> usize,
) -> (usize, Option<Donor>, usize) {
    match donor {
        None => (idle(None), None, start),
        // the conversation that resumes: its region, as it is
        Some(d) if d.idle && d.end.saturating_sub(start) <= slack => (d.region, None, d.base),
        // a fork, or a live sequence's rows: copy the shared rows into an
        // idle region, so the sequence they came from keeps its own
        Some(d) => match idle(Some(d.region)) {
            r if r != d.region => (r, Some(d), d.base),
            // no idle region beside the donor's: that one is then the slot's
            // own, with a kept sequence in it, and is taken whole
            r => {
                debug_assert!(d.idle);
                (r, None, d.base)
            }
        },
    }
}

impl Regions<'_> {
    /// The region whose rows a resume of `ids` at `start` can take: its
    /// sequence matches `ids` through position `start` (row `start - 1`
    /// read the token there) and its rows cover `[base, start)`, or all of it
    /// but the stash the sequence ended with. Those last rows were never fed:
    /// the region holds there what was written last, a chain's drafts or
    /// another sequence's rows, and drafts that attend to them lose some aim;
    /// without the region the whole reply would be drafted blind to the
    /// conversation. The lowest `base` wins, then a kept sequence over a live
    /// one, then the newest. `picture` says which live slots hold a picture
    /// sequence: none of those is a donor, as no kept sequence is one
    /// (`mtp_clear`).
    fn donor(
        &self,
        stream: &[Vec<i64>],
        picture: impl Fn(usize) -> bool,
        start: usize,
        ids: &[u32],
    ) -> Option<Donor> {
        let want = &ids[..=start];
        let mut best: Option<(usize, bool, u64, Donor)> = None;
        for (r, &s) in self.owner.iter().enumerate() {
            let (d, at) = if self.live[s] {
                // its rows read spliced embeddings, which the ids do not name
                if picture(s) {
                    continue;
                }
                let d = Donor {
                    region: r,
                    base: self.base[s],
                    end: self.end[s],
                    idle: false,
                };
                (d, 0)
            } else if let Some(k) = &self.kept[r] {
                let d = Donor {
                    region: r,
                    base: k.base,
                    end: k.end,
                    idle: true,
                };
                (d, k.at)
            } else {
                continue;
            };
            if d.base >= start || d.end + STASH_CAP < start {
                continue;
            }
            let key = (start - d.base, d.idle, at);
            if best.as_ref().is_some_and(|b| (b.0, b.1, b.2) >= key) {
                continue;
            }
            let same = if self.live[s] {
                let toks = stream[s].get(2..).unwrap_or(&[]);
                toks.len() > start
                    && toks[..=start]
                        .iter()
                        .zip(want)
                        .all(|(&a, &b)| a == b as i64)
            } else {
                self.kept[r]
                    .as_ref()
                    .is_some_and(|k| k.tokens.len() > start && k.tokens[..=start] == *want)
            };
            if same {
                best = Some((key.0, key.1, key.2, d));
            }
        }
        best.map(|b| b.3)
    }

    /// The idle region `slot` should take when it takes no sequence's rows
    /// whole: an empty one, else the one released longest ago - never
    /// `not` (a donor being copied from). `slot`'s own region is idle here,
    /// so this answers it when nothing else is.
    fn idle_region(&self, slot: usize, not: Option<usize>) -> usize {
        (0..self.owner.len())
            .filter(|&r| !self.live[self.owner[r]] && Some(r) != not)
            .min_by_key(|&r| self.kept[r].as_ref().map_or(0, |k| k.at))
            .unwrap_or(self.region[slot])
    }
}

/// The books of [`Mtp::bind`]: `slot` takes region `r` and the slot that
/// owned `r` takes `slot`'s old one, in `region` (a slot's region), `owner`
/// (a region's slot) and the two slots' `bps` rows of the table `tab` (a
/// region's blocks, in order). False where `slot` has `r` already.
fn swap_regions(
    region: &mut [usize],
    owner: &mut [usize],
    tab: &mut [u32],
    bps: usize,
    slot: usize,
    r: usize,
) -> bool {
    let (old, other) = (region[slot], owner[r]);
    if old == r {
        return false;
    }
    region[slot] = r;
    owner[r] = slot;
    region[other] = old;
    owner[old] = other;
    for s in [slot, other] {
        let first = region[s] * bps;
        for (j, b) in tab[s * bps..(s + 1) * bps].iter_mut().enumerate() {
            *b = (first + j) as u32;
        }
    }
    true
}

impl Mtp {
    /// Give `slot` region `r`: the (idle) slot that owned `r` takes `slot`'s
    /// old region, and both slots' rows of the head's table follow.
    fn bind(&mut self, e: &GpuExecutor, slot: usize, r: usize) -> Result<(), GpuError> {
        let (region, owner) = (&mut self.region, &mut self.owner);
        if !swap_regions(region, owner, &mut self.tab_host, self.bps, slot, r) {
            return Ok(());
        }
        e.upload_u32(&self.tab_host, &mut self.tab)
    }
}

impl Qwen4ExpGpu {
    /// The scheduler-side half of Qwen4's width cap (`spec_live_cap`), elected
    /// at batch enable - after the head attached, before the serve loop reads
    /// either value: a round budget of 64 rows (depth 1 at 32 live slots, two
    /// rows a slot; 96 and depth 2 where such a walk still runs on the batched
    /// tick's kernels, `VERIFY_DECODE_ROWS`) and the device-plans gate at 32, which is also what lets
    /// the prefill warm hint seed the head for every slot of a wide burst.
    /// Without the second, slots admitted past 8 live never had their head fed
    /// and rode every round cold. Explicit env always wins.
    pub(super) fn elect_spec_width(&self) {
        if !self.cfg.qwen4 || self.mtp.is_none() {
            return;
        }
        let live = super::super::q4x_spec_live_max();
        let per = if self.verify_wide(live, 3 * live) {
            3
        } else {
            2
        };
        if std::env::var_os("PADDOCK_SPEC_MAX_ROWS").is_none() {
            crate::envset::set_env("PADDOCK_SPEC_MAX_ROWS", &(per * live).max(32).to_string());
        }
        if std::env::var_os("PADDOCK_QWEN35_SPEC_PLANS_LIVE_MAX").is_none() {
            crate::envset::set_env("PADDOCK_QWEN35_SPEC_PLANS_LIVE_MAX", &live.to_string());
        }
    }

    /// Attach a MTP head off a GGUF (`--mtp`): a sideloaded head file
    /// (unsloth's Flash-Next UD exports strip the in-file block) or the
    /// model's own GGUF when it carries the head; a safetensors checkpoint
    /// that carries its own takes `attach_mtp_in_file` instead.
    pub fn attach_mtp(&mut self, path: &Path) -> Result<(), GpuModelError> {
        if !matches!(*self.st, PleSource::Gguf { .. }) {
            return Err(GpuModelError::Unsupported(
                "a sideloaded qwen4exp MTP head attaches to the GGUF lane only; the \
                 safetensors lane carries its own under mtp.*"
                    .into(),
            ));
        }
        Self::mtp_precheck(&self.exec)?;
        let map = MappedGguf::open(path)
            .map_err(|e| GpuModelError::Unsupported(format!("MTP head {}: {e}", path.display())))?;
        let before = self.exec.settled_mem_used();
        let w = crate::gpu_model::qwen4exp::load_gguf::load_mtp(&self.exec, &map, &self.cfg)?;
        drop(map);
        self.attach_mtp_weights(w, before, &path.display().to_string())
    }

    /// Attach the head the checkpoint ships (`mtp.*`), safetensors lane.
    ///
    /// Called at load when the config declares one, so speculation is simply
    /// available on such a checkpoint - no `--mtp`, nothing for an operator to
    /// know. Before this the weights loaded not at all and the serve decoded
    /// dense with a resident-but-unused drafter, which is exactly the silent
    /// class the load-time warning in `service::run_batched` now names.
    pub fn attach_mtp_in_file(&mut self) -> Result<(), GpuModelError> {
        let PleSource::St(st) = &*self.st else {
            return Err(GpuModelError::Unsupported(
                "the in-file qwen4exp MTP head is a safetensors-lane feature".into(),
            ));
        };
        Self::mtp_precheck(&self.exec)?;
        let before = self.exec.settled_mem_used();
        let w = crate::gpu_model::qwen4exp::load::load_mtp_st(&self.exec, st, &self.cfg)?;
        self.attach_mtp_weights(w, before, "in-file (mtp.*)")
    }

    /// Does this checkpoint carry its own MTP block? `text_config.mtp_num_
    /// hidden_layers` declares it for safetensors, `nextn_predict_layers` for
    /// a GGUF (Qwen4's quants keep it as their last block, which
    /// [`Self::attach_mtp`] on the model's own path reads; Flash-Next's UD
    /// exports stripped it).
    pub fn has_in_file_mtp(&self) -> bool {
        self.cfg.mtp_layers > 0
    }

    /// The pack entries a draft chain cannot run without.
    fn mtp_precheck(exec: &Arc<GpuExecutor>) -> Result<(), GpuModelError> {
        if !exec.has_argmax_rows() {
            return Err(GpuModelError::Unsupported(
                "kernel pack has no argmax_rows - the draft chain needs it".into(),
            ));
        }
        Ok(())
    }

    /// Seat a loaded head: its KV, the chain scratch and the draft shortlist.
    /// Shared by both lanes so a head is the same resident object however it
    /// arrived.
    fn attach_mtp_weights(
        &mut self,
        w: crate::gpu_model::qwen4exp::load_gguf::MtpWeights,
        before: Option<u64>,
        src: &str,
    ) -> Result<(), GpuModelError> {
        let (c, e) = (&self.cfg, &self.exec);
        let (slots, t) = (self.slots, self.max_tokens);
        // whole pages per region, so region r's block r * bps + j is exactly
        // row r * bps * 16 + pos
        let bps = super::super::pages::blocks_per_slot(t);
        let kv_bytes =
            slots * bps * crate::kv_pool::BLOCK_TOKENS * c.n_kv_heads * c.head_dim * KV().bytes();
        // the head's seat: Q8_0 (a GGUF head, a transcoded FP8 one) or the
        // 128x128 FP8 tile
        let (q8, f8) = match &w.layer.moe.seats {
            crate::gpu_model::qwen4exp::ExpertSeats::F8g { .. } => (false, true),
            _ => (true, false),
        };
        // The head's own sorted scratch covers its narrow passes; a prompt
        // seeds in passes as wide as the trunk's walk when the trunk's scratch
        // carries this seat's kind (head_block borrows it): every pass
        // re-streams the head's experts, so 256-row passes cost a 4K walk
        // ~45 ms of seeding against ~15 in one
        let (tq8, tf8) = super::moe_q8::wide_kinds(self.layers.iter().map(|l| &l.moe.seats));
        let share = self.trunk_wide.is_some() && (!q8 || tq8) && (!f8 || tf8);
        // `PADDOCK_Q4X_MTP_SEED=<rows>` pins the pass width (A/B)
        let seed = paddock_models::dev_var!("PADDOCK_Q4X_MTP_SEED")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&r| r > 0 && (share || r <= SEED_CHUNK))
            .unwrap_or(if share { self.walk_rows } else { SEED_CHUNK })
            .min(if share { self.walk_rows } else { SEED_CHUNK })
            .min(t);
        // Fed rows run none of them, so where they take a prompt walk's
        // kernels the whole walk's go at once: 2048 rows in passes of 256 were
        // 2.1 ms on two RTX PRO 6000, a thirtieth of the prompt.
        let feed = match DenseStage::feeds_narrowed(e, &w.head_mix.down) {
            true => self.walk_rows.min(t).max(seed),
            false => seed,
        };
        let wide = Q8Wide::new(e, c, SEED_CHUNK.min(t), q8, f8)?;
        // The added-token tail: the trailing run of non-normal token types
        // (control / user-defined) above the BPE ids - 276 on this tokenizer.
        let draft_tail = match &*self.st {
            PleSource::Gguf { map, .. } => {
                match map.gguf().metadata.get("tokenizer.ggml.token_type") {
                    Some(paddock_models::gguf::Value::Array(tt)) => tt
                        .iter()
                        .rev()
                        .take_while(|t| t.as_u64() != Some(1))
                        .count(),
                    _ => 0,
                }
            }
            // safetensors shards carry no token types: no tail, so on that
            // lane a control token is a draft only once its sequence has held
            // it (`Seen`)
            PleSource::St(_) => 0,
        };
        // in a development build PADDOCK_Q38FN_DRAFT_VOCAB=<prefix ids> moves
        // the cut (see `DRAFT_VOCAB`)
        let pin = paddock_models::dev_var_os!("PADDOCK_Q38FN_DRAFT_VOCAB")
            .map(|v| v.to_string_lossy().into_owned());
        let elected = self.cfg.qwen4 && self.nvf4_lane;
        let draft_prefix = draft_cut(pin.as_deref(), elected, draft_tail, c.vocab)
            .map_err(GpuModelError::Unsupported)?;
        if draft_prefix > 0 {
            eprintln!(
                "[q4x-mtp] draft vocabulary shortlist: ids [0, {draft_prefix}) + tail {draft_tail} of {}",
                c.vocab
            );
        }
        // and each sequence's own ids past the prefix (`Seen`), where the
        // prefix is a row range of a bf16 head and the pack carries the pick
        let seen = (draft_prefix > 0
            && draft_tail == 0
            && seen_on()
            && e.has_bf16_draft_seen()
            && matches!(&self.lm_head, DensePlane::Bf16(_) | DensePlane::Dual { .. }))
        .then(|| Seen::new(e, slots))
        .transpose()?;
        if seen.is_some() {
            eprintln!(
                "[q4x-mtp] draft vocabulary: and each sequence's own ids past the shortlist, \
                 up to {SEEN_CAP} a slot"
            );
        }
        // The head layer is a QSA layer like the trunk's (its own indexer is
        // in the checkpoint, `mtp.layers.0.self_attn.indexer.*`): past the
        // indexer's 2048-token budget it attends to its selection, not to
        // every row, so it keeps the trunk's index state for its own rows.
        let idx = if self.qsa_ready && head_qsa_on(e) {
            let blocks = slots * bps * super::super::pages::IDX_ROWS_PER_PAGE;
            Some((
                e.stream_alloc_bf16(blocks * c.idx_head_dim)?,
                e.alloc(slots * QSA_RING * c.idx_head_dim)?,
            ))
        } else {
            None
        };
        // the chain's shared selections (`ChainSee`): one a slot
        let idx_k = if idx.is_some() {
            c.idx_budget / c.idx_compress
        } else {
            0
        };
        let m = Mtp {
            w,
            kv_k: e.alloc_u8(kv_bytes)?,
            kv_v: e.alloc_u8(kv_bytes)?,
            idx,
            tab: super::super::pages::identity_table(e, slots, bps)?,
            tab_host: (0..(slots * bps).max(1) as u32).collect(),
            bps,
            region: (0..slots).collect(),
            owner: (0..slots).collect(),
            kept: (0..slots).map(|_| None).collect(),
            live: vec![false; slots],
            clock: 0,
            tracked: vec![false; slots],
            base: vec![0; slots],
            end: vec![0; slots],
            stash_n: vec![0; slots],
            stash: e.alloc(slots * STASH_CAP * c.hc_width())?,
            multi: e.alloc(slots * c.hc_width())?,
            desc: e.alloc_u64(3 * 2 * slots)?,
            share_sel: e.alloc_u32(if idx_k > 0 { slots * idx_k } else { 1 })?,
            share_cnt: e.alloc_u32(slots.max(1))?,
            share_pos: Vec::new(),
            share_slots: Vec::new(),
            share_qsa: false,
            // one row a slot: `mtp_draft_multi` picks for every slot at once
            logits: e.alloc(slots * c.vocab)?,
            pick: e.alloc_u32(slots)?,
            zero_inj: e.alloc(feed.max(STASH_CAP) * c.hc_count)?,
            wide,
            seed_chunk: seed,
            feed_rows: feed,
            draft_prefix,
            draft_tail,
            seen,
            feed: true,
            warm_prefills: true,
            rs_active: false,
            // Parked, deliberately, and it must stay parked until the verify
            // resolve below exists.
            //
            // `supports_spec_rs` answers from this field, and the service
            // stashes per-slot chain draws exactly when that answers true. A
            // backend that claimed the arm without a `spec_rs_resolve` in its
            // verify would take sampled rounds it resolves with the greedy
            // accept-while-match rule - silently emitting the wrong
            // distribution, which is worse than declining.
            //
            // It also turned out not to be the lever this family needs first.
            // `pd_draft_rs`/`pd_spec_rs_resolve` buy the broad-distribution
            // headroom (sum min(p,q) vs p(argmax q)) and need sampled drafts
            // with a real q, which forces the chain to be batched across slots
            // (the kernel is one CTA per chain row, q at
            // `[step*rmax + row]`). But the resolve's own `qsum == 0` arm is
            // the point-mass rule, and `service`'s Phase 2b-dev already runs
            // exact rejection sampling against deterministic argmax drafts
            // through `forward_spec_batch_plans` - which is what actually
            // unblocks temperature > 0 traffic here, at a fraction of the work.
            // So: plans path first, canonical RS after, and this stays None.
            rs: None,
        };
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let held = match (before, self.exec.settled_mem_used()) {
            (Some(b), Some(a)) => a.saturating_sub(b),
            _ => 0,
        };
        tracing::info!(
            source = %src,
            resident_gib = gib(held),
            head_kv_gib = gib(2 * kv_bytes as u64),
            "qwen4exp MTP head attached"
        );
        eprintln!(
            "[q4x-mtp] head attached ({}): {:.2} GiB resident incl. {:.2} GiB head KV",
            src,
            gib(held),
            gib(2 * kv_bytes as u64)
        );
        self.mtp = Some(Box::new(m));
        self.seat_b12();
        self.seat_head_copy();
        Ok(())
    }

    /// The 12-bit copies of the trunk's planes and the head's own
    /// (`load::seat_b12`). They are there for the verify and the drafts, so
    /// they come with the head; `spec = "off"` (the runner's
    /// `PADDOCK_NO_SPEC`) leaves them out.
    fn seat_b12(&mut self) {
        if std::env::var_os("PADDOCK_NO_SPEC").is_some() {
            return;
        }
        let trunk = self.layers.iter_mut().flat_map(|l| l.dense_mut());
        let out = self.final_mix.dense_mut().into_iter();
        let head = self.mtp.iter_mut().flat_map(|m| {
            let w = &mut m.w;
            let glue = [&mut w.eh_e, &mut w.eh_h];
            let mix = w.head_mix.dense_mut();
            w.layer.dense_mut().into_iter().chain(glue).chain(mix)
        });
        super::super::load::seat_b12(
            &self.exec,
            trunk.chain(out).chain([&mut self.lm_head]).chain(head),
        );
    }

    /// The output head's copy (`load::seat_head_copy`) and each stream's room
    /// for its launches. The rounds that sample their rows read it and nothing
    /// else does, so it comes with the draft head as the 12-bit copies do.
    fn seat_head_copy(&mut self) {
        if std::env::var_os("PADDOCK_NO_SPEC").is_some() {
            return;
        }
        let PleSource::St(st) = &*self.st else {
            return;
        };
        super::super::load::seat_head_copy(&self.exec, st, "lm_head.weight", &mut self.lm_head);
        let mut rooms = || -> Result<(), GpuModelError> {
            self.stage.best = self.lm_head.best_room(&self.exec)?;
            self.lane
                .as_mut()
                .map_or(Ok(()), |l| l.seat_best(&self.lm_head))
        };
        if let Err(e) = rooms() {
            tracing::warn!(
                "qwen4exp: no room for the reads of the output head's copy: {e}: the rounds of a \
                 lane without one make the logits"
            );
        }
    }

    /// A prompt is about to walk into `slot` from `start` (0 = fresh); `ids`
    /// is its text, None for a picture prompt (whose head rows read spliced
    /// embeddings the ids do not name). The slot takes a region for its head
    /// rows (see the module note on regions): on a resume, the one whose
    /// sequence - kept, or live in another slot - matches `ids` through
    /// `start` and reaches furthest back, so the head starts with that
    /// sequence's rows instead of none; otherwise the idle region released
    /// longest ago, so the kept sequences a resume is likeliest to want stay.
    pub(super) fn mtp_begin(
        &mut self,
        slot: usize,
        start: usize,
        ids: Option<&[u32]>,
    ) -> Result<(), GpuModelError> {
        let slack = fork_slack(self.reply_ckpt_every());
        let (e, c) = (&self.exec, &self.cfg);
        let Some(m) = self.mtp.as_mut() else {
            return Ok(());
        };
        // a slot resumed without a release keeps nothing of its last sequence
        // (a fresh prompt's `reset_slot` has let go of it by now)
        if m.live[slot] {
            m.kept[m.region[slot]] = None;
            m.live[slot] = false;
        }
        let regions = m.regions();
        let donor = match ids {
            Some(ids) if start > 0 && ids.len() > start && keep_on(e) => {
                regions.donor(&self.stream, |s| self.mm[s].is_some(), start, ids)
            }
            _ => None,
        };
        let (target, copy, base) = place(donor, start, slack, |not| regions.idle_region(slot, not));
        // what the region kept is this slot's from here on, or nobody's if
        // the copy below fails
        m.kept[target] = None;
        m.bind(e, slot, target)?;
        if let Some(d) = copy {
            let row = c.n_kv_heads * c.head_dim * KV().bytes();
            let span = m.bps * crate::kv_pool::BLOCK_TOKENS * row;
            let n = (start - d.base) * row;
            e.copy_within(&mut m.kv_k, d.region * span, target * span, n)?;
            e.copy_within(&mut m.kv_v, d.region * span, target * span, n)?;
            // and the rows' compressed index keys, one a 4-row group on the
            // same block ids. The raw-key ring stays the slot's: a resume
            // starts on a page, so no group is open there
            if let Some((cache, _)) = m.idx.as_mut() {
                let span = m.bps * super::super::pages::IDX_ROWS_PER_PAGE * c.idx_head_dim;
                let n = (start - d.base).div_ceil(QSA_BLOCK) * c.idx_head_dim;
                e.copy_within(cache, d.region * span, target * span, n)?;
            }
        }
        if paddock_models::dev_var_os!("PADDOCK_SPEC_DEBUG").is_some() && start > 0 {
            eprintln!(
                "[q4x-mtp] slot {slot} resumes at {start}: head rows [{base}, {start}) {}",
                match (donor, copy) {
                    (None, _) => "- none kept".to_string(),
                    (Some(d), None) => format!("kept in region {}", d.region),
                    (Some(d), Some(_)) => format!(
                        "copied from region {} ({})",
                        d.region,
                        if d.idle { "a fork" } else { "live" }
                    ),
                }
            );
        }
        m.live[slot] = true;
        m.tracked[slot] = true;
        m.base[slot] = base;
        m.end[slot] = start;
        m.stash_n[slot] = 0;
        if let Some(s) = m.seen.as_mut() {
            s.forget(slot);
        }
        Ok(())
    }

    /// `slot` let go of its sequence (released, aborted or reset): its region
    /// keeps the head rows the sequence fed and the tokens they read, for a
    /// later resume to take back. Call it before the slot's stream is
    /// cleared.
    pub(super) fn mtp_clear(&mut self, slot: usize) {
        let Some(m) = self.mtp.as_mut() else {
            return;
        };
        if m.live[slot] {
            let (base, end) = (m.base[slot], m.end[slot]);
            let tokens = self.stream[slot].get(2..).unwrap_or(&[]);
            let keep =
                keep_on(&self.exec) && self.mm[slot].is_none() && end > base && tokens.len() >= end;
            m.clock += 1;
            let at = m.clock;
            let r = m.region[slot];
            m.kept[r] = keep.then(|| Kept {
                tokens: tokens.iter().map(|&t| t as u32).collect(),
                base,
                end,
                at,
            });
            m.live[slot] = false;
        }
        m.tracked[slot] = false;
        m.stash_n[slot] = 0;
        if let Some(s) = m.seen.as_mut() {
            s.forget(slot);
        }
    }

    /// Every slot let go and nothing is kept (`reset`).
    pub(super) fn mtp_reset(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.kept.iter_mut().for_each(|k| *k = None);
            m.live.iter_mut().for_each(|l| *l = false);
            m.tracked.iter_mut().for_each(|t| *t = false);
            m.stash_n.iter_mut().for_each(|n| *n = 0);
            if let Some(s) = m.seen.as_mut() {
                (0..s.host.len()).for_each(|slot| s.forget(slot));
            }
        }
    }

    /// Can `slot` draft right now, with the model at `pos`?
    pub(super) fn mtp_warm(&self, slot: usize, pos: usize) -> bool {
        self.pos[slot] == pos
            && self.mtp.as_ref().is_some_and(|m| {
                m.tracked[slot]
                    && m.stash_n[slot] >= 1
                    && m.end[slot] + m.stash_n[slot] == self.pos[slot]
            })
    }

    fn mtp_cold(m: &mut Mtp, slot: usize, why: &str) {
        if m.tracked[slot] {
            m.tracked[slot] = false;
            tracing::debug!(slot, why, "qwen4exp MTP: slot went cold");
        }
    }

    /// A prefill span just walked rows for positions `from..to` of `slot`;
    /// their streams sit in `d_h` at `row_off..`. Feed every row whose next
    /// token the prompt holds and stash the one it does not.
    pub(super) fn mtp_seed(
        &mut self,
        slot: usize,
        row_off: usize,
        from: usize,
        to: usize,
        ids: &[u32],
    ) -> Result<(), GpuModelError> {
        let hw = self.cfg.hc_width();
        // which plane the walk left its state in - read before the head's
        // passes below, which reset the flag for their own (f32) state
        let trunk16 = self.sc.h16;
        // ...and the walk's rows of it on this rank, where it dealt them out
        let me = self.exec.tp().map_or(0, |l| l.at.rank);
        let here = |sc: &Scratch| sc.dealt.get(me).map_or(0, |r| r.start);
        let (known, seed) = {
            let Some(m) = self.mtp.as_mut() else {
                return Ok(());
            };
            // The eager warm the scheduler's `spec_warm_hint` governs: seeding
            // a prompt whose width will not speculate is prefill cost for a
            // round that never comes.
            if !m.warm_prefills || !m.tracked[slot] || to <= from {
                return Ok(());
            }
            if m.stash_n[slot] != 0 || m.end[slot] != from {
                tracing::debug!(
                    slot,
                    end = m.end[slot],
                    stash = m.stash_n[slot],
                    from,
                    to,
                    "qwen4exp MTP: prefill span out of step"
                );
                Self::mtp_cold(m, slot, "prefill span out of step");
                return Ok(());
            }
            let n = to - from;
            let known = if to < ids.len() { n } else { n - 1 };
            if known < n {
                // before any head pass: a pass rewrites d_h from row 0
                let (e, last, at) = (&self.exec, row_off + n - 1, slot * STASH_CAP * hw);
                let owner = self.sc.dealt.iter().position(|r| r.contains(&last));
                if owner.is_none_or(|r| r == me) {
                    let from = (last - here(&self.sc)) * hw;
                    h_rows_out(e, &self.sc, trunk16, from, &mut m.stash, at, hw)?;
                }
                if let Some(owner) = owner {
                    // the rank that keeps the row hands it to the others
                    let Scratch {
                        d_part,
                        d_xn,
                        dealt,
                        ..
                    } = &mut self.sc;
                    let row = |r| if r == owner { 0..1 } else { 1..1 };
                    let rows: Vec<_> = (0..dealt.len()).map(row).collect();
                    if owner == me {
                        e.copy_region(&m.stash, at, d_part, 0, hw)?;
                    }
                    e.tp_spread(d_part, d_xn, &rows, hw, TpWire::F32)?;
                    e.copy_region(d_xn, 0, &mut m.stash, at, hw)?;
                }
            }
            (known, m.feed_rows)
        };
        let mut done = 0;
        while done < known {
            let len = (known - done).min(seed);
            let run = row_off + done..row_off + done + len;
            // the pass's rows on every rank, and mine of them
            let clip = |r: &Range<usize>| {
                let at = r.start.clamp(run.start, run.end);
                at - run.start..r.end.clamp(at, run.end) - run.start
            };
            let deal: Vec<_> = self.sc.dealt.iter().map(clip).collect();
            let mine = deal.get(me).cloned().unwrap_or(0..len);
            // This chunk's rows are still intact: each earlier pass wrote d_h
            // rows [0, its own len), all below this chunk's offset.
            if !mine.is_empty() {
                let (at, n) = (
                    (run.start + mine.start - here(&self.sc)) * hw,
                    mine.len() * hw,
                );
                let Scratch {
                    d_h, d_h16, d_gate, ..
                } = &mut self.sc;
                match d_h16.as_ref().filter(|_| trunk16) {
                    Some(p) => self.exec.q4x_hc_widen_h16(p, at, d_gate, 0, n)?,
                    None => self.exec.copy_region(d_h, at, d_gate, 0, n)?,
                }
            }
            let toks = &ids[from + done + 1..from + done + len + 1];
            self.mtp_pass(slot, from + done, toks, false, false, deal)?;
            done += len;
        }
        // the walk's next prompt, if it has one, is read where this one was
        self.sc.h16 = trunk16;
        let m = self.mtp.as_mut().expect("tracked above");
        m.end[slot] = from + known;
        m.stash_n[slot] = to - from - known;
        Ok(())
    }

    /// A decode tick advanced `rows` (row j of `d_h` is `rows[j]`'s slot).
    pub(super) fn mtp_note_rows(&mut self, rows: &[(usize, u32)]) -> Result<(), GpuModelError> {
        let hw = self.cfg.hc_width();
        let Some(m) = self.mtp.as_mut() else {
            return Ok(());
        };
        // Not speculating at this width: stop stashing. The slots then fall
        // out of step with their stash and `mtp_note_rows` marks them cold on
        // the tick feeding resumes, which is the same self-healing path a
        // dense interlude already used - a cold slot drafts nothing until its
        // next prompt seeds it, and that is the documented trade for the ticks
        // this saves (see the `feed` field).
        if !m.feed {
            return Ok(());
        }
        for (j, &(sl, _)) in rows.iter().enumerate() {
            if !m.tracked[sl] {
                continue;
            }
            let p = self.pos[sl] - 1;
            if m.end[sl] + m.stash_n[sl] != p || m.stash_n[sl] >= STASH_CAP {
                Self::mtp_cold(m, sl, "decode row out of step");
                continue;
            }
            h_rows_out(
                &self.exec,
                &self.sc,
                self.sc.h16,
                j * hw,
                &mut m.stash,
                (sl * STASH_CAP + m.stash_n[sl]) * hw,
                hw,
            )?;
            m.stash_n[sl] += 1;
        }
        Ok(())
    }

    /// A verify round committed `c` rows of `slot` from position `pos`; their
    /// streams sit in `d_h` at `off..`. The copy goes on `cp`, which the
    /// commit runs before anything reads the stash.
    pub(super) fn mtp_note_verify(
        &mut self,
        slot: usize,
        off: usize,
        pos: usize,
        c: usize,
        cp: &mut super::spec::Copies,
    ) -> Result<(), GpuModelError> {
        let hw = self.cfg.hc_width();
        let Some(m) = self.mtp.as_mut() else {
            return Ok(());
        };
        if !m.tracked[slot] {
            return Ok(());
        }
        if m.end[slot] + m.stash_n[slot] != pos || m.stash_n[slot] + c > STASH_CAP {
            tracing::debug!(
                slot,
                end = m.end[slot],
                stash = m.stash_n[slot],
                pos,
                c,
                "qwen4exp MTP: verify rows out of step"
            );
            Self::mtp_cold(m, slot, "verify rows out of step");
            return Ok(());
        }
        cp.add(
            &self.exec,
            &self.sc.d_h,
            off * hw,
            &mut m.stash,
            (slot * STASH_CAP + m.stash_n[slot]) * hw,
            c * hw,
        )?;
        m.stash_n[slot] += c;
        Ok(())
    }

    /// Feed the stash of every slot that dense ticks have filled past
    /// `FLUSH_AT`. Reuses the walk's scratch: call it after a tick's outputs
    /// are read.
    pub(super) fn mtp_flush(&mut self) -> Result<(), GpuModelError> {
        let due: Vec<usize> = match self.mtp.as_ref() {
            // the drain is where the head PASS happens - the expensive half of
            // feeding, and the half a non-speculating width must not pay
            Some(m) if !m.feed => return Ok(()),
            Some(m) => (0..self.slots)
                .filter(|&s| m.tracked[s] && m.stash_n[s] >= FLUSH_AT)
                .collect(),
            None => return Ok(()),
        };
        for slot in due {
            self.mtp_drain(slot)?;
        }
        Ok(())
    }

    /// Feed every stashed row but the newest (its next token is not known).
    fn mtp_drain(&mut self, slot: usize) -> Result<(), GpuModelError> {
        let hw = self.cfg.hc_width();
        let (end, f) = {
            let m = self.mtp.as_ref().expect("flush checked");
            (m.end[slot], m.stash_n[slot] - 1)
        };
        if f == 0 {
            return Ok(());
        }
        if self.stream[slot].len() < 2 + end + f + 1 {
            let m = self.mtp.as_mut().expect("flush checked");
            Self::mtp_cold(m, slot, "token stream behind the stash");
            return Ok(());
        }
        let toks: Vec<u32> = (end + 1..=end + f)
            .map(|p| self.stream[slot][2 + p] as u32)
            .collect();
        {
            let m = self.mtp.as_mut().expect("flush checked");
            let Mtp { stash, multi, .. } = &mut **m;
            let at = slot * STASH_CAP * hw;
            self.exec
                .copy_region(stash, at, &mut self.sc.d_gate, 0, f * hw)?;
            // the newest row moves to the front, through the chain carry (no
            // chain is in flight between ticks)
            self.exec.copy_region(stash, at + f * hw, multi, 0, hw)?;
            self.exec.copy_region(multi, 0, stash, at, hw)?;
        }
        self.mtp_pass(slot, end, &toks, false, false, Vec::new())?;
        let m = self.mtp.as_mut().expect("flush checked");
        m.end[slot] = end + f;
        m.stash_n[slot] = 1;
        Ok(())
    }

    /// Up to `k` drafts for `slot`, whose next token (not yet walked) is
    /// `pending` at position `pos`. Empty when the slot is not warm.
    pub(super) fn mtp_draft(
        &mut self,
        slot: usize,
        pending: u32,
        k: usize,
    ) -> Result<Vec<u32>, GpuModelError> {
        let pos = self.pos[slot];
        if !self.mtp_warm(slot, pos) {
            if let Some(m) = self.mtp.as_ref() {
                tracing::debug!(
                    slot,
                    pos,
                    tracked = m.tracked[slot],
                    end = m.end[slot],
                    stash = m.stash_n[slot],
                    "qwen4exp MTP: no draft, slot not warm"
                );
            }
            return Ok(Vec::new());
        }
        let k = k
            .min(MTP_MAX_DRAFT)
            .min(self.max_tokens.saturating_sub(pos + 1));
        if k == 0 {
            return Ok(Vec::new());
        }
        let hw = self.cfg.hc_width();
        let (end, sn) = {
            let m = self.mtp.as_ref().expect("warm");
            (m.end[slot], m.stash_n[slot])
        };
        // the stash rows' next tokens: committed ones, then the pending token
        let mut toks: Vec<u32> = (end + 1..pos)
            .map(|p| self.stream[slot][2 + p] as u32)
            .collect();
        toks.push(pending);
        {
            let m = self.mtp.as_ref().expect("warm");
            self.exec.copy_region(
                &m.stash,
                slot * STASH_CAP * hw,
                &mut self.sc.d_gate,
                0,
                sn * hw,
            )?;
        }
        let none = || GpuModelError::Unsupported("MTP draft pass produced no token".into());
        // each pass ends in its pick's readback, so host clocks here are
        // already synchronized - no extra sync needed to time them
        let timing = std::env::var_os("PADDOCK_Q38FN_TIMING").is_some();
        let t0 = std::time::Instant::now();
        let mut drafts = Vec::with_capacity(k);
        drafts.push(
            self.mtp_pass(slot, end, &toks, true, false, Vec::new())?
                .ok_or_else(none)?,
        );
        let d_feed = t0.elapsed();
        {
            let m = self.mtp.as_mut().expect("warm");
            m.end[slot] = pos;
            m.stash_n[slot] = 0;
        }
        for i in 1..k {
            {
                let m = self.mtp.as_ref().expect("warm");
                self.exec
                    .copy_region(&m.multi, 0, &mut self.sc.d_gate, 0, hw)?;
            }
            let prev = drafts[i - 1];
            drafts.push(
                self.mtp_pass(slot, pos - 1 + i, &[prev], true, true, Vec::new())?
                    .ok_or_else(none)?,
            );
        }
        if timing {
            let d_all = t0.elapsed();
            eprintln!(
                "[spec-draft] slot {slot} feed {sn} rows {:7.2} ms | chain {} steps {:7.2} ms",
                d_feed.as_secs_f64() * 1e3,
                k - 1,
                (d_all - d_feed).as_secs_f64() * 1e3
            );
        }
        Ok(drafts)
    }

    /// Every warm slot's depth-1 draft in ONE head pass. Slot i's fed rows
    /// and its pending token are run i; the head block walks all runs at once
    /// (the multi-slot prefill attention over the head's planes, or the decode
    /// attention when every run is one row), and the head mixer and lm_head
    /// read their weights once for all the slots' last rows, ending in one
    /// readback. Per slot `mtp_draft` read the 248K-row head and synced once
    /// per slot: at 8 live slots that was most of a round's drafting time.
    /// Same rows and same per-row math as the per-slot passes; the drafts
    /// only propose, the verify decides every token.
    pub(super) fn mtp_draft_multi(
        &mut self,
        pendings: &[(usize, u32)],
        k: usize,
    ) -> Result<Vec<Vec<u32>>, GpuModelError> {
        let mut out = vec![Vec::new(); pendings.len()];
        let hw = self.cfg.hc_width();
        // (pendings index, slot, head row p0 (= end), tokens)
        let mut items: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new();
        let mut rows = 0usize;
        // what this lane's planes hold: beside a span the decode lane's, not
        // the ones that the head was attached over
        let cap = self
            .mtp
            .as_ref()
            .map_or(0, |m| m.seed_chunk.min(self.walk_rows));
        for (i, &(slot, pending)) in pendings.iter().enumerate() {
            let pos = self.pos[slot];
            if !self.mtp_warm(slot, pos) || self.max_tokens.saturating_sub(pos + 1) == 0 {
                continue;
            }
            let m = self.mtp.as_ref().expect("warm");
            let (end, sn) = (m.end[slot], m.stash_n[slot]);
            let mut toks: Vec<u32> = (end + 1..pos)
                .map(|p| self.stream[slot][2 + p] as u32)
                .collect();
            toks.push(pending);
            if toks.len() != sn || rows + sn > cap {
                // out of the common shape: this slot drafts on its own
                out[i] = self.mtp_draft(slot, pending, k)?;
                continue;
            }
            rows += sn;
            items.push((i, slot, end, toks));
        }
        if items.is_empty() {
            return Ok(out);
        }
        let timing = std::env::var_os("PADDOCK_Q38FN_TIMING").is_some();
        let t0 = std::time::Instant::now();
        let s_n = items.len();
        let Self {
            exec: e,
            cfg: c,
            embed,
            lm_head,
            max_tokens,
            sc,
            stage,
            mtp,
            mm,
            trunk_wide,
            qsa_mode,
            stream,
            ..
        } = self;
        let m = mtp.as_mut().expect("MTP head attached");
        // stage the runs: tokens, head-relative positions, rope planes, the
        // slot vector, the stash rows into d_gate, and the run / tile tables
        let mut toks_all = Vec::with_capacity(rows);
        let mut pos = Vec::with_capacity(rows);
        let mut slots = Vec::with_capacity(rows);
        let mut rope_rows = Vec::with_capacity(rows);
        let mut runs = Vec::with_capacity(s_n);
        let mut splice = Vec::new();
        let mut off = 0;
        let mut cp = super::spec::Copies::new(e);
        for (_, slot, p0, toks) in &items {
            let (slot, p0, n) = (*slot, *p0, toks.len());
            let base = m.base[slot];
            if p0 < base || p0 - base + n > *max_tokens {
                return Err(GpuModelError::Unsupported(format!(
                    "MTP head pass: {n} rows at position {p0} (cache base {base}, {} rows)",
                    *max_tokens
                )));
            }
            let hp0 = p0 - base;
            toks_all.extend_from_slice(toks);
            pos.extend(hp0 as u32..(hp0 + n) as u32);
            slots.extend(std::iter::repeat_n(slot as u32, n));
            rope_rows.extend((hp0..hp0 + n).map(|p| (slot, p, base)));
            cp.add(
                e,
                &m.stash,
                slot * STASH_CAP * hw,
                &mut sc.d_gate,
                off * hw,
                n * hw,
            )?;
            for mut sp in super::multimodal::splices(mm[slot].as_deref(), p0 + 1, p0 + 1 + n) {
                sp.dst += off;
                splice.push(sp);
            }
            runs.push(Run {
                slot,
                off,
                len: n,
                row0: hp0,
            });
            off += n;
        }
        cp.run(e, &mut m.desc)?;
        let (rope, block) = super::multimodal::rope_planes(mm, rope_rows.into_iter(), QSA_BLOCK);
        e.upload_u32(&toks_all, &mut sc.d_tok)?;
        e.upload_u32(&pos, &mut sc.d_pos)?;
        e.upload_u32(&rope, &mut sc.d_mrope)?;
        e.upload_u32(&block, &mut sc.d_idx_bpos)?;
        e.upload_u32(&slots, &mut sc.d_slots)?;
        let one_row = runs.iter().all(|r| r.len == 1);
        if !one_row {
            let mut t_row0 = Vec::new();
            let mut t_slot = Vec::new();
            for r in &runs {
                let mut row = r.off;
                while row < r.off + r.len {
                    t_row0.push(row as u32);
                    t_slot.push(r.slot as u32);
                    row += PD_APF_TQ;
                }
            }
            e.upload_u32(&t_row0, &mut sc.d_tile_row0)?;
            e.upload_u32(&t_slot, &mut sc.d_tile_slot)?;
            let roff: Vec<u32> = runs.iter().map(|r| r.off as u32).collect();
            let rlen: Vec<u32> = runs.iter().map(|r| r.len as u32).collect();
            let rslot: Vec<u32> = runs.iter().map(|r| r.slot as u32).collect();
            e.upload_u32(&roff, &mut sc.d_run_off)?;
            e.upload_u32(&rlen, &mut sc.d_run_len)?;
            e.upload_u32(&rslot, &mut sc.d_run_slot)?;
            let mut offs = roff;
            offs.push(rows as u32);
            e.upload_u32(&offs, &mut sc.d_run_offs)?;
        }
        // one row a slot: the decode attention covers every row at its own
        // slot's keys; else the multi-slot prefill attention over the runs
        let phase = if one_row {
            Phase::DecodeBatch
        } else {
            Phase::PrefillRuns
        };
        let deepest = runs.iter().map(|r| r.row0 + r.len - 1).max().unwrap_or(0);
        let qsa = qsa_takes(m.idx.is_some(), *qsa_mode, deepest);
        let pre = head_block(
            e,
            c,
            embed,
            sc,
            stage,
            m,
            *max_tokens,
            rows,
            phase,
            &runs,
            &splice,
            true,
            qsa,
            trunk_wide.as_mut(),
            None,
        )?;
        // step 0: each slot's last row's view is its chain row's (`ChainSee`)
        if k > 1 && share_on(e) {
            let last: Vec<(usize, u32)> = runs
                .iter()
                .map(|r| (r.off + r.len - 1, (r.row0 + r.len - 1) as u32))
                .collect();
            note_shared(e, c, sc, m, &last, runs.iter().map(|r| r.slot), qsa)?;
        }
        let Mtp {
            w,
            logits,
            pick,
            multi,
            desc,
            draft_prefix,
            draft_tail,
            seen,
            ..
        } = &mut **m;
        // the head mixer and the lm_head over every slot's last row, the rows
        // gathered in one launch where the pack has the batched copy; its
        // block output -> the chain's carry row i
        let last: Vec<usize> = runs.iter().map(|r| r.off + r.len - 1).collect();
        head_mix(
            e,
            c,
            &w.head_mix,
            sc,
            stage,
            pre,
            rows,
            &last,
            Some(&mut *desc),
        )?;
        if k > 1 {
            let mut cp = super::spec::Copies::new(e);
            for (j, &r) in last.iter().enumerate() {
                cp.add(e, &sc.d_h, r * hw, multi, j * hw, hw)?;
            }
            cp.run(e, desc)?;
        }
        let row_slots: Vec<usize> = items.iter().map(|it| it.1).collect();
        let ids = draft_picks(
            e,
            c,
            lm_head,
            &sc.d_bi,
            stage,
            logits,
            pick,
            s_n,
            (*draft_prefix, *draft_tail),
            (seen.as_mut(), &row_slots, stream),
        )?;
        // fed through the pending token's row: the head now holds every row
        // below the slot's position, as `mtp_draft` leaves it
        for (j, (i, slot, p0, toks)) in items.iter().enumerate() {
            out[*i] = vec![ids[j]];
            m.end[*slot] = p0 + toks.len();
            m.stash_n[*slot] = 0;
        }
        if timing {
            eprintln!(
                "[spec-draft] {s_n} slots, {rows} rows in one head pass {:7.2} ms",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        if k > 1 {
            let chain: Vec<(usize, usize)> = items.iter().map(|it| (it.0, it.1)).collect();
            self.mtp_chain_multi(&chain, &mut out, k)?;
        }
        Ok(out)
    }

    /// Steps 2..=k of the slots `mtp_draft_multi` drafted together, one head
    /// pass a step for all of them: row j is slot j's chain carry (its head
    /// block output on the previous draft row) with that draft as its token,
    /// at the slot's next position, as `mtp_draft`'s chain step takes it; then
    /// one head mixer and lm_head pass over the rows. Per slot, a depth-3
    /// draft at 8 live slots was 24 sequential head passes, each reading the
    /// whole 248K-row head, which priced every depth past 1 out of the round.
    /// The chain stops where the shortest slot's room does.
    fn mtp_chain_multi(
        &mut self,
        items: &[(usize, usize)],
        out: &mut [Vec<u32>],
        k: usize,
    ) -> Result<(), GpuModelError> {
        let s_n = items.len();
        let hw = self.cfg.hc_width();
        let room = items
            .iter()
            .map(|&(_, slot)| self.max_tokens.saturating_sub(self.pos[slot] + 1))
            .min()
            .unwrap_or(0);
        let k = k.min(MTP_MAX_DRAFT).min(room);
        for step in 1..k {
            let Self {
                exec: e,
                cfg: c,
                embed,
                lm_head,
                max_tokens,
                sc,
                stage,
                mtp,
                mm,
                trunk_wide,
                pos: slot_pos,
                qsa_mode,
                stream,
                ..
            } = self;
            let m = mtp.as_mut().expect("MTP head attached");
            let mut toks = Vec::with_capacity(s_n);
            let mut hpos = Vec::with_capacity(s_n);
            let mut slots = Vec::with_capacity(s_n);
            let mut rope_rows = Vec::with_capacity(s_n);
            for &(i, slot) in items {
                let (p0, base) = (slot_pos[slot] - 1 + step, m.base[slot]);
                if p0 < base || p0 - base >= *max_tokens {
                    return Err(GpuModelError::Unsupported(format!(
                        "MTP chain step at position {p0} (cache base {base}, {} rows)",
                        *max_tokens
                    )));
                }
                toks.push(out[i][step - 1]);
                hpos.push((p0 - base) as u32);
                slots.push(slot as u32);
                rope_rows.push((slot, p0 - base, base));
            }
            let (rope, block) =
                super::multimodal::rope_planes(mm, rope_rows.into_iter(), QSA_BLOCK);
            e.upload_u32(&toks, &mut sc.d_tok)?;
            e.upload_u32(&hpos, &mut sc.d_pos)?;
            e.upload_u32(&rope, &mut sc.d_mrope)?;
            e.upload_u32(&block, &mut sc.d_idx_bpos)?;
            e.upload_u32(&slots, &mut sc.d_slots)?;
            e.copy_region(&m.multi, 0, &mut sc.d_gate, 0, s_n * hw)?;
            // under index sharing every step attends to step 0's view and
            // takes its choice of the indexer (`ChainSee`)
            let its = items.iter().map(|&(_, slot)| slot);
            let shared = share_on(e) && view_fits(&m.share_slots, its);
            let qsa = if shared {
                m.share_qsa
            } else {
                let deepest = hpos.iter().copied().max().unwrap_or(0) as usize;
                qsa_takes(m.idx.is_some(), *qsa_mode, deepest)
            };
            let see_pos = if shared {
                stage_shared(e, c, sc, m, s_n)?
            } else {
                Vec::new()
            };
            let see = shared.then(|| ChainSee {
                pos: &see_pos,
                staged: m.share_qsa,
            });
            let pre = head_block(
                e,
                c,
                embed,
                sc,
                stage,
                m,
                *max_tokens,
                s_n,
                Phase::DecodeBatch,
                &[],
                &[],
                true,
                qsa,
                trunk_wide.as_mut(),
                see.as_ref(),
            )?;
            let Mtp {
                w,
                logits,
                pick,
                multi,
                draft_prefix,
                draft_tail,
                seen,
                ..
            } = &mut **m;
            let all: Vec<usize> = (0..s_n).collect();
            head_mix(e, c, &w.head_mix, sc, stage, pre, s_n, &all, None)?;
            e.copy_region(&sc.d_h, 0, multi, 0, s_n * hw)?;
            let row_slots: Vec<usize> = items.iter().map(|&(_, slot)| slot).collect();
            let ids = draft_picks(
                e,
                c,
                lm_head,
                &sc.d_bi,
                stage,
                logits,
                pick,
                s_n,
                (*draft_prefix, *draft_tail),
                (seen.as_mut(), &row_slots, stream),
            )?;
            for (j, &(i, _)) in items.iter().enumerate() {
                out[i].push(ids[j]);
            }
        }
        Ok(())
    }

    /// One head pass over `toks.len()` rows of `slot` at positions `p0..`:
    /// row i pairs the stream row the caller staged at `d_gate[i]` with
    /// `toks[i]`, the token at `p0 + i + 1`. Writes head KV. With `draft`,
    /// returns the head's pick after the last row and leaves that row's block
    /// output in `multi` for the next chain step.
    ///
    /// Reuses the walk's scratch wholesale (the head is a full qwen4exp
    /// block): never call it while a walk's outputs are still unread.
    fn mtp_pass(
        &mut self,
        slot: usize,
        p0: usize,
        toks: &[u32],
        draft: bool,
        // a chain step past step 0 (its one row reads step 0's view under
        // index sharing, `ChainSee`)
        chain: bool,
        // the rows whose streams each rank holds, where a dealt walk left them
        // there; empty where every rank holds all
        deal: Vec<Range<usize>>,
    ) -> Result<Option<u32>, GpuModelError> {
        let n = toks.len();
        let Self {
            exec: e,
            cfg: c,
            embed,
            lm_head,
            max_tokens,
            sc,
            stage,
            mtp,
            mm,
            trunk_wide,
            qsa_mode,
            stream,
            ..
        } = self;
        let m = mtp.as_mut().expect("MTP head attached");
        if n == 0 || p0 < m.base[slot] || p0 - m.base[slot] + n > *max_tokens {
            return Err(GpuModelError::Unsupported(format!(
                "MTP head pass: {n} rows at position {p0} (cache base {}, {} rows)",
                m.base[slot], *max_tokens
            )));
        }
        let hp0 = p0 - m.base[slot];
        let pos: Vec<u32> = (hp0 as u32..(hp0 + n) as u32).collect();
        // a picture prompt's head rotates by the sequence's own positions
        let base = m.base[slot];
        let (rope, block) =
            super::multimodal::rope_planes(mm, (hp0..hp0 + n).map(|p| (slot, p, base)), QSA_BLOCK);
        sc.rows = deal;
        let mine = match e.tp().filter(|_| !sc.rows.is_empty()) {
            Some(l) => sc.rows[l.at.rank].clone(),
            None => 0..n,
        };
        if !mine.is_empty() {
            e.upload_u32(&toks[mine.clone()], &mut sc.d_tok)?;
        }
        e.upload_u32(&pos, &mut sc.d_pos)?;
        e.upload_u32(&rope, &mut sc.d_mrope)?;
        e.upload_u32(&block, &mut sc.d_idx_bpos)?;
        e.upload_u32(&vec![slot as u32; n], &mut sc.d_slots)?;
        // row i embeds the token at p0 + i + 1: a picture's rows there
        let (a, b) = (p0 + 1 + mine.start, p0 + 1 + mine.end);
        let splice = super::multimodal::splices(mm[slot].as_deref(), a, b);
        // one row takes the slot-vector decode attention; a span of one slot
        // takes the prefill attention at its rows' positions
        let phase = if n == 1 {
            Phase::DecodeBatch
        } else {
            Phase::Prefill
        };
        // a chain step under index sharing attends to step 0's view, so it
        // takes step 0's choice of the indexer too; the slot's one chain row
        // is the view's row 0
        let shared = chain && share_on(e) && view_fits(&m.share_slots, std::iter::once(slot));
        let qsa = if shared {
            m.share_qsa
        } else {
            qsa_takes(m.idx.is_some(), *qsa_mode, hp0 + n - 1)
        };
        let see_pos = if shared {
            stage_shared(e, c, sc, m, 1)?
        } else {
            Vec::new()
        };
        let see = shared.then(|| ChainSee {
            pos: &see_pos,
            staged: m.share_qsa,
        });
        let pre = head_block(
            e,
            c,
            embed,
            sc,
            stage,
            m,
            *max_tokens,
            n,
            phase,
            &[],
            &splice,
            draft,
            qsa,
            trunk_wide.as_mut(),
            see.as_ref(),
        )?;
        // step 0 of a draft: its last row's view is the round's
        if draft && !chain && share_on(e) {
            let last = [(n - 1, (hp0 + n - 1) as u32)];
            note_shared(e, c, sc, m, &last, std::iter::once(slot), qsa)?;
        }
        let Mtp {
            w,
            multi,
            logits,
            pick,
            draft_prefix,
            draft_tail,
            seen,
            ..
        } = &mut **m;
        let hw = c.hc_width();
        if !draft {
            return Ok(None);
        }

        // the head mixer + lm_head over the last row only, and the chain carry
        head_mix(e, c, &w.head_mix, sc, stage, pre, n, &[n - 1], None)?;
        e.copy_region(&sc.d_h, (n - 1) * hw, multi, 0, hw)?;
        let ids = draft_picks(
            e,
            c,
            lm_head,
            &sc.d_bi,
            stage,
            logits,
            pick,
            1,
            (*draft_prefix, *draft_tail),
            (seen.as_mut(), &[slot], stream),
        )?;
        Ok(ids.first().copied())
    }
}

/// The head mixer over the rows `at` of a head pass of `rows`, row `j` of
/// `d_bi` that of `at[j]`: low-rank down -> scale + silu -> up -> gated
/// reduce (it injects nothing). `pre` is what the pass's last combine left:
/// where that was the combine itself, the mix takes every row of the pass in
/// one launch with it ([`tick_chain`]), and the state in `d_h` is complete
/// only behind it.
#[allow(clippy::too_many_arguments)]
fn head_mix(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    w: &HcW,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    pre: Combined,
    rows: usize,
    at: &[usize],
    // descriptor scratch: the rows `at` gathered in one launch (`Copies`)
    desc: Option<&mut CudaSlice<u64>>,
) -> Result<(), GpuModelError> {
    let (h, hw, hc, lr, n) = (c.hidden, c.hc_width(), c.hc_count, c.hc_lowrank, at.len());
    let in_place = at.iter().enumerate().all(|(j, &r)| j == r);
    let gather = |e: &GpuExecutor,
                  src: &CudaSlice<f32>,
                  dst: &mut CudaSlice<f32>,
                  width: usize,
                  desc: Option<&mut CudaSlice<u64>>|
     -> Result<(), GpuModelError> {
        match desc {
            Some(d) => {
                let mut cp = super::spec::Copies::new(e);
                for (j, &r) in at.iter().enumerate() {
                    cp.add(e, src, r * width, dst, j * width, width)?;
                }
                cp.run(e, d)?;
            }
            None => {
                for (j, &r) in at.iter().enumerate() {
                    e.copy_region(src, r * width, dst, j * width, width)?;
                }
            }
        }
        Ok(())
    };
    if pre.left == Left::Tick {
        tick_chain(e, c, w, sc, stage, rows, pre)?;
        if !in_place {
            gather(e, &sc.d_bi, &mut sc.d_pkn, h, desc)?;
            e.copy_region(&sc.d_pkn, 0, &mut sc.d_bi, 0, n * h)?;
        }
        return Ok(());
    }
    if in_place {
        e.copy_region(&sc.d_xn, 0, &mut sc.d_pkn, 0, n * hw)?;
    } else {
        gather(e, &sc.d_xn, &mut sc.d_pkn, hw, desc)?;
    }
    w.down.matmul(e, &sc.d_pkn, &mut sc.d_m, n, stage)?;
    e.q4x_scale_silu(&mut sc.d_m, n * lr, 1.0 / hc as f32)?;
    w.up.matmul(e, &sc.d_m, &mut sc.d_gate, n, stage)?;
    e.q4x_hc_mix(&sc.d_pkn, &sc.d_gate, &mut sc.d_bi, None, n, hc, h)?;
    Ok(())
}

/// Step 0 of a draft round under index sharing (`ChainSee`): for each chain
/// row, in the carry's order, the walk row whose view it keeps and that
/// row's head position, and in `slots` whose row it is. Keeps the slots,
/// the positions and whether the pass attended through the indexer, and
/// copies the rows' selections and counts out of the walk's planes, which
/// the next pass overwrites.
fn note_shared(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &Scratch,
    m: &mut Mtp,
    rows: &[(usize, u32)],
    slots: impl Iterator<Item = usize>,
    qsa: bool,
) -> Result<(), GpuModelError> {
    m.share_pos = rows.iter().map(|&(_, p)| p).collect();
    m.share_slots = slots.map(|s| s as u32).collect();
    m.share_qsa = qsa && m.idx.is_some();
    if m.share_qsa {
        let k = c.idx_budget / c.idx_compress;
        for (j, &(r, _)) in rows.iter().enumerate() {
            e.copy_region(&sc.d_qsa_sel, r * k, &mut m.share_sel, j * k, k)?;
            e.copy_region(&sc.d_qsa_cnt, r, &mut m.share_cnt, j, 1)?;
        }
    }
    Ok(())
}

/// Whether the view step 0 noted (`note_shared`) is the one for a chain over
/// `slots`, in the carry's order: noted for the same slots in the same
/// order. A chain that follows another pass's step 0 selects for itself.
fn view_fits(noted: &[u32], slots: impl Iterator<Item = usize>) -> bool {
    !noted.is_empty() && noted.iter().map(|&s| s as usize).eq(slots)
}

/// A chain step's side of index sharing: step 0's selections and counts for
/// its `n` rows into the walk's planes, where the attention reads them
/// (`ChainSee::staged`), and their positions for the view.
fn stage_shared(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    sc: &mut Scratch,
    m: &Mtp,
    n: usize,
) -> Result<Vec<u32>, GpuModelError> {
    if m.share_qsa {
        let k = c.idx_budget / c.idx_compress;
        e.copy_region(&m.share_sel, 0, &mut sc.d_qsa_sel, 0, n * k)?;
        e.copy_region(&m.share_cnt, 0, &mut sc.d_qsa_cnt, 0, n)?;
    }
    Ok(m.share_pos[..n].to_vec())
}

/// The head block over `n` staged rows (`d_tok`, `d_pos`, `d_slots`, the rope
/// planes and, for a runs walk, the run / tile tables are the caller's; the
/// rows' trunk streams sit in `d_gate`): embedding glue, the block on the
/// head's weights and KV, and its final combine - with `draft`, normalized
/// for the head mixer (`head_mix`) into `d_xn`, the block output itself in
/// `d_h`.
#[allow(clippy::too_many_arguments)]
fn head_block(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    embed: &Embed,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    m: &mut Mtp,
    max_tokens: usize,
    n: usize,
    phase: Phase,
    runs: &[Run],
    splice: &[super::multimodal::Splice],
    draft: bool,
    // the pass attends through the head's indexer (`qsa_takes` over its
    // deepest row); else densely
    qsa: bool,
    // the trunk's sorted-MoE scratch: a pass wider than the head's own takes
    // it (the two never run at once; the attach checked its kinds)
    trunk_wide: Option<&mut Q8Wide>,
    // a chain step's view under index sharing (`share_on`)
    see: Option<&ChainSee>,
) -> Result<Combined, GpuModelError> {
    let (h, hc, eps) = (c.hidden, c.hc_count, c.eps);
    let Mtp {
        w,
        kv_k,
        kv_v,
        idx,
        tab,
        bps,
        zero_inj,
        wide,
        ..
    } = m;
    // The stage flags are per walk, and the head's planes read them: the
    // pass's own, set before its first plane, so that it takes the same
    // kernels whatever walk ran last (a verify round leaves the row-exact
    // twins elected, a prompt walk its tiles of one association and its
    // attention's split at the QSA line, and a replayed tick sets none).
    stage.f16_ok = false;
    stage.lowm_ok = false;
    stage.f16_max = usize::MAX;
    stage.row_exact = false;
    stage.wide_tick = 0;
    stage.prefill = false;
    stage.inv = false;
    stage.narrow_off();
    stage.draft_b12 = super::super::b12_draft_on();
    // a prompt's fed rows take a prompt walk's kernels where those narrow
    if !draft && matches!(phase, Phase::Prefill) {
        stage.narrow_fed(e, h, &w.head_mix.down);
    }
    let l = &w.layer;
    let MixerW::Attn(aw) = &l.mixer else {
        return Err(GpuModelError::Unsupported(
            "MTP head block is not an attention block".into(),
        ));
    };
    // the head's own state is f32 whatever the trunk's last walk kept
    sc.h16 = false;
    // Every rank's rows of the block input: a dealt walk's seed computes each
    // where its streams are, and they cross as the trunk's do.
    let attn_inj = hc::mixed_by(e, sc, (n, h, TpWire::F16), |sc, n| {
        if n == 0 {
            return Ok(hc::Inj::Separate);
        }
        head_input(e, c, embed, w, zero_inj, sc, stage, n, splice)
    })?;
    sc.rows.clear();
    stage.narrow_gathered(e, &sc.d_bi, n)?;
    let reads = BiReads::WIDE;
    // Fed rows (a prompt's seed, a stash drain) are written for their K / V
    // and index keys alone: one block, so a row's cache entry is its own
    // input's projection and nothing past the appends reads it. A 28K
    // prompt's seed ran the whole block for nothing but those bytes - dense
    // attention over every earlier row and the routed experts - 5.6% of its
    // TTFT. The head's planes keep `KV()` rows, never NVFP4 ones.
    attn_pass(
        e,
        c,
        aw,
        sc,
        stage,
        kv_k,
        kv_v,
        idx.as_mut().map(|(cache, ring)| (cache, ring)),
        qsa,
        false,
        max_tokens,
        tab,
        *bps,
        n,
        phase,
        runs,
        0,
        0,
        false,
        !draft,
        see,
    )?;
    if !draft {
        stage.inv = false;
        stage.narrow_off();
        return Ok(Combined::default());
    }
    tp_sum(e, sc, n * h)?;
    let next = NextMix::mixer(&l.mlp_hc);
    let mlp_pre = combine(e, sc, attn_inj, next, n, hc, h, eps, stage)?;
    let mlp_inj = hc_mix_pass(e, c, &l.mlp_hc, sc, stage, n, mlp_pre, reads)?;
    let wide = match trunk_wide {
        Some(tw) if n > wide.max_rows && n <= tw.max_rows => tw,
        _ => wide,
    };
    let next = NextMix::mixer(&w.head_mix);
    // (a tensor-parallel rank's routed sums cross the link whole: it leaves
    // none of them to the combine)
    let leave = e.tp().is_none() && mix_sums(e, sc, mlp_inj, next, n, hc, h, c.n_active, stage);
    let parts = moe_pass(e, c, &l.moe, sc, stage, n, false, n == 1, leave, Some(wide))?;
    tp_sum(e, sc, n * h)?;
    combine(e, sc, mlp_inj, next, n, hc, h, eps, stage)?.with_parts(parts)
}

/// The head block's input for `n` rows of streams in `d_gate` and tokens in
/// `d_tok`: the two projected and added into the head's own state (`d_h`), and
/// the first mix of it in `d_bi`.
#[allow(clippy::too_many_arguments)]
fn head_input(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    embed: &Embed,
    w: &crate::gpu_model::qwen4exp::load_gguf::MtpWeights,
    zero_inj: &CudaSlice<f32>,
    sc: &mut Scratch,
    stage: &mut DenseStage,
    n: usize,
    splice: &[super::multimodal::Splice],
) -> Result<hc::Inj, GpuModelError> {
    let (h, hw, hc, eps) = (c.hidden, c.hc_width(), c.hc_count, c.eps);
    // e = fc_embedding(enorm(embed(tok))), one row per token -> d_mix
    match embed {
        Embed::Bf16(t) => e.embed_gather_bf16(t, &sc.d_tok, &mut sc.d_x, h, n, 1.0)?,
        Embed::Kq(t) => e.kquant_gather(t, &sc.d_tok, &mut sc.d_x, h, n)?,
        Embed::Q8(t) => e.embed_gather_q8(t, &sc.d_tok, &mut sc.d_x, h, n, 1.0)?,
    }
    for s in splice {
        e.copy_region(&s.pic.embd, s.src * h, &mut sc.d_x, s.dst * h, s.len * h)?;
    }
    e.rmsnorm_batch(&sc.d_x, &w.enorm.buf, &mut sc.d_bi, h, eps, n)?;
    w.eh_e.matmul(e, &sc.d_bi, &mut sc.d_mix, n, stage)?;
    // h_s = fc_hidden(hnorm(stream)) over the four streams as plain rows,
    // straight into the stream layout [n, hc, hidden] of d_h
    // Qwen4 normalizes each stream on its own (llama.cpp's reading):
    // measured greedy at draft depth 1, 80.1% accepted against 76.5% for
    // the whole-row statistic Flash-Next's head keeps
    if c.qwen4 {
        e.q4x_group_norm_1p(
            &sc.d_gate,
            &w.hnorm_raw.buf,
            &mut sc.d_xn,
            stage.narrow_state(n),
            n,
            hc,
            h,
            eps,
        )?;
    } else {
        e.rmsnorm_batch(&sc.d_gate, &w.hnorm.buf, &mut sc.d_xn, hw, eps, n)?;
    }
    if !stage.streams_gemm(e, &w.eh_h, &mut sc.d_h, n, hc)? {
        w.eh_h.matmul(e, &sc.d_xn, &mut sc.d_h, n * hc, stage)?;
    }
    // x_s = h_s + e: the combine at weight exactly 1
    e.q4x_hc_combine(
        crate::gpu::HcPlaneMut::F32(&mut sc.d_h),
        &sc.d_mix,
        zero_inj,
        n,
        hc,
        h,
    )?;

    // the block's first mix - the trunk's own pass, on the head's weights
    let reads = BiReads::WIDE;
    hc_mix_pass(
        e,
        c,
        &w.layer.attn_hc,
        sc,
        stage,
        n,
        Combined::default(),
        reads,
    )
}

/// The head's picks for `rows` rows of `x` (the head mixer's output): the
/// target's lm_head over the draft vocabulary (`Mtp::draft_prefix` /
/// `draft_tail`, and with `seen` each row's slot's own ids past the prefix -
/// row j drafts for `slots[j]`), its argmax, read back as token ids. Every
/// draft step takes it - the one-slot pass and both steps of the multi-slot
/// chain - so a bf16 or f16 head reads the same rows whichever path drafts. A
/// k-quant or MXFP8 head takes the shortlist at one row and the whole head at
/// more, an f8row head the whole head always (see the arms).
fn draft_picks(
    e: &GpuExecutor,
    c: &Qwen4ExpConfig,
    lm_head: &DensePlane,
    x: &CudaSlice<f32>,
    stage: &mut DenseStage,
    logits: &mut CudaSlice<f32>,
    pick: &mut CudaSlice<u32>,
    rows: usize,
    (prefix, tail): (usize, usize),
    (seen, slots, streams): (Option<&mut Seen>, &[usize], &[Vec<i64>]),
) -> Result<Vec<u32>, GpuModelError> {
    // a pick past the prefix is a packed position into the row's slot's seen
    // ids where this is set, else into the added-token tail
    let mut seen_map: Option<&Seen> = None;
    let short = match lm_head {
        // The batch-1 W4A8 GEMV the full head runs (same quantize, same
        // kernel, so every read row's logit is the full launch's bit for
        // bit), over the two id ranges only. One row: the GEMV and its
        // quantize stage a single activation row.
        DensePlane::Kq {
            w: crate::gpu::QuantW::Kq(k),
            in_dim,
            ..
        } if prefix > 0 && rows == 1 && !crate::gpu::kq_is_iq(k.ty) && e.has_kquant_gemv_w4a8() => {
            e.quantize_q8_sums(x, &mut stage.q, &mut stage.xs, &mut stage.ssums, *in_dim)?;
            let sums = crate::gpu::kq_needs_sums(k.ty).then_some(&stage.ssums);
            e.kquant_gemv_w4a8_rows(k, 0, prefix, &stage.q, &stage.xs, sums, logits, 0)?;
            if tail > 0 {
                e.kquant_gemv_w4a8_rows(
                    k,
                    c.vocab - tail,
                    tail,
                    &stage.q,
                    &stage.xs,
                    sums,
                    logits,
                    prefix,
                )?;
            }
            e.argmax_rows(logits, pick, 1, prefix + tail)?;
            true
        }
        // Every OTHER dense class (the safetensors lanes: bf16, its f16
        // twin, f8row, MXFP8) takes the same shortlist through
        // `matmul_rows`, which is a ROW PREFIX of the plane and therefore
        // exactly the same bytes the k-quant arm above reads. Until this
        // existed the shortlist fired on the GGUF lane only and every
        // safetensors draft read the whole 248320-row head - 1.18 GB of
        // bf16 a pass, three passes a round, 26% of the round's bytes on
        // a lane whose drafts are otherwise cheap.
        //
        // Prefix only: `matmul_rows` lands its output at 0, so the added
        // -token tail would need a second landing offset the k-quant arm
        // gets for free. The prefix is the part that matters (BPE ids are
        // merge-ordered, so the low ids ARE the frequent tokens) and a
        // missing tail costs acceptance, never correctness.
        // ...but only the classes whose `matmul_rows` IS a row prefix at
        // this row count. F8Row holds a per-row-scaled plane with no
        // row-offset entry and MXFP8's takes one row, and both answer
        // Unsupported - and a draft pass that errors does not fail the
        // serve: the drafter just returns nothing and speculation silently
        // dies. Measured: f8row + this shortlist ran 8800 rounds at 0.00
        // drafted, 1.00 tokens a round, 23.8 tok/s against 46.9, and the
        // only sign was "no folded planes" in the serve log. So the class
        // check is here rather than at the call, and an unsupported class
        // keeps the FULL-vocab head.
        _ if prefix > 0
            && tail == 0
            && match lm_head {
                DensePlane::Bf16(_) | DensePlane::Dual { .. } | DensePlane::F16 { .. } => true,
                DensePlane::Mxf8 { .. } => rows == 1,
                _ => false,
            } =>
        {
            // the lm_head's 12-bit copy where the verify keeps one: the
            // prefix is its leading rows, read by the verify's own kernel
            let read = match lm_head {
                // the head's image where the class seats one: its leading
                // rows too, read by the decode band's kernel where it takes
                // that many (a prefix of whole tiles), else by the arms below
                DensePlane::Dual { nv4: Some(p), .. }
                    if super::super::nv4_stream_plane(e, p)
                        && e.gemm_stream_takes(p.in_dim, prefix) =>
                {
                    let planes = &mut [super::super::stream_plane(p, prefix, logits)?];
                    e.nvf4_gemm_stream(planes, x, rows, &mut stage.rooms)?;
                    true
                }
                DensePlane::Dual { b8: Some(p), .. } if e.gemm_stream_takes(p.in_dim, prefix) => {
                    let planes = &mut [crate::gpu::StreamPlane {
                        plane: p.words(),
                        rows: prefix,
                        y: logits,
                    }];
                    e.nvf4_gemm_stream(planes, x, rows, &mut stage.rooms)?;
                    true
                }
                DensePlane::Dual { nv4: Some(p), .. } => {
                    e.nvf4_gemv_batch_rows(p, prefix, x, logits, None, rows)?;
                    true
                }
                DensePlane::Dual { b12: Some(p), .. } if stage.draft_b12 => {
                    e.b12_gemv_nk_mr_rows(p, prefix, x, logits, rows)?
                }
                _ => false,
            };
            if !read {
                lm_head.matmul_rows(e, 0, prefix, x, logits, rows, stage)?;
            }
            e.argmax_rows(logits, pick, rows, prefix)?;
            if let (Some(s), DensePlane::Bf16(w) | DensePlane::Dual { w, .. }) = (seen, lm_head) {
                let n_max = s.stage(e, streams, &slots[..rows], prefix, c.vocab)?;
                if n_max > 0 {
                    let Seen {
                        ids,
                        cnt,
                        rows: row_slot,
                        ext,
                        ..
                    } = &mut *s;
                    if e.bf16_draft_seen(
                        w,
                        x,
                        logits,
                        prefix,
                        (ids, cnt, SEEN_CAP),
                        row_slot,
                        ext,
                        pick,
                        rows,
                        n_max,
                    )? {
                        seen_map = Some(&*s);
                    }
                }
            }
            true
        }
        _ => {
            lm_head.matmul(e, x, logits, rows, stage)?;
            e.argmax_rows(logits, pick, rows, c.vocab)?;
            false
        }
    };
    let view = pick
        .try_slice(0..rows)
        .ok_or_else(|| GpuError::Driver("MTP pick view".into()))?;
    let ids = e
        .stream
        .clone_dtoh(&view)
        .map_err(crate::gpu::from_driver)?;
    // a shortlisted pick is a packed position: the prefix is the id, the tail
    // or the row's seen ids sit behind it (packing prefix-first keeps id
    // order, so the argmax's lowest-index tie rule still picks the lowest id)
    Ok(ids
        .into_iter()
        .enumerate()
        .map(|(j, id)| {
            let past = (id as usize).wrapping_sub(prefix);
            match seen_map {
                _ if !short || (id as usize) < prefix => id,
                // in range by construction (the pick pass packs j below the
                // row's count); a stray one drafts token 0, which the verify
                // rejects like any miss
                Some(s) => {
                    let seen = s.host[slots[j]].ids.get(past).copied();
                    debug_assert!(seen.is_some(), "MTP pick {id}: past the row's seen ids");
                    seen.unwrap_or(0)
                }
                None => (c.vocab - tail + past) as u32,
            }
        })
        .collect())
}

/// `n` values of the last walk's hc state from `src_off` into an f32 plane:
/// a prompt walk (`h16`, the walk's `Scratch::h16`) kept them in f16, which
/// widens exactly.
fn h_rows_out(
    e: &GpuExecutor,
    sc: &Scratch,
    h16: bool,
    src_off: usize,
    dst: &mut CudaSlice<f32>,
    dst_off: usize,
    n: usize,
) -> Result<(), GpuModelError> {
    match sc.d_h16.as_ref().filter(|_| h16) {
        Some(p) => e.q4x_hc_widen_h16(p, src_off, dst, dst_off, n)?,
        None => e.copy_region(&sc.d_h, src_off, dst, dst_off, n)?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot's seen ids are its own sequence's: read as the stream grows,
    /// each once, only those past the prefix and inside the vocabulary, the
    /// first `SEEN_CAP` of them; a stream shorter than what was read is another
    /// sequence's, read afresh.
    #[test]
    fn seen_ids_follow_their_stream() {
        let (prefix, vocab) = (100, 10_000);
        let mut s = SeenIds::default();
        // the priming's two entries are no tokens of the sequence
        let mut stream = vec![800i64, 800, 5, 700, 300, 700, 99, 100, 10_000, -1];
        s.follow(&stream, prefix, vocab);
        assert_eq!(s.ids, [100, 300, 700]);
        assert!(!s.uploaded);
        s.uploaded = true;
        stream.extend([300, 5]);
        s.follow(&stream, prefix, vocab);
        assert!(s.uploaded, "no new id, nothing to upload");
        stream.push(200);
        s.follow(&stream, prefix, vocab);
        assert_eq!(s.ids, [100, 200, 300, 700]);
        assert!(!s.uploaded);
        s.uploaded = true;
        s.follow(&[800, 800, 400], prefix, vocab);
        assert_eq!(s.ids, [400], "another sequence's ids are gone");
        assert!(!s.uploaded);
        let long: Vec<i64> = (0..SEEN_CAP as i64 + 50).map(|i| 9_999 - i).collect();
        s.follow(&[&[800, 800, 400], &long[..]].concat(), prefix, vocab);
        assert_eq!(s.ids.len(), SEEN_CAP);
        assert_eq!(s.ids[..2], [400, 9_999 - (SEEN_CAP as u32 - 2)]);
    }

    /// A chain takes step 0's view only where step 0 noted it for the same
    /// slots in the same order: the same count over other slots, or the
    /// same slots in another order, selects for itself.
    #[test]
    fn a_chain_takes_only_its_own_rounds_view() {
        assert!(view_fits(&[3], std::iter::once(3)));
        assert!(view_fits(&[0, 2, 5], [0, 2, 5].into_iter()));
        assert!(!view_fits(&[0, 2, 5], [0, 2, 4].into_iter()));
        assert!(!view_fits(&[0, 2, 5], [2, 0, 5].into_iter()));
        assert!(!view_fits(&[0, 2, 5], [0, 2].into_iter()));
        assert!(!view_fits(&[0, 2], std::iter::once(0)));
        assert!(!view_fits(&[], std::iter::empty()));
    }

    /// A head pass elects its attention by the trunk's rule (`qsa_for` is
    /// this over the model's own state): through the indexer once its
    /// deepest row sees more than the dense budget, as pinned otherwise,
    /// and never without index state.
    #[test]
    fn a_head_pass_elects_qsa_by_its_deepest_row() {
        let last_dense = QSA_DENSE_EXACT - 1;
        assert!(!qsa_takes(true, QsaMode::Auto, 0));
        assert!(!qsa_takes(true, QsaMode::Auto, last_dense));
        assert!(qsa_takes(true, QsaMode::Auto, last_dense + 1));
        assert!(qsa_takes(true, QsaMode::Sparse, 0));
        assert!(!qsa_takes(true, QsaMode::Dense, last_dense + 1));
        for mode in [QsaMode::Auto, QsaMode::Sparse, QsaMode::Dense] {
            assert!(!qsa_takes(false, mode, last_dense + 1));
        }
    }

    /// The shortlist is the measured lane's alone, and a pin it cannot take
    /// is an error rather than the default or the whole vocabulary.
    #[test]
    fn a_draft_vocabulary_is_a_count_that_leaves_ids_out() {
        let v = 248_320;
        assert_eq!(draft_cut(None, true, 0, v), Ok(DRAFT_VOCAB));
        assert_eq!(draft_cut(Some(""), true, 0, v), Ok(DRAFT_VOCAB));
        assert_eq!(draft_cut(None, false, 0, v), Ok(0));
        assert_eq!(draft_cut(None, true, 0, 30_000), Ok(0));
        assert_eq!(draft_cut(Some("0"), true, 0, v), Ok(0));
        assert_eq!(draft_cut(Some("65536"), false, 26, v), Ok(65536));
        for bad in ["32k", "-1", " 32768", "0x8000"] {
            assert!(draft_cut(Some(bad), true, 0, v).is_err(), "{bad:?}");
        }
        assert!(draft_cut(Some("248320"), true, 0, v).is_err());
        assert!(draft_cut(Some("248300"), true, 20, v).is_err());
        assert!(draft_cut(Some("18446744073709551615"), true, 1, v).is_err());
    }

    fn held(tokens: &[u32], base: usize, end: usize, at: u64) -> Option<Kept> {
        Some(Kept {
            tokens: tokens.to_vec(),
            base,
            end,
            at,
        })
    }

    /// A resume takes the rows of the sequence that matches it through its
    /// start and holds the most rows below it; at equal rows a kept sequence
    /// before a live one, then the newest kept. None that starts at or past
    /// the resume, ends more than a stash short of it, differs from it up to
    /// its start, or is a live picture's.
    #[test]
    fn a_resume_takes_the_rows_that_match_it_most() {
        let ids: Vec<u32> = (100..300).collect();
        let other: Vec<u32> = (100..130).chain(7..100).collect();
        let (region, owner) = ([0usize, 1, 2, 3, 4], [0usize, 1, 2, 3, 4]);
        let live = [true, false, false, false, false];
        let (base, end) = ([0usize; 5], [80usize, 0, 0, 0, 0]);
        // a live slot's trunk stream: two words, then its tokens
        let mut stream = vec![Vec::new(); 5];
        stream[0] = [0i64, 0]
            .into_iter()
            .chain(ids[..90].iter().map(|&t| i64::from(t)))
            .collect();
        let rows = |kept: &[Option<Kept>], start: usize, picture: bool| {
            Regions {
                region: &region,
                owner: &owner,
                live: &live,
                base: &base,
                end: &end,
                kept,
            }
            .donor(&stream, |s| picture && s == 0, start, &ids)
            .map(|d| (d.region, d.base, d.end, d.idle))
        };
        let at = |kept: &[Option<Kept>], start: usize| rows(kept, start, false);
        // the live sequence alone
        let none = [None, None, None, None, None];
        assert_eq!(at(&none, 60), Some((0, 0, 80, false)));
        // the most rows below the start wins; at equal rows the kept one,
        // the newest of them
        let kept = [
            None,
            held(&ids[..100], 8, 90, 5),
            held(&ids[..100], 0, 90, 2),
            held(&ids[..100], 0, 90, 3),
            held(&other, 0, 90, 9),
        ];
        assert_eq!(at(&kept, 60), Some((3, 0, 90, true)));
        // one that differs from the resume before its start is no donor; one
        // that matches it through the start is, whatever follows
        assert_eq!(at(&kept, 40), Some((3, 0, 90, true)));
        assert_eq!(at(&kept, 29), Some((4, 0, 90, true)));
        // the token at the start itself counts: the row below it read it
        let mut off = ids[..100].to_vec();
        off[60] = 7;
        let at_start = [None, held(&off, 0, 90, 1), None, None, None];
        assert_eq!(at(&at_start, 60), Some((0, 0, 80, false)));
        assert_eq!(at(&at_start, 59), Some((1, 0, 90, true)));
        // a live picture sequence is no donor, whatever its ids say
        assert_eq!(rows(&none, 60, true), None);
        assert_eq!(rows(&kept, 60, true), Some((3, 0, 90, true)));
        // none starting at or past the resume, none ending more than a stash
        // short of it (the live sequence's tokens end at 90)
        let far = [None, held(&ids, 100, 120, 1), None, None, None];
        assert_eq!(at(&far, 100), None);
        assert_eq!(at(&far, 101), Some((1, 100, 120, true)));
        assert_eq!(at(&far, 120 + STASH_CAP), Some((1, 100, 120, true)));
        assert_eq!(at(&far, 121 + STASH_CAP), None);
    }

    /// A slot that takes no sequence's rows takes an empty region first, then
    /// the one released longest ago; never a live slot's, nor the donor's; its
    /// own where nothing else is idle.
    #[test]
    fn a_fresh_sequence_takes_the_stalest_idle_region() {
        fn rg<'a>(live: &'a [bool], kept: &'a [Option<Kept>]) -> Regions<'a> {
            const ONE_EACH: [usize; 4] = [0, 1, 2, 3];
            const NONE: [usize; 4] = [0; 4];
            Regions {
                region: &ONE_EACH,
                owner: &ONE_EACH,
                live,
                base: &NONE,
                end: &NONE,
                kept,
            }
        }
        let kept = [None, held(&[1], 0, 1, 7), held(&[1], 0, 1, 4), None];
        let live = [false, false, false, true];
        let pick = |not| rg(&live, &kept).idle_region(0, not);
        assert_eq!(pick(None), 0);
        assert_eq!(pick(Some(0)), 2);
        let all_kept = [
            held(&[1], 0, 1, 9),
            held(&[1], 0, 1, 7),
            held(&[1], 0, 1, 4),
            None,
        ];
        assert_eq!(rg(&live, &all_kept).idle_region(0, None), 2);
        assert_eq!(rg(&live, &all_kept).idle_region(0, Some(2)), 1);
        // every other region live, or the donor: the slot's own
        let busy = [false, true, true, true];
        assert_eq!(rg(&busy, &all_kept).idle_region(0, None), 0);
        assert_eq!(rg(&busy, &all_kept).idle_region(0, Some(0)), 0);
    }

    /// The conversation that resumes takes its region as it is; a fork past
    /// the slack, or a live sequence, has its shared rows copied into an idle
    /// region; a fork with no idle region beside it takes the donor's whole.
    #[test]
    fn a_resume_takes_its_region_and_a_fork_a_copy() {
        let d = |idle: bool, end: usize| Donor {
            region: 2,
            base: 16,
            end,
            idle,
        };
        let spare = |not: Option<usize>| if not == Some(5) { 2 } else { 5 };
        let alone = |_: Option<usize>| 2;
        // a checkpoint every page: two pages of slack
        let page = crate::kv_pool::BLOCK_TOKENS;
        let slack = fork_slack(page);
        assert_eq!(slack, 2 * page);
        assert_eq!(place(None, 40, slack, spare), (5, None, 40));
        assert_eq!(place(Some(d(true, 50)), 40, slack, spare), (2, None, 16));
        let last = d(true, 40 + slack);
        assert_eq!(place(Some(last), 40, slack, spare), (2, None, 16));
        let fork = d(true, 41 + slack);
        assert_eq!(place(Some(fork), 40, slack, spare), (5, Some(fork), 16));
        assert_eq!(place(Some(fork), 40, slack, alone), (2, None, 16));
        let live = d(false, 44);
        assert_eq!(place(Some(live), 40, slack, spare), (5, Some(live), 16));
        // a resume up to a stash past where the sequence ended: as resumed
        assert_eq!(place(Some(d(true, 30)), 40, slack, spare), (2, None, 16));
        // a checkpoint every fourth page: a reply's own next turn resumes up
        // to 63 rows behind its end and is no fork, as it would be at two
        // pages of slack
        let four = fork_slack(4 * page);
        let reply = d(true, 40 + 4 * page - 1);
        assert_eq!(place(Some(reply), 40, four, spare), (2, None, 16));
        assert_eq!(place(Some(reply), 40, slack, spare), (5, Some(reply), 16));
    }

    /// Regions change hands a pair at a time: a slot's region and a region's
    /// slot stay each other's inverse, and a slot's rows of the table name
    /// its region's blocks in order.
    #[test]
    fn regions_change_hands_and_the_table_follows() {
        const BPS: usize = 3;
        let mut region: Vec<usize> = (0..4).collect();
        let mut owner = region.clone();
        let mut tab: Vec<u32> = (0..4 * BPS as u32).collect();
        let holds = |region: &[usize], owner: &[usize], tab: &[u32]| {
            for (s, &r) in region.iter().enumerate() {
                assert_eq!(owner[r], s);
                let blocks: Vec<u32> = (0..BPS).map(|j| (r * BPS + j) as u32).collect();
                assert_eq!(tab[s * BPS..(s + 1) * BPS], blocks);
            }
        };
        // a slot that has the region already: nothing to upload
        assert!(!swap_regions(&mut region, &mut owner, &mut tab, BPS, 1, 1));
        holds(&region, &owner, &tab);
        for (slot, r) in [(0, 2), (1, 2), (3, 0), (2, 3), (0, 0), (1, 1)] {
            let (old, other) = (region[slot], owner[r]);
            let moved = swap_regions(&mut region, &mut owner, &mut tab, BPS, slot, r);
            assert_eq!(moved, old != r);
            assert_eq!((region[slot], region[other]), (r, old));
            holds(&region, &owner, &tab);
        }
        // and home again, a slot at a time
        for slot in 0..4 {
            swap_regions(&mut region, &mut owner, &mut tab, BPS, slot, slot);
        }
        assert_eq!(region, [0, 1, 2, 3]);
        assert_eq!(owner, [0, 1, 2, 3]);
        assert_eq!(tab, (0..4 * BPS as u32).collect::<Vec<u32>>());
    }
}
