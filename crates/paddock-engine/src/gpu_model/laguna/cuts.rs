//! The prefill walk's cuts (`PfCuts`): how a pass's rows split into same-slot
//! runs, the SWA ladder's sub-spans, a fused tick's leading decode band and
//! the spec / tree flavors - the batched lane's layer walk and its attention
//! read them.

use super::batch::SWA_SPAN;

/// Prefill-mode dispatch cuts for one chunk. `runs` = contiguous same-slot
/// row runs - an attention launch must never mix two slots' QUERY rows (the
/// tile walk assumes one sequence), so full layers attend per run and the
/// SWA ladder's sub-spans are cut at run boundaries too. `swa` = the
/// append+attend ladder: same-slot spans, each ≤ SWA_SPAN (ring aliasing
/// invariant above). Single-prompt chunks carry runs = [(0, r)], which keeps
/// the whole-chunk attend calls byte-for-byte on yesterday's path.
///
/// `spec` = the spec-VERIFY flavor: same ragged appends/attends, but the
/// projections/MoE keep the DECODE numeric class (quantize_q8 + mmq_pre_any
/// small-r rungs, token-batched MoE, decode-rows attention). The prefill
/// class's fixed costs amortize over ~1024-row chunks and measured 4×
/// slower on 8-row verify rounds; spec rounds
/// need no warm==cold byte invariance - only self-consistency with the
/// picks they emit.
pub(super) struct PfCuts {
    pub(super) swa: Vec<(usize, usize)>,
    pub(super) runs: Vec<(usize, usize)>,
    pub(super) spec: bool,
    /// a draft tree's verify rows (Ripple, see `tree`): RoPE and the window
    /// read the rows' logical positions, attention their ancestor masks
    pub(super) tree: bool,
    /// Leading rows that are DECODE rows (q_len 1, one per slot) in a fused
    /// mixed tick. They form one band - `runs[0]` = `swa[0]` = (0, dec) - and
    /// the attention dispatch sends that band to the DECODE-batch kernel.
    ///
    /// Without this the band arrives as `dec` separate one-row runs, each
    /// paying its own WMMA prefill launch (16-row tiles, 1 row used) at every
    /// one of the 40 layers: 33 launches/layer at c32 instead of 2, which
    /// measured as a real throughput loss until the band was folded. It is
    /// also the industry shape - FlashInfer/vLLM dispatch a unified batch as
    /// a decode wrapper over the q_len==1 rows plus a prefill wrapper over
    /// the chunk, not one ragged kernel.
    pub(super) dec: usize,
}

impl PfCuts {
    /// Cuts for `runs` (contiguous same-slot spans covering 0..r in order):
    /// the SWA ladder steps each run at SWA_SPAN.
    pub(super) fn new(runs: Vec<(usize, usize)>) -> Self {
        let mut swa = Vec::new();
        for &(off, len) in &runs {
            let mut o = 0usize;
            while o < len {
                let l = SWA_SPAN.min(len - o);
                swa.push((off + o, l));
                o += l;
            }
        }
        Self {
            swa,
            runs,
            spec: false,
            tree: false,
            dec: 0,
        }
    }

    /// The FUSED mixed-tick flavor: `dec` decode rows at the front (one band,
    /// never laddered - each row appends exactly one token, so nothing it
    /// reads can be recycled within the band), then the chunk's same-slot
    /// runs at offsets >= dec.
    pub(super) fn fused(dec: usize, chunk_runs: Vec<(usize, usize)>) -> Self {
        let mut c = Self::new(chunk_runs);
        if dec > 0 {
            c.runs.insert(0, (0, dec));
            c.swa.insert(0, (0, dec));
            c.dec = dec;
        }
        c
    }

    /// The spec-verify flavor (decode class; see struct docs).
    pub(super) fn spec(runs: Vec<(usize, usize)>) -> Self {
        Self {
            spec: true,
            ..Self::new(runs)
        }
    }

    /// A draft tree's verify rounds: one run a slot (its tree's nodes).
    pub(super) fn tree(runs: Vec<(usize, usize)>) -> Self {
        Self {
            tree: true,
            ..Self::spec(runs)
        }
    }
}
