//! Model-free speculative-decoding drafters. The verify side lives on each
//! model (`forward_spec_batch` / the B=1 spec loop); this module is the
//! host-side proposal machinery shared by the serving scheduler, the models'
//! own greedy-spec loops, and the benches.

/// Shortest and longest suffix lengths the drafter matches on. The floor is
/// 3: a 2-gram fallback measured precision-NEGATIVE in G3 (it fired on
/// ", " glue and proposed 473 garbage drafts with 0 accepted = a 0.6x
/// slowdown). The ladder above 3 is pure precision: any occurrence of a
/// longer suffix contains the 3-suffix at the same end position, so the
/// match SET equals 3-gram-only - only the chosen continuation improves
/// (longest matching context wins, which disambiguates template-boundary
/// grams and survives more verify rows).
const GRAM_MIN: usize = 3;
const GRAM_MAX: usize = 8;

/// Model-free longest-suffix n-gram drafter (prompt-lookup decoding,
/// SuffixDecoding-lite): map every n-gram (n = 3..=8) of the context to the
/// position right after its most recent occurrence; at draft time try the
/// LONGEST suffix first and propose the tokens that followed its last prior
/// match. No match at any n -> no draft. Two positions are kept per gram
/// because the newest entry is always the current suffix itself (its
/// continuation does not exist yet). Keys are FNV-1a hashes (collisions are
/// safe: every draft is verified, a collision only costs acceptance).
/// Purely host-side: a push appends, and the first `draft` after pushes
/// indexes them (six map inserts a token) - so a slot that never drafts
/// (speculation off, or a batch the ladder holds at K = 0) pays a Vec push
/// per token, prompt seeding included; a lookup is up to six probes, ~1 us
/// against a >5 ms verify pass. A length is indexed once it is asked for:
/// `copy_span` asks for the longest alone, one insert a token.
#[derive(Default)]
pub struct NgramDraft {
    hist: Vec<u32>,
    // per suffix length n (index n - GRAM_MIN): gram hash -> (most recent
    // end position, previous end position); "end position" = index just past
    // the gram, where its continuation starts. 0 is a safe "none" sentinel.
    grams: [std::collections::HashMap<u64, (u32, u32)>; GRAM_MAX - GRAM_MIN + 1],
    /// `hist[..indexed[i]]` is in `grams[i]`.
    indexed: [usize; GRAM_MAX - GRAM_MIN + 1],
}

fn gram_hash(gram: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in gram {
        h = (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl NgramDraft {
    pub fn push(&mut self, t: u32) {
        self.hist.push(t);
    }

    /// Index every gram of `g` tokens ending past what is indexed, in push
    /// order.
    fn catch_up(&mut self, g: usize) {
        let (grams, indexed) = (
            &mut self.grams[g - GRAM_MIN],
            &mut self.indexed[g - GRAM_MIN],
        );
        for end in (*indexed + 1).max(g)..=self.hist.len() {
            let key = gram_hash(&self.hist[end - g..end]);
            let e = grams.entry(key).or_insert((0, 0));
            *e = (end as u32, e.0);
        }
        *indexed = self.hist.len();
    }

    /// Where the last `g` tokens stood before, by the index: the end position
    /// of their most recent earlier occurrence. Asks for no more than `g`
    /// tokens of history.
    fn earlier(&mut self, g: usize) -> Option<usize> {
        self.catch_up(g);
        let n = self.hist.len();
        let key = gram_hash(&self.hist[n - g..n]);
        let &(recent, prev) = self.grams[g - GRAM_MIN].get(&key)?;
        // the most recent entry is always the current suffix itself
        let p = if (recent as usize) < n { recent } else { prev } as usize;
        (p >= g && p < n).then_some(p)
    }

    /// Propose up to `k` tokens continuing the current suffix (may be fewer
    /// if the match runs into the end of history), or empty on no match at
    /// any suffix length. Longest matching suffix wins.
    pub fn draft(&mut self, k: usize) -> Vec<u32> {
        let n = self.hist.len();
        for g in (GRAM_MIN..=GRAM_MAX.min(n)).rev() {
            if let Some(p) = self.earlier(g) {
                return self.hist[p..(p + k).min(n)].to_vec();
            }
        }
        Vec::new()
    }

    /// The run of context the stream looks to be copying: up to `k` tokens
    /// that followed the current suffix where it last stood, with the evidence
    /// for it. `matched` counts how far back that occurrence agrees with the
    /// suffix token for token, up to [`COPY_MATCH_MAX`]: a 3-gram also matches
    /// `", "`-like phrasing the stream is not about to repeat, a 20-token match
    /// is a quote in progress. None where fewer than [`COPY_MATCH_MIN`] agree
    /// (or none do: a hash collision).
    pub fn copy_span(&mut self, k: usize) -> Option<CopySpan> {
        let n = self.hist.len();
        if n < COPY_MATCH_MIN {
            return None;
        }
        let p = self.earlier(COPY_MATCH_MIN)?;
        let matched = (0..p.min(COPY_MATCH_MAX))
            .take_while(|&i| self.hist[p - 1 - i] == self.hist[n - 1 - i])
            .count();
        (matched >= COPY_MATCH_MIN).then(|| CopySpan {
            tokens: self.hist[p..(p + k).min(n)].to_vec(),
            matched,
        })
    }
}

/// Agreement, in tokens, a copy's occurrence needs with the stream's suffix:
/// the longest gram, so one index finds them all. With the floor at six (GB10,
/// Qwen4, a recorded agent request at 4 and 8 streams, 200 copied chunks) the
/// copies on 6-7 tokens of evidence kept 2.8 of their 7 drafts - little more
/// than the head's own drafts in them - and those on 8-15 kept 4.9.
pub const COPY_MATCH_MIN: usize = GRAM_MAX;

/// Longest match [`NgramDraft::copy_span`] measures: the policy deciding on a
/// copy only needs to tell "long" from "short".
pub const COPY_MATCH_MAX: usize = 32;

/// A proposed copy: the tokens that followed the current suffix where it last
/// occurred, and how many tokens before that occurrence agree with the stream
/// (`COPY_MATCH_MIN..=COPY_MATCH_MAX`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopySpan {
    pub tokens: Vec<u32>,
    pub matched: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fed(toks: &[u32]) -> NgramDraft {
        let mut d = NgramDraft::default();
        for &t in toks {
            d.push(t);
        }
        d
    }

    #[test]
    fn copy_span_continues_the_quote_and_measures_it() {
        // a 20-token passage, other text, then the passage's first 12 again
        let passage: Vec<u32> = (100..120).collect();
        let mut h = passage.clone();
        h.extend([7, 8, 9, 10]);
        h.extend(&passage[..12]);
        let mut d = fed(&h);
        let s = d.copy_span(5).expect("a copy in progress");
        assert_eq!(s.tokens, passage[12..17].to_vec());
        assert_eq!(s.matched, 12);
        // the gram ladder's own continuation is the same tokens
        assert_eq!(d.draft(5), s.tokens);
    }

    #[test]
    fn copy_span_caps_at_history_and_match_max() {
        let passage: Vec<u32> = (100..160).collect();
        let mut h = passage.clone();
        h.push(1);
        h.extend(&passage[..50]);
        let mut d = fed(&h);
        let s = d.copy_span(64).expect("copy");
        assert_eq!(s.matched, COPY_MATCH_MAX);
        // continues to the end of the passage, then through the history after
        // it, and stops where the history does (61 of the 64 asked for)
        assert_eq!(s.tokens.len(), 61);
        assert_eq!(&s.tokens[..10], &passage[50..60]);
        assert_eq!(s.tokens[10], 1);
    }

    #[test]
    fn copy_span_needs_an_earlier_occurrence_of_eight_tokens() {
        assert_eq!(NgramDraft::default().copy_span(4), None);
        assert_eq!(fed(&[1, 2, 3, 4]).copy_span(4), None);
        let all: Vec<u32> = (1..40).collect();
        assert_eq!(fed(&all).copy_span(4), None);
        // the passage's first 7 tokens again, then its eighth
        let mut h: Vec<u32> = (100..120).collect();
        h.push(7);
        h.extend(100..107);
        let mut d = fed(&h);
        assert_eq!(d.copy_span(2), None);
        // the ladder's shorter grams see it all the same
        assert_eq!(d.draft(2), vec![107, 108]);
        d.push(107);
        let s = d.copy_span(2).expect("copy");
        assert_eq!((s.tokens, s.matched), (vec![108, 109], 8));
    }

    #[test]
    fn an_index_asked_for_late_holds_what_was_pushed_before() {
        let mut h: Vec<u32> = (100..130).collect();
        h.push(7);
        h.extend(100..110);
        let mut d = fed(&h);
        assert_eq!(d.draft(3), vec![110, 111, 112]);
        d.push(110);
        d.push(111);
        // `copy_span` after `draft`, and the other way round
        let s = d.copy_span(3).expect("copy");
        assert_eq!((s.tokens, s.matched), (vec![112, 113, 114], 12));
        d.push(112);
        assert_eq!(d.draft(3), vec![113, 114, 115]);
    }
}
