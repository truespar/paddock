//! Token-derived logical chunks, independent of cache hits and physical grants.
//! Message cuts round DOWN to whole KV pages. The lookahead that selects such
//! a cut is not itself cached: reuse must also compare the entire arithmetic
//! history, not merely token equality or the last contraction class.
use super::*;

#[cfg(test)]
thread_local! {
    pub(super) static GROUPED_PROMPT_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static BALANCED_SEGMENTS_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Cold prompts fill the whole physical pass with consecutive logical chunks
/// (exact: each chunk keeps its own contract). Needs capacity > chunk: the
/// wide rows a multi-slot grant elects, or a c=1 grant's spare (the wide
/// upgrade never evicts a snapshot, pages PLE or enlarges the grant).
/// Long-cell prompt (4047 tokens, chat cut): six passes -> four,
/// 1.167 -> 1.121 s (cooled first rounds, M5 Max).
pub(super) fn grouping() -> bool {
    #[cfg(test)]
    return GROUPED_PROMPT_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    true
}

/// Share each message-closed segment evenly between its logical chunks.
/// The plain grid let a header just past a chunk line (within the 256-row
/// minimum) drop its cut, which left a 16-260-row tail chunk: one or two extra
/// passes, each re-reading most expert weights (48+22 rows cost 77 ms after a
/// 195 ms 1024-row pass at 1095 tokens). Even chunks keep every chunk at or
/// above half the maximum, so the whole segment joins one physical pass, and
/// the cut lands on the message boundary the next turn can actually reuse.
/// Splits depend only on the segment's own tokens: appended turns reproduce
/// them, so the arithmetic contract up to each kept cut is unchanged by them.
pub(super) fn balanced() -> bool {
    #[cfg(test)]
    return BALANCED_SEGMENTS_FOR_TEST.with(|v| v.get());
    #[cfg(not(test))]
    true
}

#[derive(Clone, Debug)]
pub(super) struct Markers {
    opener: u32,
    assistant: Vec<u32>,
}

impl Markers {
    pub(super) fn load(path: &Path) -> Option<Self> {
        let tokenizer = paddock_tokenizer::GgufTokenizer::from_hf_dir(path).ok()?;
        let opener = tokenizer.token_to_id("<|im_start|>")?;
        let assistant = tokenizer.encode("<|im_start|>assistant\n").ok()?;
        // Only the validated Flash-Next ChatML header. Unknown tokenizers keep
        // the existing grid; never infer boundaries from ordinary text IDs.
        if tokenizer.encode("<|im_start|>").ok()? != [opener]
            || assistant.first() != Some(&opener)
            || assistant.len() < 2
            || tokenizer.decode(&assistant, false).ok()? != "<|im_start|>assistant\n"
        {
            return None;
        }
        Some(Self { opener, assistant })
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Plan {
    ends: Vec<usize>,
    cuts: [usize; 2],
    #[cfg(test)]
    chunk: usize,
}

impl Plan {
    pub(super) fn new(tokens: &[u32], chunk: usize, markers: Option<&Markers>) -> Self {
        let mut points = Vec::new();
        if let Some(markers) = markers {
            for (at, &token) in tokens.iter().enumerate() {
                if token != markers.opener {
                    continue;
                }
                // We retain the latest prompt boundaries, not a dedicated
                // system-prefix checkpoint. Cutting at the second message
                // would fragment cold work without retaining that state.
                if tokens[at..].starts_with(&markers.assistant) {
                    points.push(at / BLOCK_TOKENS * BLOCK_TOKENS);
                }
            }
        }
        Self::build(tokens.len(), chunk, &points)
    }

    #[cfg(test)]
    pub(super) fn grid(length: usize, chunk: usize) -> Self {
        Self::build(length, chunk, &[])
    }

    fn build(length: usize, chunk: usize, points: &[usize]) -> Self {
        assert!(length > 0 && chunk > 0 && chunk.is_multiple_of(BLOCK_TOKENS));
        let body = length - 1;
        let minimum = 256.min(chunk);
        let (mut start, mut next) = (0, 0);
        let mut ends = Vec::new();
        let mut last = 0;
        while start < body {
            while next < points.len() && points[next] < start + minimum {
                next += 1;
            }
            let mut end = (start + chunk).min(body);
            if let Some(&point) = points.get(next)
                && point < end
            {
                end = point;
            } else if let Some(&point) = points.get(next)
                && point < body
                && balanced()
            {
                // The cut lies beyond this chunk: split the rest of its
                // segment evenly. Sizes stay multiples of 32 so the pieces
                // join one pass (see pass_rows); recomputed per piece, which
                // still depends on nothing past the cut. Small fallback
                // chunks that cannot keep both sides at the minimum keep the
                // grid (and its old rule for this cut).
                let rest = point - start;
                let size = rest
                    .div_ceil(rest.div_ceil(chunk))
                    .next_multiple_of(32)
                    .min(chunk);
                if size >= minimum && rest - size >= minimum {
                    end = start + size;
                }
            }
            last = start;
            ends.push(end);
            start = end;
        }
        // The final prompt token always uses singleton decode arithmetic.
        if body > 0
            && body.is_multiple_of(BLOCK_TOKENS)
            && ends.last().is_some_and(|&end| end == body)
            && body - last == chunk
        {
            last = body;
        }
        ends.push(length);
        let tail = length.saturating_sub(1 + BLOCK_TOKENS) / BLOCK_TOKENS * BLOCK_TOKENS;
        let cuts = if tail > last && length > 256 {
            [last, tail]
        } else if last == 0 {
            [0, 0]
        } else if points.binary_search(&last).is_ok() {
            // The message-aligned fallback is already before the mutable
            // assistant header. An extra page just before it adds a tiny
            // dispatch and a state copy without improving useful reuse.
            [last, last]
        } else {
            [last.saturating_sub(BLOCK_TOKENS), last]
        };
        Self {
            ends,
            cuts,
            #[cfg(test)]
            chunk,
        }
    }

    pub(super) fn at(&self, offset: usize) -> (usize, usize) {
        let i = self.ends.partition_point(|&end| end <= offset);
        let end = self.ends[i];
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        let logical = end - start;
        #[cfg(test)]
        let logical = if i + 1 < self.ends.len()
            && super::serving::CANONICAL_PREFILL_FOR_TEST.with(|v| v.get())
        {
            self.chunk
        } else {
            logical
        };
        (logical, end - offset)
    }

    pub(super) fn cuts(&self) -> [usize; 2] {
        self.cuts
    }

    pub(super) fn execution_at(&self, offset: usize) -> (usize, usize) {
        if self.ends.last().is_some_and(|&end| offset < end) {
            self.at(offset)
        } else {
            (1, 1)
        }
    }

    /// Bounded cold-prefill work only. Do not join short/vector tails, cross a
    /// recurrent tile boundary after a partial chunk, or include the final
    /// singleton prompt token. Callers bound `limit` by the next retained
    /// prefix cut and the scheduler's grant before calling this method.
    pub(super) fn pass_rows(&self, offset: usize, limit: usize) -> usize {
        let (logical, remaining) = self.at(offset);
        let mut count = remaining.min(limit);
        if logical < 256 || remaining < 32 {
            return count;
        }
        let mut part = remaining;
        while count < limit && part.is_multiple_of(32) {
            let (logical, remaining) = self.at(offset + count);
            if logical < 256 || remaining < 32 {
                break;
            }
            part = remaining;
            count += remaining.min(limit - count);
        }
        count
    }

    pub(super) fn until_cut(&self, offset: usize) -> usize {
        self.cuts
            .iter()
            .copied()
            .filter(|&n| n > offset)
            .min()
            .unwrap_or_else(|| *self.ends.last().expect("nonempty prompt"))
            - offset
    }

    /// Coalesce equal arithmetic classes, including a page cut inside a logical
    /// chunk. Physical slices never enter this key. This preserves the previous
    /// safe reuse of different logical row counts with identical contractions.
    pub(super) fn contract(&self, length: usize, classes: &[u16]) -> Vec<(usize, u16)> {
        let mut result: Vec<(usize, u16)> = Vec::new();
        let mut start = 0;
        for &end in &self.ends {
            if start >= length {
                break;
            }
            let class = classes[self.at(start).0];
            let stop = end.min(length);
            if let Some(last) = result.last_mut()
                && last.1 == class
            {
                last.0 = stop;
            } else {
                result.push((stop, class));
            }
            start = end;
        }
        result
    }
}

impl FlashNext {
    pub(super) fn groups_prompt_chunks(&self) -> bool {
        grouping() && self.device.tensor_accelerated() && self.capacity > self.chunk
    }

    pub(super) fn prompt_plan(&self, tokens: &[u32]) -> Plan {
        Plan::new(tokens, self.chunk, self.markers.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn markers() -> Markers {
        Markers {
            opener: 99,
            assistant: vec![99, 98, 97],
        }
    }
    fn conversation() -> Vec<u32> {
        let mut tokens = vec![5; 1700];
        tokens[0] = 99;
        tokens[670] = 99;
        tokens[1650..1653].copy_from_slice(&[99, 98, 97]);
        tokens
    }

    #[test]
    fn grouped_pass_is_bounded_and_keeps_short_tail_and_prefix_cuts() {
        let plan = Plan::grid(4096, 1024);
        assert_eq!(plan.pass_rows(0, 2048), 2048);
        assert_eq!(plan.pass_rows(2048, 2048), 2047);
        assert_eq!(plan.pass_rows(4095, 2048), 1);
        assert_eq!(plan.pass_rows(13, 2048), 1011);
        assert_eq!(plan.pass_rows(32, 2048), 2048);
        let plan = Plan::new(&conversation(), 1024, Some(&markers()));
        assert_eq!(plan.pass_rows(0, 2048), 1648);
        assert_eq!(plan.pass_rows(0, plan.until_cut(0)), 1648);
        assert_eq!(plan.pass_rows(1648, 2048), 51);
        assert_eq!(plan.execution_at(1700), (1, 1));
        assert_eq!(Plan::default().execution_at(0), (1, 1));
        for length in [1, 12, 255, 256, 257, 512, 1024, 1025, 2048, 4096, 8192] {
            let plan = Plan::grid(length, 1024);
            for offset in 0..length {
                for cap in [0, 1, 13, 32, 33, 512, 1024, 2048] {
                    let count = plan.pass_rows(offset, cap);
                    assert!(count <= cap && count <= length - offset);
                    assert!(count >= plan.at(offset).1.min(cap));
                    if offset < length - 1 {
                        assert!(offset + count < length, "final token must stay singleton");
                    }
                    let mut at = offset;
                    while at < offset + count {
                        let (_, remaining) = plan.at(at);
                        let take = remaining.min(offset + count - at);
                        if at + take < offset + count {
                            assert!(take.is_multiple_of(32));
                        }
                        at += take;
                    }
                }
            }
        }
    }

    #[test]
    fn page_aligned_message_cuts_and_singleton_end() {
        let tokens = conversation();
        let plan = Plan::new(&tokens, 1024, Some(&markers()));
        // The 1648-row segment is shared evenly (832 + 816), not 1024 + 624.
        assert_eq!(plan.ends, [832, 1648, 1699, 1700]);
        assert_eq!(plan.cuts(), [1648, 1680]);
        assert_eq!(plan.at(1648), (51, 51));
        assert_eq!(plan.at(1661), (51, 38));
        assert_eq!(plan.at(1699), (1, 1));
        let short_header = Plan::new(&tokens[..1658], 1024, Some(&markers()));
        assert_eq!(short_header.ends, [832, 1648, 1657, 1658]);
        assert_eq!(short_header.cuts(), [1648, 1648]);
        assert_eq!(short_header.until_cut(1024), 624);
    }

    /// A header just past a chunk line: the grid dropped its cut (under the
    /// 256-row minimum after 1024) and split the 70-row tail into two passes;
    /// the shared segment keeps the cut and runs [0, 1088) as one pass.
    #[test]
    fn header_past_a_chunk_line_keeps_its_cut_in_one_pass() {
        let mut tokens = vec![5; 1095];
        tokens[0] = 99;
        tokens[1089..1092].copy_from_slice(&[99, 98, 97]);
        let plan = Plan::new(&tokens, 1024, Some(&markers()));
        assert_eq!(plan.ends, [544, 1088, 1094, 1095]);
        assert_eq!(plan.cuts(), [1088, 1088]);
        assert_eq!(plan.pass_rows(0, 2048.min(plan.until_cut(0))), 1088);
        BALANCED_SEGMENTS_FOR_TEST.with(|v| v.set(false));
        let grid = Plan::new(&tokens, 1024, Some(&markers()));
        BALANCED_SEGMENTS_FOR_TEST.with(|v| v.set(true));
        assert_eq!(grid.ends, [1024, 1094, 1095]);
        assert_eq!(grid.cuts(), [1024, 1072]);
    }

    /// Every message-closed segment: pieces within the chunk, joinable
    /// (multiples of 32 before the cut), never below the 256-row minimum, one
    /// pass when the segment fits the arena, and the same split and contract
    /// once a reply and a new turn are appended.
    #[test]
    fn shared_segments_are_joinable_and_survive_appended_turns() {
        let classes = [
            super::super::super::mlx::arithmetic_classes_for(
                super::super::super::geometry::Geometry::FLASH,
            ),
            super::super::super::mlx::arithmetic_classes_for(
                super::super::super::geometry::Geometry::QWEN4,
            ),
        ];
        for chunk in [256, 512, 1024] {
            for header in (260..4200).step_by(13) {
                let mut tokens = vec![5; header + 9];
                tokens[0] = 99;
                tokens[header..header + 3].copy_from_slice(&[99, 98, 97]);
                let plan = Plan::new(&tokens, chunk, Some(&markers()));
                // The served chunk keeps every header cut in one joinable
                // pass; small fallback chunks may still drop one (the grid's
                // own rule), so for them only the reuse contract is checked.
                if chunk == 1024 {
                    let point = header / BLOCK_TOKENS * BLOCK_TOKENS;
                    assert!(plan.ends.contains(&point), "header {header}");
                    assert_eq!(plan.cuts()[0], point);
                    let mut start = 0;
                    for &end in plan.ends.iter().take_while(|&&e| e <= point) {
                        assert!(end - start <= chunk && end - start >= 256);
                        if end < point {
                            assert!((end - start).is_multiple_of(32));
                        }
                        start = end;
                    }
                    if point <= 2048 {
                        assert_eq!(plan.pass_rows(0, 2048.min(plan.until_cut(0))), point);
                    }
                }
                let point = plan.cuts()[0];
                let mut follow = tokens.clone();
                follow.extend([7; 40]);
                let next = follow.len();
                follow.extend([99, 98, 97, 5, 5, 5, 5]);
                let appended = Plan::new(&follow, chunk, Some(&markers()));
                assert_eq!(
                    plan.ends
                        .iter()
                        .take_while(|&&e| e <= point)
                        .collect::<Vec<_>>(),
                    appended
                        .ends
                        .iter()
                        .take_while(|&&e| e <= point)
                        .collect::<Vec<_>>()
                );
                for c in &classes {
                    assert_eq!(plan.contract(point, c), appended.contract(point, c));
                }
                assert!(next > point);
            }
        }
    }

    #[test]
    fn appended_turn_preserves_message_prefix_but_not_incompatible_tail() {
        let tokens = conversation();
        let mut follow = tokens.clone();
        follow.extend([6; 320]);
        let a = Plan::new(&tokens, 1024, Some(&markers()));
        let b = Plan::new(&follow, 1024, Some(&markers()));
        let classes = super::super::super::mlx::arithmetic_classes();
        assert_eq!(a.contract(1648, &classes), b.contract(1648, &classes));
        assert_ne!(a.contract(1680, &classes), b.contract(1680, &classes));
        follow[1650] = 6;
        let changed = Plan::new(&follow, 1024, Some(&markers()));
        // Without its header the follow-up is a plain grid (1024 + 995). For
        // Flash-Next those rows share 832/816's class, so the arithmetic up to
        // 1648 is identical and reuse is safe; Qwen4 separates 961-1024 from
        // 769-960, so there the changed lookahead must be refused.
        assert_eq!(a.contract(1648, &classes), changed.contract(1648, &classes));
        let qwen4 = super::super::super::mlx::arithmetic_classes_for(
            super::super::super::geometry::Geometry::QWEN4,
        );
        assert_ne!(a.contract(1648, &qwen4), changed.contract(1648, &qwen4));
        // Removing lookahead may be safe when every arithmetic class remains
        // identical. Do not discard that existing equivalence optimization.
        let mut equivalent = vec![5; 2070];
        equivalent[2002..2005].copy_from_slice(&[99, 98, 97]);
        let selected = Plan::new(&equivalent, 1024, Some(&markers()));
        equivalent[2002] = 6;
        let removed = Plan::new(&equivalent, 1024, Some(&markers()));
        assert_eq!(
            selected.contract(2000, &classes),
            removed.contract(2000, &classes)
        );
        // A shorter boundary really changes the class. Its selecting header
        // lies AFTER the retained page; token equality alone is insufficient.
        follow[1362..1365].copy_from_slice(&[99, 98, 97]);
        let selected = Plan::new(&follow, 1024, Some(&markers()));
        follow[1362] = 6;
        let removed = Plan::new(&follow, 1024, Some(&markers()));
        assert_ne!(
            selected.contract(1360, &classes),
            removed.contract(1360, &classes)
        );
    }

    #[test]
    fn grid_is_unchanged_and_grants_do_not_select_arithmetic() {
        for chunk in [128, 256, 512, 1024] {
            for length in 1..=4097 {
                let plan = Plan::grid(length, chunk);
                assert_eq!(plan.cuts(), super::super::prefix::cuts(length, chunk));
                for offset in [0, length / 2, length - 1] {
                    assert_eq!(
                        plan.at(offset),
                        super::super::serving::logical_chunk(length, offset, chunk)
                    );
                }
            }
        }
        let tokens = conversation();
        let plan = Plan::new(&tokens, 1024, Some(&markers()));
        for budget in [1, 3, 13, 32, 125, 511, 2048] {
            let mut at = 0;
            while at < tokens.len() {
                let (logical, remaining) = plan.at(at);
                let count = budget.min(remaining).min(plan.until_cut(at));
                assert!(count > 0 && count <= logical);
                for i in at..at + count {
                    assert_eq!(plan.at(i).0, logical);
                }
                at += count;
            }
        }
    }
}
