//! The processor's word timing (`CohereAsrV2Processor.align_word_timestamps`),
//! host side: torchaudio's CTC forced alignment of a text's labels on the word
//! timestamp head's log-probabilities (80 ms frames, split in two when the
//! labels need more), `merge_tokens` into one span per label, and the dynamic
//! program that moves each word's start and end onto the word boundary head's
//! 10 ms scores. Written from torchaudio's CPU kernel and the processor's
//! numpy, keeping their tie rules: the alignment prefers staying, then the
//! previous state, then the skip, on equal scores and ends on the last label
//! unless the final blank is strictly better; the placement takes the first
//! best end and, among equal running maxima, the latest position.

pub use super::casefold::casefold;

/// One CTC label alignment: the label (index into the classes the log-prob
/// rows carry) at every frame.
///
/// `lp` is `[frames][classes]` log-probabilities, `targets` the labels as
/// class indices (none of them `blank`), in order. Errors when the frames
/// cannot hold the labels (`frames < labels + adjacent repeats`).
pub fn forced_align(
    lp: &[f32],
    frames: usize,
    classes: usize,
    targets: &[usize],
    blank: usize,
) -> Result<Vec<usize>, String> {
    let l = targets.len();
    if l == 0 || frames == 0 || lp.len() < frames * classes {
        return Err("forced alignment: empty or short input".into());
    }
    if targets.iter().any(|&t| t == blank || t >= classes) {
        return Err("forced alignment: target outside the classes or blank".into());
    }
    let r = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if frames < l + r {
        return Err(format!(
            "forced alignment: {frames} frames for {l} labels with {r} repeats"
        ));
    }
    let s = 2 * l + 1;
    let ninf = f32::NEG_INFINITY;
    let label = |i: usize| {
        if i.is_multiple_of(2) {
            blank
        } else {
            targets[i / 2]
        }
    };
    let at = |t: usize, c: usize| lp[t * classes + c];
    let mut alpha = vec![[ninf; 2]; s];
    let mut back = vec![-1i8; frames * s];
    let mut start = if frames - (l + r) > 0 { 0 } else { 1 };
    let mut end = if s == 1 { 1 } else { 2 };
    for (i, a) in alpha.iter_mut().enumerate().take(end).skip(start) {
        a[0] = at(0, label(i));
    }
    for t in 1..frames {
        if frames - t <= l + r {
            if start % 2 == 1 && targets[start / 2] != targets[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if t <= l + r {
            if end % 2 == 0 && end < 2 * l && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        let (cur, prev) = (t % 2, (t - 1) % 2);
        for a in alpha.iter_mut() {
            a[cur] = ninf;
        }
        let mut lo = start;
        if start == 0 {
            alpha[0][cur] = alpha[0][prev] + at(t, blank);
            back[t * s] = 0;
            lo += 1;
        }
        for i in lo..end {
            let x0 = alpha[i][prev];
            let x1 = alpha[i - 1][prev];
            let x2 = if i % 2 != 0 && i != 1 && targets[i / 2] != targets[i / 2 - 1] {
                alpha[i - 2][prev]
            } else {
                ninf
            };
            let (best, b) = if x2 > x1 && x2 > x0 {
                (x2, 2)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1)
            } else {
                (x0, 0)
            };
            alpha[i][cur] = best + at(t, label(i));
            back[t * s + i] = b;
        }
    }
    let last = (frames - 1) % 2;
    let mut k = if alpha[s - 1][last] > alpha[s - 2][last] {
        s - 1
    } else {
        s - 2
    };
    let mut path = vec![0usize; frames];
    for t in (0..frames).rev() {
        path[t] = label(k);
        let b = back[t * s + k];
        if t > 0 {
            if b < 0 {
                return Err("forced alignment: broken back-pointer".into());
            }
            k -= b as usize;
        }
    }
    Ok(path)
}

/// torchaudio's `merge_tokens`: one `(label, start, end)` span (frames,
/// end exclusive) per run of a non-blank label.
pub fn merge_tokens(path: &[usize], blank: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < path.len() {
        let mut j = i + 1;
        while j < path.len() && path[j] == path[i] {
            j += 1;
        }
        if path[i] != blank {
            out.push((path[i], i, j));
        }
        i = j;
    }
    out
}

/// The processor's `_place_word_boundaries`: each word's start and end
/// (spectrogram frames) within `window` of its anchors, `start_1 < end_1 <=
/// start_2 < ...`, each word at least `min_duration` frames, maximizing the
/// boundary scores minus `penalty` a frame away from the anchors. None when
/// no placement satisfies the constraints.
pub fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(i64, i64)],
    window: f64,
    penalty: f64,
    min_duration: i64,
) -> Option<Vec<(i64, i64)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    const UNREACHABLE: f64 = -1e18;
    let n = start_scores.len().min(end_scores.len()) as i64;
    // per boundary: (window start, back-pointer per position)
    let mut backs: Vec<Option<(i64, Vec<i64>)>> = Vec::with_capacity(2 * anchors.len());
    let mut prev_start = 0i64;
    let mut prev_values: Vec<f64> = Vec::new();
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_index: Vec<i64> = Vec::new();
    for b in 0..2 * anchors.len() {
        let anchor = if b % 2 == 0 {
            anchors[b / 2].0
        } else {
            anchors[b / 2].1
        } as f64;
        let low = (anchor - window).floor().max(0.0) as i64;
        let high = ((anchor + window).ceil() as i64).min(n - 1);
        if low > high {
            return None;
        }
        let src = if b % 2 == 0 { start_scores } else { end_scores };
        let scores: Vec<f64> = (low..=high)
            .map(|p| src[p as usize] - penalty * (p as f64 - anchor).abs())
            .collect();
        let values: Vec<f64> = if b == 0 {
            backs.push(None);
            scores
        } else {
            let gap = if b % 2 == 1 { min_duration } else { 0 };
            let last = prev_start + prev_values.len() as i64 - 1;
            let mut idx = Vec::with_capacity(scores.len());
            let v = (low..=high)
                .zip(&scores)
                .map(|(p, &sc)| {
                    let latest = (p - gap).min(last) - prev_start;
                    let reachable = latest >= 0;
                    let l = latest.max(0) as usize;
                    let best = if reachable { prev_best[l] } else { UNREACHABLE };
                    idx.push(if reachable { prev_best_index[l] } else { 0 });
                    if best > UNREACHABLE / 2.0 {
                        sc + best
                    } else {
                        UNREACHABLE
                    }
                })
                .collect();
            backs.push(Some((prev_start, idx)));
            v
        };
        let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if max < UNREACHABLE / 2.0 {
            return None;
        }
        prev_best = Vec::with_capacity(values.len());
        prev_best_index = Vec::with_capacity(values.len());
        let mut run = f64::NEG_INFINITY;
        let mut run_i = 0i64;
        for (i, &v) in values.iter().enumerate() {
            run = run.max(v);
            prev_best.push(run);
            // among equal running maxima, the latest position
            if v >= run {
                run_i = run_i.max(i as i64);
            }
            prev_best_index.push(run_i);
        }
        prev_start = low;
        prev_values = values;
    }
    // argmax: the first best
    let mut arg = 0usize;
    for (i, &v) in prev_values.iter().enumerate() {
        if v > prev_values[arg] {
            arg = i;
        }
    }
    let mut pos = prev_start + arg as i64;
    let mut path = vec![pos];
    let mut win_start = prev_start;
    for b in (1..2 * anchors.len()).rev() {
        let (start, idx) = backs[b].as_ref()?;
        pos = start + idx[(pos - win_start) as usize];
        win_start = *start;
        path.push(pos);
    }
    path.reverse();
    Some(
        (0..anchors.len())
            .map(|w| (path[2 * w], path[2 * w + 1]))
            .collect(),
    )
}

/// `logsigmoid(x)` in f64.
pub fn log_sigmoid(x: f64) -> f64 {
    x.min(0.0) - (-x.abs()).exp().ln_1p()
}

/// What timing one chunk's text needs from the device: its labels (CTC
/// class ids, in order, the blank excluded), as class indices into the
/// sorted distinct classes the log-prob rows will carry (blank last when it
/// sorts last - it is the vocabulary's last class).
pub struct Targets {
    pub classes: Vec<u32>,
    pub targets: Vec<usize>,
    pub blank: usize,
    pub repeats: usize,
}

impl Targets {
    pub fn new(labels: &[u32], blank: u32) -> Self {
        let mut classes: Vec<u32> = labels.to_vec();
        classes.push(blank);
        classes.sort_unstable();
        classes.dedup();
        let pos = |c: u32| classes.binary_search(&c).unwrap_or(0);
        let targets = labels.iter().map(|&c| pos(c)).collect();
        let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
        let blank = pos(blank);
        Self {
            classes,
            targets,
            blank,
            repeats,
        }
    }

    /// Frames per head frame the alignment runs at: 1, or 2 when the labels
    /// and their repeats need more frames than the head has; None when even
    /// split frames are too few.
    pub fn split(&self, head_frames: usize) -> Option<usize> {
        let need = self.targets.len() + self.repeats;
        [1usize, 2].into_iter().find(|&s| head_frames * s >= need)
    }
}

/// One span per label in spectrogram frames, from the head's log-probs
/// (`[head_frames][classes]`): forced alignment at the head's frames
/// (duplicated when `split` is 2) and `merge_tokens`, each frame `sub /
/// split` spectrogram frames.
pub fn label_spans(
    t: &Targets,
    lp: &[f32],
    head_frames: usize,
    sub: usize,
) -> Result<Vec<(usize, usize)>, String> {
    let split = t.split(head_frames).ok_or_else(|| {
        format!(
            "{head_frames} frames are too few for {} CTC labels with {} adjacent repeats, even \
             with each frame split in two.",
            t.targets.len(),
            t.repeats
        )
    })?;
    let c = t.classes.len();
    let rows: Vec<f32> = if split == 1 {
        lp[..head_frames * c].to_vec()
    } else {
        lp[..head_frames * c]
            .chunks_exact(c)
            .flat_map(|r| r.iter().chain(r.iter()).copied())
            .collect()
    };
    let path = forced_align(&rows, head_frames * split, c, &t.targets, t.blank)?;
    let step = sub / split;
    Ok(merge_tokens(&path, t.blank)
        .into_iter()
        .map(|(_, a, b)| (a * step, b * step))
        .collect())
}

/// The processor's `_align_labels_across_chunks`: one text's labels (CTC
/// class ids, blank excluded) over the head frames of several chunks taken as
/// one sequence. `lps[c]` is chunk c's `[frames[c]][classes.len()]`
/// log-probabilities at `classes` (sorted, distinct, `blank` among them).
/// torchaudio aligns what is left of the labels over the chunks not yet kept
/// and the next two; where that alignment sits on a blank on both sides of
/// its first cut, it is kept up to it, otherwise the window grows from the
/// same chunk. Past the audio's end, "free frames" (every class at
/// probability 1) let the text run out anywhere; labels landing there are
/// dropped. Returns each kept label's (start, end) in head frames over all
/// chunks - as many labels as the audio holds.
pub fn align_across_chunks(
    labels: &[u32],
    blank: u32,
    classes: &[u32],
    lps: &[&[f32]],
    frames: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    let rows = lps.len();
    let nc = classes.len();
    let col = |c: u32| {
        classes
            .binary_search(&c)
            .map_err(|_| "label outside the classes".to_string())
    };
    let mut spans = Vec::new();
    let (mut first_chunk, mut first_label) = (0usize, 0usize);
    for cut in 1..=rows {
        if first_label == labels.len() {
            break;
        }
        let stop = (cut + 2).min(rows);
        let reaches_end = stop == rows;
        let end_label = if reaches_end {
            labels.len()
        } else {
            (first_label + frames[first_chunk..stop].iter().sum::<usize>()).min(labels.len())
        };
        let piece = &labels[first_label..end_label];
        let repeats = piece.windows(2).filter(|w| w[0] == w[1]).count();
        // this piece's classes (the blank last: it is the vocabulary's last)
        let mut pc: Vec<u32> = piece.to_vec();
        pc.push(blank);
        pc.sort_unstable();
        pc.dedup();
        let pcols: Vec<usize> = pc.iter().map(|&c| col(c)).collect::<Result<_, _>>()?;
        let targets: Vec<usize> = piece
            .iter()
            .map(|c| pc.binary_search(c).unwrap_or(0))
            .collect();
        let pblank = pc.binary_search(&blank).map_err(|_| "no blank")?;
        let mut lp: Vec<f32> = Vec::new();
        let mut n = 0usize;
        for c in first_chunk..stop {
            for r in lps[c].chunks_exact(nc) {
                lp.extend(pcols.iter().map(|&j| r[j]));
            }
            n += frames[c];
        }
        if !reaches_end || n < piece.len() + repeats {
            let free = piece.len() + repeats;
            lp.extend(std::iter::repeat_n(0.0f32, free * pc.len()));
            n += free;
        }
        let path = forced_align(&lp, n, pc.len(), &targets, pblank)?;
        let end: usize = frames[first_chunk..cut].iter().sum();
        if cut < rows && !(path[end - 1] == pblank && path[end] == pblank) {
            continue;
        }
        let offset: usize = frames[..first_chunk].iter().sum();
        let kept = merge_tokens(&path[..end], pblank);
        let k = kept.len();
        spans.extend(kept.into_iter().map(|(_, a, b)| (a + offset, b + offset)));
        first_chunk = cut;
        first_label += k;
    }
    Ok(spans)
}

/// The processor's `_spectrogram_spans`: head-frame spans over several
/// chunks as spectrogram frames of the whole audio, each head frame `sub`
/// frames from its own chunk's start, a span ending on a chunk's last head
/// frame ending with the chunk. `lengths` = each chunk's valid mel frames,
/// `frames` = its head frames.
pub fn spectrogram_spans(
    spans: &[(usize, usize)],
    lengths: &[usize],
    frames: &[usize],
    sub: usize,
) -> Vec<(usize, usize)> {
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    let mut chunk_start = 0usize;
    for (&len, &n) in lengths.iter().zip(frames) {
        for i in 0..n {
            starts.push(chunk_start + sub * i);
            ends.push(chunk_start + len);
        }
        chunk_start += len;
    }
    spans
        .iter()
        .map(|&(a, b)| (starts[a], (starts[b - 1] + sub).min(ends[b - 1])))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_follows_the_peaks() {
        // classes: 0 = a, 1 = b, 2 = blank; frames peak at a, blank, b, b
        let lp = [
            -0.1f32, -5.0, -3.0, //
            -4.0, -4.0, -0.1, //
            -5.0, -0.2, -2.0, //
            -5.0, -0.1, -3.0,
        ];
        let p = forced_align(&lp, 4, 3, &[0, 1], 2).unwrap();
        assert_eq!(p, vec![0, 2, 1, 1]);
        assert_eq!(merge_tokens(&p, 2), vec![(0, 0, 1), (1, 2, 4)]);
    }

    #[test]
    fn repeated_labels_need_a_blank_between() {
        let lp = [-0.1f32, -2.0, -0.1, -2.0, -2.0, -0.1];
        // classes 0 = a, 1 = blank; "a a" over 3 frames must be a, blank, a
        let p = forced_align(&lp, 3, 2, &[0, 0], 1).unwrap();
        assert_eq!(p, vec![0, 1, 0]);
        assert!(forced_align(&lp, 2, 2, &[0, 0], 1).is_err());
    }

    #[test]
    fn placement_keeps_order_and_duration() {
        let n = 60;
        let mut s = vec![-10.0f64; n];
        let mut e = vec![-10.0f64; n];
        s[10] = 0.0;
        e[20] = 0.0;
        s[22] = 0.0;
        e[40] = 0.0;
        let got = place_word_boundaries(&s, &e, &[(12, 18), (24, 38)], 48.0, 0.05, 6).unwrap();
        assert_eq!(got, vec![(10, 20), (22, 40)]);
        // too short a span for two 6-frame words
        assert!(place_word_boundaries(&s[..8], &e[..8], &[(1, 2), (3, 4)], 2.0, 0.05, 6).is_none());
    }

    #[test]
    fn targets_index_the_distinct_classes() {
        let t = Targets::new(&[7, 3, 3, 9], 14964);
        assert_eq!(t.classes, vec![3, 7, 9, 14964]);
        assert_eq!(t.targets, vec![1, 0, 0, 2]);
        assert_eq!(t.blank, 3);
        assert_eq!(t.repeats, 1);
        assert_eq!(t.split(5), Some(1));
        assert_eq!(t.split(3), Some(2));
        assert_eq!(t.split(2), None);
    }
}
