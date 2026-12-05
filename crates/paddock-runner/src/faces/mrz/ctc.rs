//! Reading a zone's line out of the recognizer's CTC frames against the
//! format: exactly as many characters as the line holds, each from the set
//! Doc 9303 allows at its position - letters (and `<`) where only letters
//! stand, digits where only digits do, letters and digits in the numbers
//! and optional data, `M` / `F` / `X` / `<` for the sex. It is a reading
//! within the zone's own grammar, not a language model: a position never
//! gets a character its set does not allow, and never one the frames do not
//! carry.
//!
//! The recognizer reads 18,708 characters; an MRZ symbol is the glyph shape
//! it stands for, so a symbol's score at a frame is the summed probability
//! of the dictionary characters of that shape: a letter with its lower case
//! (the zone has no case), `<` with the look-alikes Doc 9303 readers map to
//! it (`«` `‹` `(` `[` `{` ...), and - only where the position holds letters
//! alone - a letter with the digit of its shape (`0` O, `1` I, `2` Z, `5` S,
//! `6` G, `8` B: PP-OCRv6 reads OCR-B's round O as a zero). Positions that
//! are digits by definition read the look-alike letters the parser maps to
//! their digits (`O` `Q` `D` `I` `L` `Z` `S` `G` `B`) as symbols of their
//! own, so such a read is reported read-as-letter, used-as-digit.
//!
//! The decoder is exact: the best CTC path (Viterbi) whose labels spell an
//! L-character string in the sets - states (position, symbol) plus a blank
//! between positions, the same symbol twice in a row only through a blank.
//! A character's confidence is its symbol's highest probability over the
//! frames the path gives it, in the recognizer's full softmax.

use std::collections::HashMap;

use super::parse::Format;

/// What a position of a zone may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Class {
    /// `A`-`Z` and `<`
    Letter,
    /// `0`-`9`, `<` and the look-alike letters the parser maps to digits
    Digit,
    /// `A`-`Z`, `0`-`9` and `<`
    Alnum,
    /// `M`, `F`, `X`, `<`
    Sex,
}

/// Each line's classes, position by position (Doc 9303 parts 4 and 5).
pub(crate) fn classes(f: Format) -> Vec<Vec<Class>> {
    use Class::*;
    let seg = |parts: &[(usize, Class)]| -> Vec<Class> {
        parts
            .iter()
            .flat_map(|&(n, c)| std::iter::repeat_n(c, n))
            .collect()
    };
    match f {
        Format::TD3 => vec![
            seg(&[(44, Letter)]),
            seg(&[
                (9, Alnum),
                (1, Digit),
                (3, Letter),
                (7, Digit),
                (1, Sex),
                (7, Digit),
                (14, Alnum),
                (2, Digit),
            ]),
        ],
        Format::TD2 => vec![
            seg(&[(36, Letter)]),
            seg(&[
                (9, Alnum),
                (1, Digit),
                (3, Letter),
                (7, Digit),
                (1, Sex),
                (7, Digit),
                (7, Alnum),
                (1, Digit),
            ]),
        ],
        Format::TD1 => vec![
            seg(&[(5, Letter), (9, Alnum), (1, Digit), (15, Alnum)]),
            seg(&[
                (7, Digit),
                (1, Sex),
                (7, Digit),
                (3, Letter),
                (11, Alnum),
                (1, Digit),
            ]),
            seg(&[(30, Letter)]),
        ],
    }
}

const UPPER: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const DIGITS: &str = "0123456789";
/// Characters a reader takes for the filler.
const FILLER_LOOKS: &str = "«‹([{く＜";
/// The look-alike letters a digit position may read.
const DIGIT_LOOKS: &str = "OQDILZSGB";
/// At a letters-only position, the digit a letter's shape shares.
const LETTER_DIGIT: [(char, char); 6] = [
    ('O', '0'),
    ('I', '1'),
    ('Z', '2'),
    ('S', '5'),
    ('G', '6'),
    ('B', '8'),
];

/// The characters the decoder wants the recognizer's probabilities of (the
/// subset after the blank): the MRZ set, the lower case, the filler's
/// look-alikes.
pub(crate) fn wanted() -> impl Iterator<Item = char> {
    "<".chars()
        .chain(DIGITS.chars())
        .chain(UPPER.chars())
        .chain(UPPER.chars().map(|c| c.to_ascii_lowercase()))
        .chain(FILLER_LOOKS.chars())
}

/// A class's symbols, each with the subset columns its score sums.
type Symbols = Vec<(char, Vec<usize>)>;

/// The symbols of each class over a recognizer's subset.
pub(crate) struct Grammar {
    sets: HashMap<Class, Symbols>,
    /// columns a frame row holds (blank included)
    pub k: usize,
}

impl Grammar {
    /// The grammar over a subset whose columns after the blank are `chars`
    /// (in order); None unless the MRZ set is all there.
    pub(crate) fn new(chars: &[char]) -> Option<Self> {
        let col: HashMap<char, usize> =
            chars.iter().enumerate().map(|(i, &c)| (c, i + 1)).collect();
        for c in "<".chars().chain(DIGITS.chars()).chain(UPPER.chars()) {
            col.get(&c)?;
        }
        let cols = |c: char, more: &[char]| -> Vec<usize> {
            std::iter::once(c)
                .chain(c.to_lowercase().filter(|l| *l != c))
                .chain(more.iter().copied())
                .filter_map(|ch| col.get(&ch).copied())
                .collect()
        };
        let filler: Vec<char> = FILLER_LOOKS.chars().collect();
        let fill = ('<', cols('<', &filler));
        let letter = |c: char| -> (char, Vec<usize>) {
            let d: Vec<char> = LETTER_DIGIT
                .iter()
                .filter(|(l, _)| *l == c)
                .map(|(_, d)| *d)
                .collect();
            (c, cols(c, &d))
        };
        let plain = |c: char| (c, cols(c, &[]));
        let mut sets = HashMap::new();
        sets.insert(
            Class::Letter,
            std::iter::once(fill.clone())
                .chain(UPPER.chars().map(letter))
                .collect(),
        );
        sets.insert(
            Class::Digit,
            std::iter::once(fill.clone())
                .chain(DIGITS.chars().map(plain))
                .chain(DIGIT_LOOKS.chars().map(plain))
                .collect(),
        );
        sets.insert(
            Class::Alnum,
            std::iter::once(fill.clone())
                .chain(DIGITS.chars().map(plain))
                .chain(UPPER.chars().map(plain))
                .collect(),
        );
        sets.insert(
            Class::Sex,
            std::iter::once(fill)
                .chain("MFX".chars().map(plain))
                .collect(),
        );
        Some(Self {
            sets,
            k: chars.len() + 1,
        })
    }

    /// Per frame, each symbol of `c`'s log score: the log of its columns'
    /// summed probability.
    fn scores(&self, c: Class, lp: &[f32], frames: usize) -> Vec<f32> {
        let set = &self.sets[&c];
        let mut out = Vec::with_capacity(frames * set.len());
        for t in 0..frames {
            let row = &lp[t * self.k..(t + 1) * self.k];
            for (_, cols) in set {
                let m = cols
                    .iter()
                    .map(|&i| row[i])
                    .fold(f32::NEG_INFINITY, f32::max);
                let s = if m == f32::NEG_INFINITY {
                    m
                } else {
                    m + cols.iter().map(|&i| (row[i] - m).exp()).sum::<f32>().ln()
                };
                out.push(s);
            }
        }
        out
    }
}

/// One line's reading.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Read {
    pub text: String,
    /// each character's probability (its shape's, full softmax)
    pub conf: Vec<f32>,
    /// the path's log-probability
    pub score: f32,
}

const NEG: f32 = f32::NEG_INFINITY;

/// The best reading of `classes.len()` characters from log-probabilities
/// `lp` [frames][g.k] (blank, then the grammar's subset); None when the
/// frames cannot hold that many characters.
pub(crate) fn decode(lp: &[f32], frames: usize, classes: &[Class], g: &Grammar) -> Option<Read> {
    let l = classes.len();
    if l == 0 || frames < l || lp.len() < frames * g.k {
        return None;
    }
    // each class's symbol scores, once
    let mut tables: HashMap<Class, Vec<f32>> = HashMap::new();
    for &c in classes {
        tables.entry(c).or_insert_with(|| g.scores(c, lp, frames));
    }
    let sets: Vec<&Symbols> = classes.iter().map(|c| &g.sets[c]).collect();
    let tab: Vec<&Vec<f32>> = classes.iter().map(|c| &tables[c]).collect();
    let width: Vec<usize> = sets.iter().map(|s| s.len()).collect();
    let sc = |t: usize, j: usize, i: usize| tab[j][t * width[j] + i];
    let blank = |t: usize| lp[t * g.k];
    // state layout: position j's symbols from off[j], then blank j at
    // blank_at + j (blank j precedes position j; blank l closes the line)
    let mut off = Vec::with_capacity(l);
    let mut n = 0;
    for &w in &width {
        off.push(n);
        n += w;
    }
    let blank_at = n;
    let states = n + l + 1;
    // back pointers: for a symbol state, 0 stay, 1 from the blank before
    // it, 2 + i from the previous position's symbol i; for a blank, 0 stay,
    // 1 + i from the previous position's symbol i
    let mut back = vec![0u8; frames * states];
    let mut cur = vec![NEG; states];
    cur[blank_at] = blank(0);
    for i in 0..width[0] {
        cur[off[0] + i] = sc(0, 0, i);
    }
    let mut next = vec![NEG; states];
    let mut top: Vec<(f32, usize, f32, usize)> = vec![(NEG, 0, NEG, usize::MAX); l];
    for t in 1..frames {
        // the best and second-best symbol of each position at t - 1
        for j in 0..l {
            let (mut b1, mut i1, mut b2, mut i2) = (NEG, 0, NEG, usize::MAX);
            for i in 0..width[j] {
                let v = cur[off[j] + i];
                if v > b1 {
                    (b2, i2, b1, i1) = (b1, i1, v, i);
                } else if v > b2 {
                    (b2, i2) = (v, i);
                }
            }
            top[j] = (b1, i1, b2, i2);
        }
        let bl = blank(t);
        let row = &mut back[t * states..(t + 1) * states];
        for j in 0..=l {
            let s = blank_at + j;
            let (mut v, mut p) = (cur[s], 0u8);
            if j > 0 && top[j - 1].0 > v {
                (v, p) = (top[j - 1].0, 1 + top[j - 1].1 as u8);
            }
            next[s] = v + bl;
            row[s] = p;
        }
        for j in 0..l {
            for i in 0..width[j] {
                let s = off[j] + i;
                let sym = sets[j][i].0;
                let (mut v, mut p) = (cur[s], 0u8);
                if cur[blank_at + j] > v {
                    (v, p) = (cur[blank_at + j], 1);
                }
                if j > 0 {
                    // a different symbol of the previous position, no blank
                    // between (the same one needs the blank)
                    let (b1, i1, b2, i2) = top[j - 1];
                    let (pv, pi) = if sets[j - 1][i1].0 != sym {
                        (b1, i1)
                    } else if i2 != usize::MAX && sets[j - 1][i2].0 != sym {
                        (b2, i2)
                    } else {
                        (NEG, 0)
                    };
                    if pv > v {
                        (v, p) = (pv, 2 + pi as u8);
                    }
                }
                next[s] = if v == NEG { NEG } else { v + sc(t, j, i) };
                row[s] = p;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    // the path ends on the last symbol or the blank after it
    let mut end = (cur[blank_at + l], blank_at + l);
    for i in 0..width[l - 1] {
        let s = off[l - 1] + i;
        if cur[s] > end.0 {
            end = (cur[s], s);
        }
    }
    if end.0 == NEG {
        return None;
    }
    // walk back: the state at every frame
    let pos_of = |s: usize| -> (usize, usize) {
        let j = off.partition_point(|&o| o <= s) - 1;
        (j, s - off[j])
    };
    let mut chosen = vec![None::<char>; l];
    let mut conf = vec![0f32; l];
    let mut s = end.1;
    for t in (0..frames).rev() {
        let p = back[t * states + s] as usize;
        if s < blank_at {
            let (j, i) = pos_of(s);
            chosen[j] = Some(sets[j][i].0);
            conf[j] = conf[j].max(sc(t, j, i).exp());
            if t == 0 {
                break;
            }
            s = match p {
                0 => s,
                1 => blank_at + j,
                q => off[j - 1] + (q - 2),
            };
        } else {
            if t == 0 {
                break;
            }
            let j = s - blank_at;
            s = match p {
                0 => s,
                q => off[j - 1] + (q - 1),
            };
        }
    }
    let text: Option<String> = chosen.into_iter().collect();
    Some(Read {
        text: text?,
        conf,
        score: end.0,
    })
}

#[cfg(test)]
mod tests {
    use super::super::parse::digit_positions;
    use super::*;

    fn grammar() -> (Grammar, Vec<char>) {
        let chars: Vec<char> = wanted().collect();
        (Grammar::new(&chars).unwrap(), chars)
    }

    fn col(chars: &[char], c: char) -> usize {
        chars.iter().position(|&x| x == c).unwrap() + 1
    }

    /// frames that spell `frames` (a char per frame, '-' blank), the named
    /// column at `hi`, the rest sharing what is left
    fn lp(chars: &[char], frames: &str, hi: f32) -> Vec<f32> {
        let k = chars.len() + 1;
        let mut v = Vec::new();
        for f in frames.chars() {
            let c = if f == '-' { 0 } else { col(chars, f) };
            let lo = ((1.0 - hi) / (k - 1) as f32).ln();
            for i in 0..k {
                v.push(if i == c { hi.ln() } else { lo });
            }
        }
        v
    }

    #[test]
    fn reads_what_the_frames_spell() {
        let (g, ch) = grammar();
        let f = "--P-<<-U-T-O-";
        let r = decode(&lp(&ch, f, 0.9), f.len(), &[Class::Letter; 5], &g).unwrap();
        assert_eq!(r.text, "P<UTO");
        assert!(r.conf.iter().all(|&c| c >= 0.9 - 1e-4));
    }

    #[test]
    fn repeats_need_a_blank() {
        let (g, ch) = grammar();
        let r = decode(&lp(&ch, "<-<", 0.9), 3, &[Class::Letter; 2], &g).unwrap();
        assert_eq!(r.text, "<<");
        let r = decode(&lp(&ch, "<<A", 0.9), 3, &[Class::Letter; 2], &g).unwrap();
        assert_eq!(r.text, "<A");
    }

    #[test]
    fn a_digit_position_never_reads_an_outside_letter() {
        let (g, ch) = grammar();
        // the frames say 'A' where only digits (and look-alikes) may stand
        let mut v = lp(&ch, "-A-", 0.9);
        v[g.k + col(&ch, '4')] = 0.05f32.ln();
        let r = decode(&v, 3, &[Class::Digit], &g).unwrap();
        assert_eq!(r.text, "4");
        assert!((r.conf[0] - 0.05).abs() < 1e-4);
    }

    #[test]
    fn a_digit_position_keeps_a_look_alike_letter() {
        let (g, ch) = grammar();
        let r = decode(&lp(&ch, "-O-", 0.9), 3, &[Class::Digit], &g).unwrap();
        assert_eq!(r.text, "O");
    }

    #[test]
    fn a_letter_position_reads_a_zero_as_its_letter_with_its_mass() {
        let (g, ch) = grammar();
        let r = decode(&lp(&ch, "-0-", 0.9), 3, &[Class::Letter], &g).unwrap();
        assert_eq!(r.text, "O");
        assert!(r.conf[0] > 0.9, "{}", r.conf[0]);
        // an alnum position keeps the zero
        let r = decode(&lp(&ch, "-0-", 0.9), 3, &[Class::Alnum], &g).unwrap();
        assert_eq!(r.text, "0");
    }

    #[test]
    fn case_and_filler_look_alikes_count_for_the_symbol() {
        let (g, ch) = grammar();
        let r = decode(&lp(&ch, "-a-«-", 0.9), 5, &[Class::Alnum; 2], &g).unwrap();
        assert_eq!(r.text, "A<");
        assert!(r.conf.iter().all(|&c| c > 0.9));
    }

    #[test]
    fn classes_match_the_parser() {
        for f in [Format::TD1, Format::TD2, Format::TD3] {
            let c = classes(f);
            assert_eq!(c.len(), f.lines());
            assert!(c.iter().all(|l| l.len() == f.width()));
            let mut digits: Vec<(usize, usize)> = Vec::new();
            for (ln, l) in c.iter().enumerate() {
                for (i, &k) in l.iter().enumerate() {
                    if k == Class::Digit {
                        digits.push((ln, i));
                    }
                }
            }
            assert_eq!(digits, digit_positions(f), "{f:?}");
        }
    }

    #[test]
    fn too_few_frames() {
        let (g, ch) = grammar();
        assert!(decode(&lp(&ch, "AB", 0.9), 2, &[Class::Letter; 3], &g).is_none());
    }

    #[test]
    fn exact_against_brute_force() {
        // three Sex positions (symbols <, M, F, X, each a group of columns)
        // over five random frames: every frame labelling by brute force,
        // its best CTC path against the decoder's
        let (g, _) = grammar();
        let k = g.k;
        let frames = 5;
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / (1u64 << 31) as f32
        };
        let syms = &g.sets[&Class::Sex];
        for _ in 0..20 {
            let mut v = vec![0f32; frames * k];
            for t in 0..frames {
                let mut z = 0.0;
                for i in 0..k {
                    let e = rnd() + 0.01;
                    v[t * k + i] = e;
                    z += e;
                }
                for i in 0..k {
                    v[t * k + i] = (v[t * k + i] / z).ln();
                }
            }
            let r = decode(&v, frames, &[Class::Sex; 3], &g).unwrap();
            let score = |t: usize, label: usize| -> f32 {
                if label == 0 {
                    return v[t * k];
                }
                let cols = &syms[label - 1].1;
                cols.iter().map(|&i| v[t * k + i].exp()).sum::<f32>().ln()
            };
            let mut best = (f32::NEG_INFINITY, String::new());
            let mut idx = vec![0usize; frames];
            loop {
                let mut out = String::new();
                let mut prev = usize::MAX;
                let mut s = 0f32;
                for (t, &lab) in idx.iter().enumerate() {
                    s += score(t, lab);
                    if lab != prev && lab != 0 {
                        out.push(syms[lab - 1].0);
                    }
                    prev = lab;
                }
                if out.len() == 3 && s > best.0 {
                    best = (s, out);
                }
                let mut i = 0;
                while i < frames {
                    idx[i] += 1;
                    if idx[i] <= syms.len() {
                        break;
                    }
                    idx[i] = 0;
                    i += 1;
                }
                if i == frames {
                    break;
                }
            }
            assert_eq!(r.text, best.1);
            assert!((r.score - best.0).abs() < 1e-3, "{} vs {}", r.score, best.0);
        }
    }
}
