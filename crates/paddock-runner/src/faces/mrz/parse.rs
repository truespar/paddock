//! Machine readable zones, ICAO Doc 9303 parts 3 to 5: the three formats,
//! their check digits, the fields - and the only corrections a read may
//! get, each one confirmed by a check digit or by the format itself:
//!
//! - a position that is a digit by definition (the dates and every check
//!   digit) maps a look-alike letter to its digit (`O`/`Q`/`D` 0, `I`/`L` 1,
//!   `Z` 2, `S` 5, `G` 6, `B` 8); the check digits then decide;
//! - the document number, only when its check digit fails: its ambiguous
//!   characters (`0`/`O`, `1`/`I`, `2`/`Z`, `5`/`S`, `8`/`B`, at most six)
//!   are swapped, one change first, then two, and a reading is taken only
//!   when it is the single one holding at that number of changes - a mod-10
//!   check lets a wrong reading through one time in ten, so two readings
//!   that hold are a tie, not a choice. A TD1 number running on into the
//!   optional data is left as read;
//! - TD3's personal number (the optional data, under a check digit of its
//!   own), only when its check digit fails, and only its `0` / `O`: beyond
//!   the document-number-only rule of most readers, because the recognizer
//!   cannot tell OCR-B's O from its zero and only the check digit can. The
//!   misread repeats within a number, so fewer changes are no likelier than
//!   more: a reading is taken only when it is the one holding among every
//!   change of at most two of them (with two misreads or fewer a wrong
//!   reading can then never pass). TD1 / TD2 optional data has no check
//!   digit of its own and is left as read;
//! - a line one character short or long (a misread run of fillers at its
//!   end) is padded with `<` or cut, and `«` `‹` `(` `[` `{` read where `<`
//!   stands are `<`.
//!
//! Names and the other letter fields are never corrected. Nothing here logs:
//! the zone is personal data.

use serde::Serialize;

/// The three layouts: (lines, characters a line).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Format {
    /// ID cards, 3 x 30
    TD1,
    /// some ID cards and older documents, 2 x 36
    TD2,
    /// passports, 2 x 44
    TD3,
}

impl Format {
    pub fn lines(self) -> usize {
        match self {
            Format::TD1 => 3,
            _ => 2,
        }
    }

    pub fn width(self) -> usize {
        match self {
            Format::TD1 => 30,
            Format::TD2 => 36,
            Format::TD3 => 44,
        }
    }

    /// The layout of `n` lines about `len` characters long (one either way).
    pub fn of(n: usize, len: usize) -> Option<Format> {
        [Format::TD1, Format::TD2, Format::TD3]
            .into_iter()
            .find(|f| f.lines() == n && len.abs_diff(f.width()) <= 1)
    }
}

/// One correction made: where (1-based line and position), what was read
/// and what is used (an empty string for a character added or cut).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Correction {
    pub line: usize,
    pub position: usize,
    pub read: String,
    pub used: String,
    /// `filler` (a `<` look-alike or a line one short / long), `digit` (a
    /// look-alike letter where a digit stands) or `document_number` (a swap
    /// its check digit confirms)
    pub reason: &'static str,
}

/// The check digits a format carries, each `None` when the format has none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Checks {
    pub document_number: bool,
    pub birth_date: bool,
    pub expiry_date: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optional_data: Option<bool>,
    pub composite: bool,
}

impl Checks {
    pub fn all(&self) -> bool {
        self.document_number
            && self.birth_date
            && self.expiry_date
            && self.optional_data.unwrap_or(true)
            && self.composite
    }
}

/// The fields, fillers taken out (`<` between words is a space in names).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Fields {
    pub document_code: String,
    pub issuing_state: String,
    pub document_number: String,
    pub nationality: String,
    pub surnames: String,
    pub given_names: String,
    pub birth_date: String,
    pub sex: String,
    pub expiry_date: String,
    pub optional_data: String,
    /// TD1's second optional field (line 2, 19-29)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optional_data_2: Option<String>,
}

/// A zone read through the format: the lines the fields come from (after
/// the corrections), the checks, the corrections and the fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parsed {
    pub format: Format,
    pub lines: Vec<String>,
    pub checks: Checks,
    pub valid: bool,
    pub corrected: Vec<Correction>,
    pub fields: Fields,
}

/// A character's value in a check digit: `0`-`9` as is, `A`-`Z` 10 to 35,
/// `<` 0.
fn value(c: char) -> Option<u32> {
    match c {
        '0'..='9' => Some(c as u32 - '0' as u32),
        'A'..='Z' => Some(c as u32 - 'A' as u32 + 10),
        '<' => Some(0),
        _ => None,
    }
}

/// The check digit over `s`: values times 7, 3, 1 repeating, summed, mod 10.
/// None when a character is outside the MRZ set.
pub fn check_digit(s: &[char]) -> Option<u32> {
    let mut sum = 0u32;
    for (i, &c) in s.iter().enumerate() {
        sum += value(c)? * [7, 3, 1][i % 3];
    }
    Some(sum % 10)
}

/// Whether the digit `d` checks `s` (`<` as a check digit stands for 0 only
/// where the field may be empty - the optional data's).
fn holds(s: &[char], d: char, empty_ok: bool) -> bool {
    let want = match d {
        '0'..='9' => d as u32 - '0' as u32,
        '<' if empty_ok => 0,
        _ => return false,
    };
    check_digit(s) == Some(want)
}

/// A letter read where a digit stands, and the digit it is taken for.
fn digit_for(c: char) -> Option<char> {
    Some(match c {
        'O' | 'Q' | 'D' => '0',
        'I' | 'L' => '1',
        'Z' => '2',
        'S' => '5',
        'G' => '6',
        'B' => '8',
        _ => return None,
    })
}

/// The other reading of an ambiguous document-number character.
fn swap(c: char) -> Option<char> {
    Some(match c {
        '0' => 'O',
        'O' => '0',
        '1' => 'I',
        'I' => '1',
        '2' => 'Z',
        'Z' => '2',
        '5' => 'S',
        'S' => '5',
        '8' => 'B',
        'B' => '8',
        _ => return None,
    })
}

/// The most ambiguous characters a document number is tried with.
const MAX_AMBIGUOUS: usize = 6;

/// 0-based ranges of the fields a check digit covers, by format: (line,
/// start, end) slices concatenated, and the check digit's (line, index).
struct Layout {
    number: (usize, usize, usize, usize),
    birth: (usize, usize, usize, usize),
    expiry: (usize, usize, usize, usize),
    optional: Option<(usize, usize, usize, usize)>,
    composite: (&'static [(usize, usize, usize)], (usize, usize)),
    /// positions that are digits by definition: (line, 0-based index)
    digits: &'static [(usize, usize)],
}

const TD3_COMPOSITE: [(usize, usize, usize); 3] = [(1, 0, 10), (1, 13, 20), (1, 21, 43)];
const TD2_COMPOSITE: [(usize, usize, usize); 3] = [(1, 0, 10), (1, 13, 20), (1, 21, 35)];
const TD1_COMPOSITE: [(usize, usize, usize); 4] = [(0, 5, 30), (1, 0, 7), (1, 8, 15), (1, 18, 29)];

const TD3_DIGITS: [(usize, usize); 17] = [
    (1, 9),
    (1, 13),
    (1, 14),
    (1, 15),
    (1, 16),
    (1, 17),
    (1, 18),
    (1, 19),
    (1, 21),
    (1, 22),
    (1, 23),
    (1, 24),
    (1, 25),
    (1, 26),
    (1, 27),
    (1, 42),
    (1, 43),
];
const TD2_DIGITS: [(usize, usize); 16] = [
    (1, 9),
    (1, 13),
    (1, 14),
    (1, 15),
    (1, 16),
    (1, 17),
    (1, 18),
    (1, 19),
    (1, 21),
    (1, 22),
    (1, 23),
    (1, 24),
    (1, 25),
    (1, 26),
    (1, 27),
    (1, 35),
];
const TD1_DIGITS: [(usize, usize); 16] = [
    (0, 14),
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 8),
    (1, 9),
    (1, 10),
    (1, 11),
    (1, 12),
    (1, 13),
    (1, 14),
    (1, 29),
];

fn layout(f: Format) -> Layout {
    match f {
        Format::TD3 => Layout {
            number: (1, 0, 9, 9),
            birth: (1, 13, 19, 19),
            expiry: (1, 21, 27, 27),
            optional: Some((1, 28, 42, 42)),
            composite: (&TD3_COMPOSITE, (1, 43)),
            digits: &TD3_DIGITS,
        },
        Format::TD2 => Layout {
            number: (1, 0, 9, 9),
            birth: (1, 13, 19, 19),
            expiry: (1, 21, 27, 27),
            optional: None,
            composite: (&TD2_COMPOSITE, (1, 35)),
            digits: &TD2_DIGITS,
        },
        Format::TD1 => Layout {
            number: (0, 5, 14, 14),
            birth: (1, 0, 6, 6),
            expiry: (1, 8, 14, 14),
            optional: None,
            composite: (&TD1_COMPOSITE, (1, 29)),
            digits: &TD1_DIGITS,
        },
    }
}

/// The positions (line, index) that are digits by definition.
#[cfg(test)]
pub fn digit_positions(f: Format) -> &'static [(usize, usize)] {
    layout(f).digits
}

/// A TD1 document number longer than nine characters: position 15 is `<`
/// and the rest runs on into the optional data, its check digit last before
/// the first filler. The full number and its check digit, or None.
fn td1_long_number(l1: &[char]) -> Option<(Vec<char>, char)> {
    if l1[14] != '<' || l1[15] == '<' {
        return None;
    }
    let run: Vec<char> = l1[15..30]
        .iter()
        .copied()
        .take_while(|&c| c != '<')
        .collect();
    let (&check, rest) = run.split_last()?;
    let mut n: Vec<char> = l1[5..14].to_vec();
    n.extend_from_slice(rest);
    Some((n, check))
}

fn checks(f: Format, l: &[Vec<char>]) -> Checks {
    let lay = layout(f);
    let field = |(ln, a, b, _): (usize, usize, usize, usize)| &l[ln][a..b];
    let digit = |(ln, _, _, d): (usize, usize, usize, usize)| l[ln][d];
    let document_number = match (f, td1_long_number(&l[0])) {
        (Format::TD1, Some((n, d))) => holds(&n, d, false),
        _ => holds(field(lay.number), digit(lay.number), false),
    };
    let (parts, (cl, ci)) = lay.composite;
    let composite: Vec<char> = parts
        .iter()
        .flat_map(|&(ln, a, b)| l[ln][a..b].iter().copied())
        .collect();
    Checks {
        document_number,
        birth_date: holds(field(lay.birth), digit(lay.birth), false),
        expiry_date: holds(field(lay.expiry), digit(lay.expiry), false),
        optional_data: lay.optional.map(|o| holds(field(o), digit(o), true)),
        composite: holds(&composite, l[cl][ci], false),
    }
}

/// Fillers off the end; `<` between the words of a field is a space.
fn text(s: &[char]) -> String {
    let t: String = s.iter().collect();
    t.trim_end_matches('<')
        .split('<')
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `SURNAMES<<GIVEN<NAMES`: the surnames and the given names.
fn names(s: &[char]) -> (String, String) {
    let t: String = s.iter().collect();
    let t = t.trim_end_matches('<');
    match t.split_once("<<") {
        Some((sur, given)) => (
            text(&sur.chars().collect::<Vec<_>>()),
            text(&given.chars().collect::<Vec<_>>()),
        ),
        None => (text(&t.chars().collect::<Vec<_>>()), String::new()),
    }
}

fn fields(f: Format, l: &[Vec<char>]) -> Fields {
    let s = |ln: usize, a: usize, b: usize| -> String { l[ln][a..b].iter().collect() };
    let code = text(&l[0][0..2]);
    let state = text(&l[0][2..5]);
    match f {
        Format::TD3 | Format::TD2 => {
            let (sur, given) = names(&l[0][5..]);
            let opt_end = if f == Format::TD3 { 42 } else { 35 };
            Fields {
                document_code: code,
                issuing_state: state,
                document_number: text(&l[1][0..9]),
                nationality: text(&l[1][10..13]),
                surnames: sur,
                given_names: given,
                birth_date: s(1, 13, 19),
                sex: s(1, 20, 21),
                expiry_date: s(1, 21, 27),
                optional_data: text(&l[1][28..opt_end]),
                optional_data_2: None,
            }
        }
        Format::TD1 => {
            let (sur, given) = names(&l[2]);
            let (number, optional) = match td1_long_number(&l[0]) {
                Some((n, _)) => {
                    // the continuation and its check digit, then the rest
                    let used = n.len() - 9 + 1;
                    (n.iter().collect::<String>(), text(&l[0][15 + used..30]))
                }
                None => (text(&l[0][5..14]), text(&l[0][15..30])),
            };
            Fields {
                document_code: code,
                issuing_state: state,
                document_number: number,
                nationality: text(&l[1][15..18]),
                surnames: sur,
                given_names: given,
                birth_date: s(1, 0, 6),
                sex: s(1, 7, 8),
                expiry_date: s(1, 8, 14),
                optional_data: optional,
                optional_data_2: Some(text(&l[1][18..29])),
            }
        }
    }
}

/// The single document-number reading its check digit confirms at the
/// fewest swaps (one, then two), or None - no failing check, too many
/// ambiguous characters, nothing holds, or a tie.
fn fix_number(number: &[char], digit: char) -> Option<Vec<usize>> {
    if holds(number, digit, false) {
        return None;
    }
    let amb: Vec<usize> = (0..number.len())
        .filter(|&i| swap(number[i]).is_some())
        .collect();
    if amb.is_empty() || amb.len() > MAX_AMBIGUOUS {
        return None;
    }
    let try_set = |set: &[usize]| {
        let mut n = number.to_vec();
        for &i in set {
            n[i] = swap(n[i]).unwrap_or(n[i]);
        }
        holds(&n, digit, false)
    };
    let ones: Vec<Vec<usize>> = amb
        .iter()
        .map(|&i| vec![i])
        .filter(|s| try_set(s))
        .collect();
    match ones.len() {
        1 => return ones.into_iter().next(),
        n if n > 1 => return None,
        _ => {}
    }
    let mut twos = Vec::new();
    for (k, &i) in amb.iter().enumerate() {
        for &j in &amb[k + 1..] {
            if try_set(&[i, j]) {
                twos.push(vec![i, j]);
            }
        }
    }
    (twos.len() == 1).then(|| twos.remove(0))
}

/// TD3's personal number when its check digit fails: the one reading,
/// among every change of at most two of its `0` / `O` (each to the other),
/// whose check digit holds - None when none or several do.
fn fix_optional(field: &[char], digit: char) -> Option<Vec<usize>> {
    if holds(field, digit, true) {
        return None;
    }
    let amb: Vec<usize> = (0..field.len())
        .filter(|&i| matches!(field[i], '0' | 'O'))
        .collect();
    if amb.is_empty() || amb.len() > MAX_AMBIGUOUS {
        return None;
    }
    let holds_with = |set: &[usize]| {
        let mut n = field.to_vec();
        for &i in set {
            n[i] = flip(n[i]);
        }
        holds(&n, digit, true)
    };
    let mut found = Vec::new();
    for (k, &i) in amb.iter().enumerate() {
        if holds_with(&[i]) {
            found.push(vec![i]);
        }
        for &j in &amb[k + 1..] {
            if holds_with(&[i, j]) {
                found.push(vec![i, j]);
            }
        }
    }
    (found.len() == 1).then(|| found.remove(0))
}

/// `0` for `O` and `O` for `0`.
fn flip(c: char) -> char {
    if c == '0' { 'O' } else { '0' }
}

/// Read `lines` through the format: None when they are not a zone's shape
/// (two lines of 36 or 44, or three of 30, one character either way) or
/// hold characters outside the MRZ set after the filler look-alikes.
pub fn parse<S: AsRef<str>>(read: &[S]) -> Option<Parsed> {
    let mut corrected = Vec::new();
    let mut l: Vec<Vec<char>> = Vec::with_capacity(read.len());
    for (li, line) in read.iter().enumerate() {
        let mut v = Vec::new();
        for (pi, c) in line.as_ref().chars().enumerate() {
            let c = match c {
                '«' | '‹' | '(' | '[' | '{' => {
                    corrected.push(Correction {
                        line: li + 1,
                        position: pi + 1,
                        read: c.to_string(),
                        used: "<".into(),
                        reason: "filler",
                    });
                    '<'
                }
                c => c,
            };
            value(c)?;
            v.push(c);
        }
        l.push(v);
    }
    let len = l.first()?.len();
    let f = Format::of(l.len(), len)?;
    let w = f.width();
    for (li, v) in l.iter_mut().enumerate() {
        if v.len().abs_diff(w) > 1 {
            return None;
        }
        if v.len() + 1 == w {
            v.push('<');
            corrected.push(Correction {
                line: li + 1,
                position: w,
                read: String::new(),
                used: "<".into(),
                reason: "filler",
            });
        } else if v.len() == w + 1 {
            let c = v.pop().unwrap_or('<');
            corrected.push(Correction {
                line: li + 1,
                position: w + 1,
                read: c.to_string(),
                used: String::new(),
                reason: "filler",
            });
        }
    }
    // digits by definition: a look-alike letter is its digit
    let lay = layout(f);
    for &(ln, i) in lay.digits {
        if let Some(d) = digit_for(l[ln][i]) {
            corrected.push(Correction {
                line: ln + 1,
                position: i + 1,
                read: l[ln][i].to_string(),
                used: d.to_string(),
                reason: "digit",
            });
            l[ln][i] = d;
        }
    }
    // the document number, only when its check digit fails (a TD1 number
    // running on into the optional data is left as read)
    let long = f == Format::TD1 && td1_long_number(&l[0]).is_some();
    if !long {
        let (ln, a, b, d) = lay.number;
        if let Some(set) = fix_number(&l[ln][a..b], l[ln][d]) {
            for i in set {
                let was = l[ln][a + i];
                let now = swap(was).unwrap_or(was);
                corrected.push(Correction {
                    line: ln + 1,
                    position: a + i + 1,
                    read: was.to_string(),
                    used: now.to_string(),
                    reason: "document_number",
                });
                l[ln][a + i] = now;
            }
        }
    }
    // TD3's personal number, under its own check digit: its 0 / O only
    if let Some((ln, a, b, d)) = lay.optional
        && let Some(set) = fix_optional(&l[ln][a..b], l[ln][d])
    {
        for i in set {
            let was = l[ln][a + i];
            let now = flip(was);
            corrected.push(Correction {
                line: ln + 1,
                position: a + i + 1,
                read: was.to_string(),
                used: now.to_string(),
                reason: "optional_data",
            });
            l[ln][a + i] = now;
        }
    }
    let checks = checks(f, &l);
    Some(Parsed {
        format: f,
        valid: checks.all(),
        checks,
        fields: fields(f, &l),
        lines: l.iter().map(|v| v.iter().collect()).collect(),
        corrected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ICAO Doc 9303's specimens
    const TD3: [&str; 2] = [
        "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
        "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
    ];
    const TD1: [&str; 3] = [
        "I<UTOD231458907<<<<<<<<<<<<<<<",
        "7408122F1204159UTO<<<<<<<<<<<6",
        "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
    ];
    const TD2: [&str; 2] = [
        "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
        "D231458907UTO7408122F1204159<<<<<<<6",
    ];

    #[test]
    fn check_digits_as_doc_9303_computes_them() {
        let c = |s: &str| check_digit(&s.chars().collect::<Vec<_>>());
        assert_eq!(c("L898902C3"), Some(6));
        assert_eq!(c("740812"), Some(2));
        assert_eq!(c("120415"), Some(9));
        assert_eq!(c("ZE184226B<<<<<"), Some(1));
        assert_eq!(c("D23145890"), Some(7));
        assert_eq!(c("abc"), None);
    }

    #[test]
    fn the_td3_specimen() {
        let p = parse(&TD3).unwrap();
        assert_eq!(p.format, Format::TD3);
        assert!(p.valid, "{:?}", p.checks);
        assert_eq!(p.checks.optional_data, Some(true));
        assert!(p.corrected.is_empty());
        let f = &p.fields;
        assert_eq!(
            (
                f.document_code.as_str(),
                f.issuing_state.as_str(),
                f.document_number.as_str()
            ),
            ("P", "UTO", "L898902C3")
        );
        assert_eq!(
            (f.surnames.as_str(), f.given_names.as_str()),
            ("ERIKSSON", "ANNA MARIA")
        );
        assert_eq!(
            (
                f.nationality.as_str(),
                f.birth_date.as_str(),
                f.sex.as_str(),
                f.expiry_date.as_str()
            ),
            ("UTO", "740812", "F", "120415")
        );
        assert_eq!(f.optional_data, "ZE184226B");
    }

    #[test]
    fn the_td1_specimen() {
        let p = parse(&TD1).unwrap();
        assert_eq!(p.format, Format::TD1);
        assert!(p.valid, "{:?}", p.checks);
        assert_eq!(p.checks.optional_data, None);
        let f = &p.fields;
        assert_eq!(
            (f.document_code.as_str(), f.document_number.as_str()),
            ("I", "D23145890")
        );
        assert_eq!(
            (f.surnames.as_str(), f.given_names.as_str()),
            ("ERIKSSON", "ANNA MARIA")
        );
        assert_eq!(
            (
                f.birth_date.as_str(),
                f.expiry_date.as_str(),
                f.nationality.as_str()
            ),
            ("740812", "120415", "UTO")
        );
        assert_eq!(f.optional_data_2.as_deref(), Some(""));
    }

    #[test]
    fn the_td2_specimen() {
        let p = parse(&TD2).unwrap();
        assert_eq!(p.format, Format::TD2);
        assert!(p.valid, "{:?}", p.checks);
        assert_eq!(p.fields.document_number, "D23145890");
        assert_eq!(p.fields.surnames, "ERIKSSON");
    }

    #[test]
    fn a_look_alike_letter_in_a_date_is_its_digit() {
        // the birth date 740812 (line 2, 14-19) read with an O for its 0
        let mut v: Vec<char> = TD3[1].chars().collect();
        v[15] = 'O';
        let read: String = v.iter().collect();
        let p = parse(&[TD3[0], read.as_str()]).unwrap();
        assert!(p.valid);
        assert_eq!(p.fields.birth_date, "740812");
        assert_eq!(
            p.corrected,
            vec![Correction {
                line: 2,
                position: 16,
                read: "O".into(),
                used: "0".into(),
                reason: "digit"
            }]
        );
    }

    #[test]
    fn a_wrong_digit_is_never_guessed() {
        // a real digit misread as another digit: the check fails, nothing changes
        let mut v: Vec<char> = TD3[1].chars().collect();
        v[16] = '9'; // 740812 -> 740912
        let read: String = v.iter().collect();
        let p = parse(&[TD3[0], read.as_str()]).unwrap();
        assert!(!p.valid);
        assert!(!p.checks.birth_date);
        assert!(p.corrected.is_empty());
        assert_eq!(p.fields.birth_date, "740912");
    }

    #[test]
    fn a_document_number_swap_its_check_digit_confirms() {
        // L898902C3 read with an O for its 0
        let mut v: Vec<char> = TD3[1].chars().collect();
        v[5] = 'O';
        let read: String = v.iter().collect();
        let p = parse(&[TD3[0], read.as_str()]).unwrap();
        assert!(p.valid, "{:?} {:?}", p.checks, p.corrected);
        assert_eq!(p.fields.document_number, "L898902C3");
        assert_eq!(
            p.corrected,
            vec![Correction {
                line: 2,
                position: 6,
                read: "O".into(),
                used: "0".into(),
                reason: "document_number"
            }]
        );
    }

    #[test]
    fn a_personal_number_swap_its_check_digit_confirms() {
        // a TD3 whose personal number holds an O, read as a zero
        let mut l2: Vec<char> = TD3[1].chars().collect();
        let pn: Vec<char> = "ZE1O4226B<<<<<".chars().collect();
        l2[28..42].copy_from_slice(&pn);
        l2[42] = char::from_digit(check_digit(&pn).unwrap(), 10).unwrap();
        let comp: Vec<char> = [&l2[0..10], &l2[13..20], &l2[21..43]].concat();
        l2[43] = char::from_digit(check_digit(&comp).unwrap(), 10).unwrap();
        let truth: String = l2.iter().collect();
        assert!(parse(&[TD3[0], truth.as_str()]).unwrap().valid);
        let read: String = truth
            .chars()
            .enumerate()
            .map(|(i, c)| if i == 31 { '0' } else { c })
            .collect();
        let p = parse(&[TD3[0], read.as_str()]).unwrap();
        assert!(p.valid, "{:?} {:?}", p.checks, p.corrected);
        assert_eq!(p.fields.optional_data, "ZE1O4226B");
        assert_eq!(
            p.corrected,
            vec![Correction {
                line: 2,
                position: 32,
                read: "0".into(),
                used: "O".into(),
                reason: "optional_data"
            }]
        );
    }

    #[test]
    fn a_personal_number_two_readings_hold_is_left_alone() {
        // two O read as zeros beside a real zero: changing the real zero
        // alone holds by coincidence (weights 3 / 1 / 7: +2 against the
        // misreads' -2), and so does the true two-change reading - no choice
        let mut l2: Vec<char> = TD3[1].chars().collect();
        let pn: Vec<char> = "50OHTHNULOT7UM".chars().collect();
        l2[28..42].copy_from_slice(&pn);
        l2[42] = char::from_digit(check_digit(&pn).unwrap(), 10).unwrap();
        let comp: Vec<char> = [&l2[0..10], &l2[13..20], &l2[21..43]].concat();
        l2[43] = char::from_digit(check_digit(&comp).unwrap(), 10).unwrap();
        let read: String = l2
            .iter()
            .enumerate()
            .map(|(i, &c)| if i == 30 || i == 37 { '0' } else { c })
            .collect();
        let p = parse(&[TD3[0], read.as_str()]).unwrap();
        assert!(!p.valid);
        assert!(p.corrected.is_empty(), "{:?}", p.corrected);
    }

    #[test]
    fn two_readings_that_hold_are_a_tie_not_a_choice() {
        // S -> 5 and B -> 8 at weight-7 positions both move the check digit
        // by 9 (-23 * 7 and -3 * 7, mod 10): two single swaps that hold
        let n: Vec<char> = "SA4BA7777".chars().collect();
        let after = |i: usize| {
            let mut m = n.clone();
            m[i] = swap(m[i]).unwrap();
            check_digit(&m).unwrap()
        };
        assert_eq!(after(0), after(3));
        let d = char::from_digit(after(0), 10).unwrap();
        assert!(!holds(&n, d, false));
        assert_eq!(fix_number(&n, d), None);
        // with only one of them, the swap is taken
        let one: Vec<char> = "SA4CA7777".chars().collect();
        let mut fixed = one.clone();
        fixed[0] = '5';
        let d1 = char::from_digit(check_digit(&fixed).unwrap(), 10).unwrap();
        assert_eq!(fix_number(&one, d1), Some(vec![0]));
    }

    #[test]
    fn more_than_six_ambiguous_characters_are_left_alone() {
        let n: Vec<char> = "O1S8B2Z0I".chars().collect();
        for d in '0'..='9' {
            if !holds(&n, d, false) {
                assert_eq!(fix_number(&n, d), None);
            }
        }
    }

    #[test]
    fn a_line_one_short_or_long_and_filler_look_alikes() {
        let short = &TD3[0][..43];
        let p = parse(&[short, TD3[1]]).unwrap();
        assert!(p.valid);
        assert_eq!(p.lines[0], TD3[0]);
        assert_eq!(p.corrected[0].reason, "filler");
        let long = format!("{}<", TD3[0]);
        assert!(parse(&[long.as_str(), TD3[1]]).unwrap().valid);
        let looks = TD3[0].replacen("<<ANNA", "«<ANNA", 1);
        let p = parse(&[looks.as_str(), TD3[1]]).unwrap();
        assert!(p.valid);
        assert_eq!(p.fields.given_names, "ANNA MARIA");
    }

    #[test]
    fn names_are_never_corrected() {
        let l1 = TD3[0].replace("ERIKSSON", "ER1KSSON");
        let p = parse(&[l1.as_str(), TD3[1]]).unwrap();
        // names sit outside every check digit: valid, and read as read
        assert!(p.valid);
        assert_eq!(p.fields.surnames, "ER1KSSON");
        assert!(p.corrected.is_empty());
    }

    #[test]
    fn a_td1_number_running_on_into_the_optional_data() {
        // D23145890 + 734, its check digit over all twelve
        let n: Vec<char> = "D23145890734".chars().collect();
        let d = char::from_digit(check_digit(&n).unwrap(), 10).unwrap();
        let mut l1: Vec<char> = "I<UTOD23145890<<<<<<<<<<<<<<<<".chars().collect();
        for (i, c) in "734".chars().chain([d]).enumerate() {
            l1[15 + i] = c;
        }
        let l1: String = l1.iter().collect();
        // the composite covers line 1 6-30: recompute it for this line 1
        let mut l2: Vec<char> = TD1[1].chars().collect();
        let comp: Vec<char> = l1[5..30]
            .chars()
            .chain(l2[0..7].iter().copied())
            .chain(l2[8..15].iter().copied())
            .chain(l2[18..29].iter().copied())
            .collect();
        l2[29] = char::from_digit(check_digit(&comp).unwrap(), 10).unwrap();
        let l2: String = l2.iter().collect();
        let p = parse(&[l1.as_str(), l2.as_str(), TD1[2]]).unwrap();
        assert!(p.valid, "{:?}", p.checks);
        assert_eq!(p.fields.document_number, "D23145890734");
        assert_eq!(p.fields.optional_data, "");
    }

    #[test]
    fn not_a_zone() {
        assert!(parse(&["HELLO", "WORLD"]).is_none());
        assert!(parse(&[TD3[0]]).is_none());
        assert!(parse(&[TD3[0], "L898902C36UTO7408122F1204159ZE184226B<<<<<10<<<<"]).is_none());
        assert!(parse(&[TD3[0].to_lowercase().as_str(), TD3[1]]).is_none());
    }
}
