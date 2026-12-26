//! Mistral's tekken tokenizer (`tekken.json`): a tiktoken-style byte BPE over
//! ranked byte strings, with `default_num_special_tokens` control tokens
//! (`<unk>`, `<s>`, `[INST]`, ...) occupying ids 0..N and every BPE rank
//! shifted up by N. mistral_common runs it as `tiktoken.Encoding(pat_str =
//! config.pattern, mergeable_ranks = ranks)` with no special tokens allowed in
//! text, then adds N to every id; the control tokens only ever come from the
//! prompt builder, never from text - `encode_plain` is that encoding (a
//! control-token string in text stays text), and a chat prompt's scaffolding
//! segments are what match the control tokens.
//!
//! Construction: the ranks become a byte-level BPE (the GPT-2 byte alphabet)
//! whose merges are read off the ranks - every split of a token into two
//! ranked pieces is a merge with the token's own rank as its priority, the
//! same derivation transformers uses for tiktoken files - so the `tokenizers`
//! crate reproduces tiktoken's lowest-rank-pair-first merging exactly.
use std::collections::HashMap;
use std::path::Path;

use base64::Engine;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

use paddock_models::gguf::{GgufFile, Value};

use crate::{GgufTokenizer, TOKEN_TYPE_CONTROL, TokenizerError};

/// Tekken v15's split pattern (`tekken.json` config.pattern; llama.cpp calls
/// the vocabulary `tekken-num3` - digits in threes from the right).
pub(crate) const TEKKEN_V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-2's byte -> char table: printable latin-1 maps to itself, the rest to
/// U+0100 upward in byte order.
fn byte_alphabet() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap_or('\0')
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap_or('\0')
        };
    }
    out
}

fn lib(e: impl std::fmt::Display) -> TokenizerError {
    TokenizerError::Library(e.to_string())
}

impl GgufTokenizer {
    /// A tekken tokenizer from a Mistral consolidated checkpoint directory
    /// (`tekken.json`). bos `<s>` = 1, eos `</s>` = 2; prompts are assembled
    /// by the caller from control ids + encoded text, so `add_bos` is false.
    pub fn from_tekken(dir: &Path) -> Result<Self, TokenizerError> {
        let path = dir.join("tekken.json");
        let bytes = std::fs::read(&path)
            .map_err(|_| TokenizerError::MissingSidecar(path.display().to_string()))?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).map_err(lib)?;
        let cfg = v
            .get("config")
            .ok_or(TokenizerError::MissingKey("config"))?;
        let pattern = cfg
            .get("pattern")
            .and_then(|p| p.as_str())
            .ok_or(TokenizerError::MissingKey("config.pattern"))?;
        let n_special = cfg
            .get("default_num_special_tokens")
            .and_then(|n| n.as_u64())
            .ok_or(TokenizerError::MissingKey(
                "config.default_num_special_tokens",
            ))? as usize;
        let n_total = cfg
            .get("default_vocab_size")
            .and_then(|n| n.as_u64())
            .ok_or(TokenizerError::MissingKey("config.default_vocab_size"))?
            as usize;
        let specials = v
            .get("special_tokens")
            .and_then(|s| s.as_array())
            .ok_or(TokenizerError::MissingKey("special_tokens"))?;
        let ranks = v
            .get("vocab")
            .and_then(|s| s.as_array())
            .ok_or(TokenizerError::MissingKey("vocab"))?;
        if specials.len() != n_special || ranks.len() < n_total - n_special {
            return Err(lib(format!(
                "tekken: {} specials / {} ranks for a {} + {} vocab",
                specials.len(),
                ranks.len(),
                n_special,
                n_total - n_special
            )));
        }
        let b64 = base64::engine::general_purpose::STANDARD;
        // the first n_total - n_special ranks are the served vocab
        let mut pieces: Vec<Vec<u8>> = Vec::with_capacity(n_total - n_special);
        for (i, r) in ranks.iter().take(n_total - n_special).enumerate() {
            if r.get("rank").and_then(|x| x.as_u64()) != Some(i as u64) {
                return Err(lib(format!("tekken: vocab entry {i} is out of rank order")));
            }
            let b = r
                .get("token_bytes")
                .and_then(|x| x.as_str())
                .ok_or(TokenizerError::MissingKey("vocab.token_bytes"))?;
            pieces.push(b64.decode(b).map_err(lib)?);
        }
        let mut special_strs = Vec::with_capacity(n_special);
        for (i, s) in specials.iter().enumerate() {
            if s.get("rank").and_then(|x| x.as_u64()) != Some(i as u64) {
                return Err(lib(format!("tekken: special {i} is out of rank order")));
            }
            let t = s
                .get("token_str")
                .and_then(|x| x.as_str())
                .ok_or(TokenizerError::MissingKey("special_tokens.token_str"))?;
            special_strs.push(t.to_owned());
        }
        Self::tekken_build(pattern, &special_strs, &pieces, n_total)
    }

    /// The tekken of a GGUF export (llama.cpp's `tekken-num3` vocabulary:
    /// the control tokens at their ranks, then every BPE rank's bytes in the
    /// GPT-2 alphabet) - the same pieces as `tekken.json`, so the same
    /// construction and the same ids. The split pattern is tekken v15's.
    pub fn from_gguf_tekken(f: &GgufFile) -> Result<Self, TokenizerError> {
        let pre = f
            .metadata
            .get("tokenizer.ggml.pre")
            .and_then(Value::as_str)
            .ok_or(TokenizerError::MissingKey("tokenizer.ggml.pre"))?;
        if pre != "tekken-num3" {
            return Err(lib(format!(
                "tekken: pre-tokenizer {pre:?}, expected tekken-num3"
            )));
        }
        let Some(Value::Array(tokens)) = f.metadata.get("tokenizer.ggml.tokens") else {
            return Err(TokenizerError::MissingKey("tokenizer.ggml.tokens"));
        };
        let Some(Value::Array(types)) = f.metadata.get("tokenizer.ggml.token_type") else {
            return Err(TokenizerError::MissingKey("tokenizer.ggml.token_type"));
        };
        let n_special = types
            .iter()
            .take_while(|t| t.as_u64() == Some(TOKEN_TYPE_CONTROL))
            .count();
        if types.len() != tokens.len() || types[n_special..].iter().any(|t| t.as_u64() != Some(1)) {
            return Err(lib(
                "tekken: the control tokens must lead and every other token be a BPE rank",
            ));
        }
        let alpha = byte_alphabet();
        let byte_of: HashMap<char, u8> = alpha
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        let mut special_strs = Vec::with_capacity(n_special);
        let mut pieces = Vec::with_capacity(tokens.len() - n_special);
        for (i, t) in tokens.iter().enumerate() {
            let s = t
                .as_str()
                .ok_or(TokenizerError::MissingKey("tokenizer.ggml.tokens"))?;
            if i < n_special {
                special_strs.push(s.to_owned());
            } else {
                pieces.push(
                    s.chars()
                        .map(|c| byte_of.get(&c).copied())
                        .collect::<Option<Vec<u8>>>()
                        .ok_or_else(|| lib(format!("tekken: token {i} is not byte-level")))?,
                );
            }
        }
        Self::tekken_build(TEKKEN_V15_PATTERN, &special_strs, &pieces, tokens.len())
    }

    /// The byte-level BPE over tekken `pieces` (rank order) behind
    /// `specials` control tokens, split by `pattern`.
    fn tekken_build(
        pattern: &str,
        special_strs: &[String],
        pieces: &[Vec<u8>],
        n_total: usize,
    ) -> Result<Self, TokenizerError> {
        let n_special = special_strs.len();
        let alpha = byte_alphabet();
        let text = |b: &[u8]| -> String { b.iter().map(|&c| alpha[c as usize]).collect() };
        let rank_of: HashMap<&[u8], usize> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_slice(), i))
            .collect();

        let mut vocab: tokenizers::models::bpe::Vocab = Default::default();
        for (i, t) in special_strs.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        for (i, p) in pieces.iter().enumerate() {
            if vocab.insert(text(p), (i + n_special) as u32).is_some() {
                return Err(lib(format!(
                    "tekken: rank {i} collides with an earlier entry"
                )));
            }
        }
        // merges: every split of a ranked token into two ranked pieces, the
        // splits of one token ordered by (left rank, right rank), all merges
        // ordered by the merged token's rank
        let mut merges: Vec<(usize, usize, usize)> = Vec::new();
        let mut local: Vec<(usize, usize)> = Vec::new();
        for (r, p) in pieces.iter().enumerate() {
            if p.len() < 2 {
                continue;
            }
            local.clear();
            for cut in 1..p.len() {
                if let (Some(&l), Some(&rr)) = (rank_of.get(&p[..cut]), rank_of.get(&p[cut..])) {
                    local.push((l, rr));
                }
            }
            local.sort_unstable();
            merges.extend(local.iter().map(|&(l, rr)| (r, l, rr)));
        }
        let merges: Vec<(String, String)> = merges
            .into_iter()
            .map(|(_, l, r)| (text(&pieces[l]), text(&pieces[r])))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(lib)?;
        let mut inner = Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(pattern.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(lib)?;
        let mut byte_level = ByteLevel::default();
        byte_level.add_prefix_space = false;
        byte_level.use_regex = false;
        inner.with_pre_tokenizer(Some(PreTokenizerWrapper::from(Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            PreTokenizerWrapper::ByteLevel(byte_level),
        ]))));
        inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        // the control tokens: already in the vocab at their ranks, so they
        // keep their ids; marked special so text never encodes into them
        // through the BPE and `skip_special` drops them on decode
        let added: Vec<AddedToken> = special_strs
            .iter()
            .map(|s| AddedToken::from(s.clone(), true))
            .collect();
        let _ = inner.add_special_tokens(added);
        let vocab_size = inner.get_vocab_size(true);
        if vocab_size != n_total {
            return Err(lib(format!(
                "tekken: built {vocab_size} ids, expected {n_total}"
            )));
        }
        Ok(Self {
            inner,
            extra_eos_ids: Vec::new(),
            bos_id: Some(1),
            eos_id: Some(2),
            eot_id: None,
            pad_id: Some(11),
            add_bos: false,
            chat_template: None,
            vocab_size,
            prompt: Default::default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> Option<std::path::PathBuf> {
        std::env::var_os("MISTRAL5_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| Path::new(&h).join("paddock/models/NemoChonk-Nano-95B-A7B-Preview"))
            })
            .filter(|d| d.join("tekken.json").exists())
    }

    #[test]
    fn the_byte_alphabet_is_gpt2s() {
        let a = byte_alphabet();
        assert_eq!(a[b'A' as usize], 'A');
        assert_eq!(a[b' ' as usize], '\u{120}');
        assert_eq!(a[b'\n' as usize], '\u{10a}');
        assert_eq!(a[0], '\u{100}');
        let mut seen = std::collections::HashSet::new();
        assert!(a.iter().all(|c| seen.insert(*c)), "a bijection");
    }

    /// The GGUF export's vocabulary builds the release's tokenizer: the
    /// pattern constant is tekken.json's, and every fixture text encodes to
    /// the same ids.
    #[test]
    fn gguf_tekken_is_the_release_tekken() {
        let Some(d) = dir() else {
            eprintln!("SKIP: no tekken.json on disk");
            return;
        };
        let g = std::env::var_os("MISTRAL5_GGUF")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                d.with_file_name("NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL")
                    .join("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
            });
        if !g.exists() {
            eprintln!("SKIP: no GGUF export on disk");
            return;
        }
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(d.join("tekken.json")).expect("read"))
                .expect("json");
        assert_eq!(v["config"]["pattern"].as_str(), Some(TEKKEN_V15_PATTERN));
        let map = paddock_models::mapped::MappedGguf::open(&g).expect("gguf");
        let a = GgufTokenizer::from_tekken(&d).expect("tekken.json");
        let b = GgufTokenizer::from_gguf_tekken(map.gguf()).expect("gguf tekken");
        assert_eq!(a.vocab_size(), b.vocab_size());
        for name in ["[INST]", "[THINK]", "[IMG]", "[TOOL_CALLS]"] {
            assert_eq!(a.token_to_id(name), b.token_to_id(name), "{name}");
        }
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/tekken_v15.json"))
                .expect("fixture");
        for case in fx.as_array().expect("cases") {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                a.encode_plain(text).expect("a"),
                b.encode_plain(text).expect("b"),
                "text {text:?}"
            );
        }
    }

    /// Ids from mistral_common's own Tekkenizer over the release's
    /// tekken.json (tests/fixtures/tekken_v15.json: text -> ids).
    #[test]
    fn tekken_matches_mistral_common() {
        let Some(d) = dir() else {
            eprintln!("SKIP: no tekken.json on disk");
            return;
        };
        let t = GgufTokenizer::from_tekken(&d).expect("tekken");
        assert_eq!(t.vocab_size(), 262144);
        assert_eq!(t.token_to_id("[INST]"), Some(3));
        assert_eq!(t.token_to_id("[THINK]"), Some(34));
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/tekken_v15.json"))
                .expect("fixture");
        let mut n = 0;
        for case in fx.as_array().expect("cases") {
            let text = case["text"].as_str().expect("text");
            let want: Vec<u32> = case["ids"]
                .as_array()
                .expect("ids")
                .iter()
                .map(|x| x.as_u64().expect("id") as u32)
                .collect();
            let got = t.encode_plain(text).expect("encode");
            assert_eq!(got, want, "text {text:?}");
            assert_eq!(
                t.decode(&got, false).expect("decode"),
                text,
                "round trip {text:?}"
            );
            n += 1;
        }
        assert!(n > 10);
    }
}
