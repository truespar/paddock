//! Cohere Transcribe 2's text side: the decoder vocabulary (prompt tokens,
//! decoding a transcript) and what the processor's word timing does with a
//! text - its words (`_split_words`) and each word's labels in the word
//! timestamp head's vocabulary (`_map_to_ctc_labels`), the second tokenizer
//! the checkpoint ships under `alignment_tokenizer/`.

use std::path::Path;

use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::{
    Decoder, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer, Tokenizer,
};
use unicode_normalization::UnicodeNormalization;

use crate::TokenizerError;

fn lib(e: impl std::fmt::Display) -> TokenizerError {
    TokenizerError::Library(e.to_string())
}

/// SentencePiece's word-start marker: the decoder start token, and the word
/// timestamp head's blank.
pub const WORD_START: &str = "\u{2581}";

pub struct CohereAsrText {
    tok: Tokenizer,
    align: Tokenizer,
    blank: u32,
    specials: Vec<bool>,
}

impl CohereAsrText {
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let open = |p: &Path| -> Result<Tokenizer, TokenizerError> {
            let b = std::fs::read(p)
                .map_err(|_| TokenizerError::MissingSidecar(p.display().to_string()))?;
            super::from_json(&b)
        };
        let tok = open(&dir.join("tokenizer.json"))?;
        let align = open(&dir.join("alignment_tokenizer").join("tokenizer.json"))?;
        let blank = align
            .token_to_id(WORD_START)
            .ok_or_else(|| lib("the alignment vocabulary has no word-start blank"))?;
        let n = tok.get_vocab_size(true);
        let mut specials = vec![false; n];
        for (id, t) in tok.get_added_tokens_decoder() {
            if t.special && (id as usize) < n {
                specials[id as usize] = true;
            }
        }
        Ok(Self {
            tok,
            align,
            blank,
            specials,
        })
    }

    /// A token string's id in the decoder vocabulary.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.tok.token_to_id(token)
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.specials.get(id as usize).copied().unwrap_or(false)
    }

    /// The processor's `decode`: special tokens skipped, trimmed.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        Ok(self.tok.decode(ids, true).map_err(lib)?.trim().to_owned())
    }

    /// One token's bytes as it lands in the text: the word-start marker as
    /// a space, a byte-fallback piece (`<0xE3>`) as its one byte - so the
    /// pieces of a transcript concatenate to its bytes (a log-probability's
    /// `token` / `bytes`).
    pub fn piece_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tok.id_to_token(id) else {
            return Vec::new();
        };
        if let Some(hex) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>'))
            && let Ok(b) = u8::from_str_radix(hex, 16)
        {
            return vec![b];
        }
        t.replace(WORD_START, " ").into_bytes()
    }

    /// The word timestamp head's blank (the alignment vocabulary's `▁`).
    pub fn blank(&self) -> u32 {
        self.blank
    }

    /// The words of `text` the processor times: split at the word-start
    /// marker of the tokenizer's normalized text (Metaspace, never
    /// prepended), or for a language written without spaces the tokenizer's
    /// own pieces - each as `convert_tokens_to_string([piece])` spells it.
    pub fn words(&self, text: &str, no_space: bool) -> Result<Vec<String>, TokenizerError> {
        let pieces: Vec<String> = if no_space {
            self.tok
                .encode(text, false)
                .map_err(lib)?
                .get_tokens()
                .to_vec()
        } else {
            let mut n = NormalizedString::from(text);
            if let Some(norm) = self.tok.get_normalizer() {
                norm.normalize(&mut n).map_err(lib)?;
            }
            let mut pre = PreTokenizedString::from(n.get());
            Metaspace::new('\u{2581}', PrependScheme::Never, true)
                .pre_tokenize(&mut pre)
                .map_err(lib)?;
            pre.get_splits(OffsetReferential::Original, OffsetType::Char)
                .into_iter()
                .map(|(s, _, _)| s.to_owned())
                .collect()
        };
        let dec = self
            .tok
            .get_decoder()
            .ok_or_else(|| lib("the decoder vocabulary has no decoder"))?;
        pieces
            .into_iter()
            .map(|p| dec.decode(vec![p]).map_err(lib))
            .collect()
    }

    /// A word's labels in the word timestamp head's classes: the alignment
    /// tokenizer over its NFKC form case-folded (Python's `casefold`, which
    /// folds what lowercasing keeps - `ß`, a final `ς`), the blank dropped.
    pub fn labels(&self, word: &str) -> Result<Vec<u32>, TokenizerError> {
        let nfkc: String = word.nfkc().collect();
        let folded = paddock_models::cohere_asr::align::casefold(&nfkc);
        Ok(self
            .align
            .encode(folded.as_str(), false)
            .map_err(lib)?
            .get_ids()
            .iter()
            .copied()
            .filter(|&i| i != self.blank)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> Option<std::path::PathBuf> {
        let d = std::path::PathBuf::from(std::env::var("COHERE_ASR_DIR").ok()?);
        d.join("tokenizer.json").is_file().then_some(d)
    }

    #[test]
    fn prompt_tokens_and_words() {
        let Some(d) = dir() else { return };
        let t = CohereAsrText::from_dir(&d).unwrap();
        assert_eq!(t.id(WORD_START), Some(13764));
        assert_eq!(t.id("<|startofcontext|>"), Some(7));
        assert_eq!(t.id("<|clean|>"), Some(222));
        assert_eq!(t.blank(), 14964);
        let w = t.words("Yesterday it was, uh, 35 degrees.", false).unwrap();
        assert_eq!(w, ["Yesterday", "it", "was,", "uh,", "35", "degrees."]);
        // punctuation alone carries no label
        assert!(t.labels(",").unwrap().is_empty());
        assert!(!t.labels("Straße").unwrap().is_empty());
    }
}
