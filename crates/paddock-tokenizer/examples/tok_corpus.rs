//! Tokenizer corpus probe: encode every line of a JSON-lines file (each line
//! a JSON string) with the GGUF-constructed tokenizer from argv[1] and print
//! one JSON array of ids per line, special-token matching off - the
//! `encode_ordinary` shape a reference tokenizer prints for plain text, so a
//! harness can diff the two line by line.
//!
//! Usage: tok_corpus <model.gguf> <corpus.jsonl>
// A development probe: it runs on a box its author is looking at, and a
// failure should stop it where it happened rather than be reported.
#![allow(clippy::unwrap_used)]

use std::io::{BufRead, Write};

use paddock_models::mapped::MappedGguf;
use paddock_tokenizer::GgufTokenizer;

fn main() {
    let mut args = std::env::args().skip(1);
    let usage = "usage: tok_corpus <model.gguf> <corpus.jsonl>";
    let path = args.next().expect(usage);
    let corpus = args.next().expect(usage);
    let map = MappedGguf::open(path.as_ref()).expect("open gguf");
    let tok = GgufTokenizer::from_gguf(map.gguf()).expect("build tokenizer");
    let out = std::io::stdout();
    let mut out = out.lock();
    for line in std::io::BufReader::new(std::fs::File::open(corpus).expect("corpus")).lines() {
        let text: String = serde_json::from_str(&line.expect("line")).expect("json string");
        let ids = tok.encode_plain(&text).expect("encode");
        writeln!(out, "{}", serde_json::to_string(&ids).unwrap()).unwrap();
    }
}
