//! The native v15 encoder against mistral_common's own ids
//! (tests/fixtures/mistral5_chat_v15.json: OpenAI-style requests and the ids
//! `ChatCompletionRequest.from_openai` + `encode_chat_completion` give them).

use super::*;

fn tokenizer() -> Option<paddock_tokenizer::GgufTokenizer> {
    let dir = std::env::var_os("MISTRAL5_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|h| {
                std::path::Path::new(&h).join("paddock/models/NemoChonk-Nano-95B-A7B-Preview")
            })
        })
        .filter(|d| d.join("tekken.json").exists())?;
    Some(paddock_tokenizer::GgufTokenizer::from_tekken(&dir).expect("tekken"))
}

#[test]
fn encodes_like_mistral_common() {
    let Some(tok) = tokenizer() else {
        eprintln!("SKIP: no tekken.json on disk");
        return;
    };
    let cases: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/mistral5_chat_v15.json"))
            .expect("fixture");
    for (i, case) in cases.as_array().expect("cases").iter().enumerate() {
        let mut kwargs = Map::new();
        if let Some(e) = case.get("reasoning_effort") {
            kwargs.insert("reasoning_effort".into(), e.clone());
        }
        if let Some(s) = schema_of(case.get("response_format")) {
            kwargs.insert("json_schema".into(), s);
        }
        let c = controls(Some(&Value::Object(kwargs))).expect("controls");
        let messages = case["messages"].as_array().expect("messages");
        let tools = case
            .get("tools")
            .and_then(Value::as_array)
            .map(Vec::as_slice);
        let r = encode(messages, tools, &c).expect("encode");
        let got = tok.encode_segments(&r.text, &r.segments).expect("ids");
        let want: Vec<u32> = case["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("id") as u32)
            .collect();
        assert_eq!(got, want, "case {i}: {:?}", r.text);
    }
}

/// Picture parts: one `[IMG]` placeholder where each picture sits
/// (tests/fixtures/mistral5_chat_images.json: mistral_common's ids with each
/// picture's run collapsed to its first `[IMG]`), and none outside user turns.
#[test]
fn pictures_become_placeholders() {
    let Some(tok) = tokenizer() else {
        eprintln!("SKIP: no tekken.json on disk");
        return;
    };
    let cases: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/mistral5_chat_images.json"
    ))
    .expect("fixture");
    for (i, case) in cases.as_array().expect("cases").iter().enumerate() {
        let c = controls(Some(&json!({"reasoning_effort": case["reasoning_effort"]})))
            .expect("controls");
        let r = encode(case["messages"].as_array().expect("messages"), None, &c).expect("encode");
        let got = tok.encode_segments(&r.text, &r.segments).expect("ids");
        let want: Vec<u32> = case["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("id") as u32)
            .collect();
        assert_eq!(got, want, "case {i}: {:?}", r.text);
    }
    let bad =
        [json!({"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]})];
    assert!(encode(&bad, None, &controls(None).unwrap()).is_err());
}

#[test]
fn wire_levels_and_formats() {
    assert_eq!(controls(None).unwrap().effort, Effort::High);
    assert!(controls(Some(&json!({"reasoning_effort": "medium"}))).is_err());
    assert_eq!(
        schema_of(Some(&json!({"type": "json_object"}))),
        Some(json!({"anyOf": [{"type": "object"}, {"type": "array"}]}))
    );
    assert_eq!(schema_of(Some(&json!({"type": "text"}))), None);
    assert_eq!(normalize_args(Some(&json!("not json"))), "\"not json\"");
    assert_eq!(normalize_args(Some(&json!(""))), "{}");
    assert_eq!(
        normalize_args(Some(&json!("{\"a\":1,\"b\":[1,2]}"))),
        "{\"a\": 1, \"b\": [1, 2]}"
    );
}
