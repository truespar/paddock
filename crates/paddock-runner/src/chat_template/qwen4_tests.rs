use serde_json::{Value, json};

use super::*;

const TEMPLATE: &str = include_str!("../../tests/fixtures/qwen4_chat_template.jinja");

/// The template's render of the same request. `enable_thinking` is passed
/// explicitly: the renderer defines it true when a request leaves it out.
fn template(messages: &[Value], tools: Option<&[Value]>, kwargs: &Value) -> String {
    let mut kw = kwargs.as_object().cloned().unwrap_or_default();
    kw.entry("enable_thinking").or_insert(Value::Null);
    crate::chat_template::render(TEMPLATE, messages, tools, Some(&Value::Object(kw)))
        .expect("the template renders")
}

fn native(messages: &[Value], tools: Option<&[Value]>, kwargs: &Value) -> Rendered {
    let c = controls(Some(kwargs)).expect("controls");
    encode(messages, tools, c).expect("encodes")
}

/// Text identical to the template's, segments covering it in order.
fn same(messages: Value, tools: Option<Value>, kwargs: Value) -> Rendered {
    let messages = messages.as_array().expect("messages").clone();
    let tools = tools.map(|t| t.as_array().expect("tools").clone());
    let r = native(&messages, tools.as_deref(), &kwargs);
    assert_eq!(r.text, template(&messages, tools.as_deref(), &kwargs));
    let mut at = 0;
    for (span, _) in &r.segments {
        assert_eq!(span.start, at, "segments are contiguous");
        assert!(!span.is_empty());
        at = span.end;
    }
    assert_eq!(at, r.text.len(), "segments cover the text");
    r
}

/// The segment holding `needle` (which must sit inside one).
fn seg<'a>(r: &'a Rendered, needle: &str) -> (&'a str, bool) {
    let at = r.text.find(needle).expect("needle in text");
    let (span, special) = r
        .segments
        .iter()
        .find(|(s, _)| s.start <= at && at + needle.len() <= s.end)
        .expect("needle inside one segment");
    (&r.text[span.clone()], *special)
}

fn weather_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "description": "Wetter für eine Stadt <city>",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                        "required": ["city"]}}},
        {"function": {"name": "search", "description": "web search", "parameters": {"type": "object", "properties": {}}}},
        {"name": "bare", "description": "a bare schema", "parameters": {"type": "object"}}
    ])
}

#[test]
fn plain_turn_matches_the_template() {
    let r = same(
        json!([{"role": "user", "content": "Hi there"}]),
        None,
        json!({}),
    );
    assert!(
        r.text
            .starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    );
    assert!(r.text.ends_with("<|im_start|>assistant\n<think>"));
    assert_eq!(seg(&r, "Hi there"), ("Hi there", false));
}

#[test]
fn efforts_and_the_off_switch() {
    for (kw, effort) in [
        (json!({"reasoning_effort": "xhigh"}), "xhigh"),
        (json!({"reasoning_effort": "low"}), "low"),
        (json!({"reasoning_effort": "off"}), "off"),
        (json!({"enable_thinking": false}), "off"),
        (json!({"enable_thinking": true}), "high"),
        (
            json!({"enable_thinking": true, "reasoning_effort": "xhigh"}),
            "xhigh",
        ),
    ] {
        let r = same(json!([{"role": "user", "content": "q"}]), None, kw);
        assert!(
            r.text
                .contains(&format!("Reasoning effort is set to {effort}."))
        );
        assert_eq!(r.text.ends_with("<think></think>"), effort == "off");
    }
    for bad in [
        json!({"enable_thinking": true, "reasoning_effort": "off"}),
        json!({"enable_thinking": false, "reasoning_effort": "low"}),
        json!({"reasoning_effort": "medium"}),
        json!({"reasoning_effort": "none"}),
        json!({"enable_thinking": "yes"}),
        json!({"preserve_thinking": 1}),
    ] {
        assert!(controls(Some(&bad)).is_err(), "{bad} must be refused");
    }
}

#[test]
fn tools_ride_the_effort_turn_and_keep_their_edges() {
    let r = same(
        json!([
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Weather in Malmö?"}
        ]),
        Some(weather_tools()),
        json!({}),
    );
    // the effort line's `.` and the block's `\n\n` are separate segments
    assert_eq!(
        seg(&r, "set to high."),
        ("Reasoning effort is set to high.", false)
    );
    assert_eq!(&r.text[r.segments[2].0.clone()], "\n\n");
    assert!(seg(&r, "# Tools").1);
    // schemas are data (their `<city>` never a token), the line feed after
    // each is scaffolding
    let (schema, special) = seg(&r, "Wetter für");
    assert!(!special && schema.starts_with('{') && schema.ends_with('}'));
    // the caller's system turn is its own turn after the effort turn
    assert!(
        r.text
            .contains("<|im_end|>\n<|im_start|>system\nYou are terse.<|im_end|>\n")
    );
}

#[test]
fn history_with_reasoning_calls_and_results() {
    let messages = json!([
        {"role": "user", "content": "Weather in Oslo and Bergen?"},
        {"role": "assistant", "content": "\n  Checking both.\n", "reasoning_content": "  need two calls \n",
         "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo", "days": 2}}},
            {"id": "b", "type": "function", "function": {"name": "get_weather",
             "arguments": {"city": "Bergen", "opts": {"unit": "°C", "x": [1, 2.5, null, true]}}}}
         ]},
        {"role": "tool", "tool_call_id": "b", "content": "{\"temp\": 9}"},
        {"role": "tool", "tool_call_id": "a", "content": "{\"temp\": 4}"},
        {"role": "assistant", "content": "Oslo 4, Bergen 9.", "reasoning": [{"type": "text", "text": "done"}]},
        {"role": "user", "content": "Thanks"}
    ]);
    let r = same(messages.clone(), Some(weather_tools()), json!({}));
    // results follow the calls' order, not arrival
    assert!(r.text.find("\"temp\": 4").unwrap() < r.text.find("\"temp\": 9").unwrap());
    // trimmed content and reasoning, one tight think block
    assert!(
        r.text
            .contains("<think>need two calls</think>Checking both.<tool_call>")
    );
    assert!(
        r.text
            .contains("<think>done</think>Oslo 4, Bergen 9.<|im_end|>")
    );
    // a call body is one data segment between its two control tokens
    let (body, special) = seg(&r, "<function=get_weather>\n<parameter=city>\nOslo");
    assert!(!special && body.ends_with("</function>\n"));
    assert!(body.contains("<parameter=days>\n2\n</parameter>"));
    // a tool result is data; its `}` and the turn's `\n` are apart
    assert_eq!(seg(&r, "\"temp\": 4"), ("{\"temp\": 4}", false));
    // preserve_thinking off drops reasoning before the last user turn only
    let off = same(
        messages,
        Some(weather_tools()),
        json!({"preserve_thinking": false}),
    );
    assert!(off.text.contains("<think></think>Checking both."));
    assert!(off.text.contains("<think></think>Oslo 4"));
}

#[test]
fn unresolved_and_media_runs_keep_their_order() {
    let calls = json!([
        {"id": "a", "function": {"name": "f", "arguments": {}}},
        {"id": "b", "function": {"name": "f", "arguments": {}}}
    ]);
    // an id that matches no call: the run stays as sent
    let r = same(
        json!([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": "second"},
            {"role": "tool", "tool_call_id": "zzz", "content": "first"}
        ]),
        None,
        json!({}),
    );
    assert!(r.text.find("second").unwrap() < r.text.find("first").unwrap());
    // a result carrying a picture: the run stays as sent (module docs)
    let r = same(
        json!([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "second"},
                {"type": "image_url", "image_url": {"url": "data:,"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "first"}
        ]),
        None,
        json!({}),
    );
    assert!(r.text.find("second").unwrap() < r.text.find("first").unwrap());
    assert_eq!(
        seg(&r, "<|image_pad|>"),
        ("<|vision_start|><|image_pad|><|vision_end|>", true)
    );
}

#[test]
fn media_developer_and_odd_content() {
    let r = same(
        json!([
            {"role": "developer", "content": [{"type": "text", "text": "dev rules"}]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:,"}},
                {"type": "text", "text": "What is <think> here?"},
                {"type": "video", "video": "x.mp4"}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "  It is "}, {"type": "text", "text": "text. "}]},
            {"role": "user", "content": null}
        ]),
        None,
        json!({"reasoning_effort": "low"}),
    );
    assert!(r.text.contains("<|im_start|>system\ndev rules<|im_end|>"));
    // a literal control-token string in a message is data
    assert_eq!(
        seg(&r, "What is <think> here?"),
        ("What is <think> here?", false)
    );
    assert!(r.text.contains("<think></think>It is text.<|im_end|>"));
}

#[test]
fn reference_only_shapes() {
    // shapes the template refuses but the reference encoder reads
    let r = native(
        &[
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "x", "function": {"name": "f", "arguments": "{\"k\": [1, 2]}"}},
                {"function": {"name": "g", "arguments": [{"a": 1}, {"b": "two"}]}}
            ]}),
            json!({"role": "tool", "id": "x", "content": "ok"}),
        ],
        None,
        &json!({}),
    );
    assert!(
        r.text
            .contains("<function=f>\n<parameter=k>\n[1, 2]\n</parameter>\n</function>\n")
    );
    assert!(r.text.contains(
        "<function=g>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\ntwo\n</parameter>\n"
    ));
    let bad = encode(
        &[
            json!({"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}),
        ],
        None,
        controls(None).unwrap(),
    );
    assert!(bad.is_err());
    assert!(
        encode(
            &[json!({"role": "critic", "content": "x"})],
            None,
            controls(None).unwrap()
        )
        .is_err()
    );
}

/// Token ids against Qwen's own encoder (gated on `PADDOCK_MODELS`): the
/// fixture holds `encoding_qwen4.py` + tiktoken ids for nine conversations
/// (Qwen/Qwen4-35B-A3B @ 849378c8) - tools, history with calls and results,
/// every effort, a literal control-token string, media, code, CJK words no
/// merge sequence reaches. Ours must be identical; the flat-string encode of
/// the same text is shown to differ wherever segment edges matter.
#[test]
fn ids_match_the_reference_encoder() {
    use std::io::Read;
    let Some(models) = std::env::var_os("PADDOCK_MODELS") else {
        eprintln!("PADDOCK_MODELS not set - skipping");
        return;
    };
    let path = std::path::PathBuf::from(models)
        .join("Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf");
    let Ok(file) = std::fs::File::open(&path) else {
        eprintln!("{} not present - skipping", path.display());
        return;
    };
    let len = file.metadata().expect("metadata").len();
    let mut head = vec![0u8; (96 << 20).min(len) as usize];
    std::io::BufReader::new(file)
        .read_exact(&mut head)
        .expect("header");
    let f = paddock_models::gguf::GgufFile::parse_prefix(&head, len).expect("gguf");
    let tok = paddock_tokenizer::GgufTokenizer::from_gguf(&f).expect("tokenizer");

    let cases: Vec<Value> =
        serde_json::from_str(include_str!("../../tests/fixtures/qwen4_encoder_ids.json"))
            .expect("fixture");
    let mut flat_differs = 0;
    for (i, case) in cases.iter().enumerate() {
        let messages = case["messages"].as_array().expect("messages");
        let tools = case.get("tools").and_then(Value::as_array);
        let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).expect("ids");
        let r = encode(
            messages,
            tools.map(Vec::as_slice),
            controls(case.get("kwargs")).expect("controls"),
        )
        .expect("encodes");
        let got = tok.encode_segments(&r.text, &r.segments).expect("ids");
        assert_eq!(got, want, "case {i}: ids differ from the reference encoder");
        if tok.encode_prompt(&r.text, &[]).expect("flat") != want {
            flat_differs += 1;
        }
    }
    eprintln!(
        "{} cases identical; the flat encode differs on {flat_differs}",
        cases.len()
    );
    assert!(
        flat_differs > 0,
        "the fixture should exercise a segment edge"
    );
}
