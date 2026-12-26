//! Mistral 5's chat protocol (tekken v15), encoded natively: a port of
//! mistral_common's v15 request normalizer and instruct tokenizer, the encoder
//! the model was trained with (the release ships no chat template - every
//! serving stack runs mistral_common itself).
//!
//! The reference encodes a conversation piece by piece: control tokens as
//! their ids, and each piece of message data (a text chunk, a thought, a tool
//! name, an arguments object, the tools list, the model settings) tokenized on
//! its own, so a piece edge is a BPE edge. [`encode`] returns the rendered
//! text and those pieces as segments (`special` = scaffolding, control tokens
//! matched; otherwise data, encoded as plain text) for
//! `GgufTokenizer::encode_segments`.
//!
//! The v15 shape:
//!
//! ```text
//! <s>[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]                    system turns, in place
//! [AVAILABLE_TOOLS][{tool}, ..][/AVAILABLE_TOOLS]          first user turn only
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//! [INST]..[/INST]                                          each user turn
//! [THINK]..[/THINK]..[TOOL_CALLS]NAME[ARGS]{json}..</s>     each assistant turn
//! [TOOL_RESULTS]..[/TOOL_RESULTS]                          each tool result
//! ```
//!
//! Normalization (the reference's): consecutive turns of one role merge -
//! user and assistant text joined with "\n\n" across messages and "" across a
//! message's chunks; tool results stay one block each, put in the order of the
//! calls before them; a turn's reasoning (`reasoning_content` / `reasoning`)
//! is a closed thought ahead of its text, kept in every turn; call arguments
//! re-serialized Python-style (`json.dumps`), an argument string that is not
//! JSON as a JSON string, an empty one as `{}`.

use std::ops::Range;

use serde_json::{Map, Value, json};

/// Reasoning effort, the settings builder's three levels (default `high`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Effort {
    Low,
    High,
    Max,
}

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::High => "high",
            Effort::Max => "max",
        }
    }
}

/// The request's model settings.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Controls {
    pub effort: Effort,
    /// The response format's JSON schema, when the request set one.
    pub json_schema: Option<Value>,
}

/// The model's reasoning rungs, lowest first, and its default.
pub(crate) const LEVELS: [&str; 3] = ["low", "high", "max"];
pub(crate) const DEFAULT_LEVEL: &str = "high";

/// Read the settings from the template kwargs: `reasoning_effort` (one of
/// [`LEVELS`]; the wire's other names are ranked onto them before they get
/// here) and `json_schema` (the response format's schema).
pub(crate) fn controls(kwargs: Option<&Value>) -> Result<Controls, String> {
    let obj = match kwargs {
        None => None,
        Some(Value::Object(o)) => Some(o),
        Some(_) => return Err("chat_template_kwargs must be a JSON object".to_owned()),
    };
    let get = |k: &str| obj.and_then(|o| o.get(k)).filter(|v| !v.is_null());
    let effort = match get("reasoning_effort") {
        None => Effort::High,
        Some(Value::String(s)) => match s.as_str() {
            "low" => Effort::Low,
            "high" => Effort::High,
            "max" => Effort::Max,
            other => {
                return Err(format!(
                    "unsupported reasoning_effort {other:?}, expected low, high or max"
                ));
            }
        },
        Some(v) => {
            return Err(format!(
                "unsupported reasoning_effort {v}, expected a string"
            ));
        }
    };
    Ok(Controls {
        effort,
        json_schema: get("json_schema").cloned(),
    })
}

/// The JSON schema a response format puts in the model settings: the
/// schema of a `json_schema` format, and "an object or an array" for
/// `json_object` (the reference's mapping); None for text.
pub(crate) fn schema_of(response_format: Option<&Value>) -> Option<Value> {
    let rf = response_format?;
    match rf.get("type").and_then(Value::as_str) {
        Some("json_schema") => rf.get("json_schema")?.get("schema").cloned(),
        Some("json_object") => Some(json!({"anyOf": [{"type": "object"}, {"type": "array"}]})),
        _ => None,
    }
}

/// A rendered conversation and its segments; the segments cover `text` in
/// order, every byte once.
#[derive(Debug, Default)]
pub(crate) struct Rendered {
    pub text: String,
    pub segments: Vec<(Range<usize>, bool)>,
}

impl Rendered {
    fn push(&mut self, s: &str, special: bool) {
        if s.is_empty() {
            return;
        }
        let at = self.text.len();
        self.text.push_str(s);
        self.segments.push((at..self.text.len(), special));
    }
    /// scaffolding: control tokens recognized
    fn sp(&mut self, s: &str) {
        self.push(s, true);
    }
    /// data: one piece, never a control token
    fn dt(&mut self, s: &str) {
        self.push(s, false);
    }
}

/// A content chunk the protocol carries.
#[derive(Debug, Clone, PartialEq)]
enum Chunk {
    Text(String),
    /// a thought (closed: the turn's reasoning is always complete)
    Think(String),
    /// a picture: one `[IMG]` placeholder the runner cuts the prompt at (the
    /// engine expands it to the picture's grid run)
    Image,
}

/// A message's content: a plain string or chunks.
#[derive(Debug, Clone, PartialEq)]
enum Content {
    Str(String),
    Chunks(Vec<Chunk>),
}

impl Content {
    fn is_empty(&self) -> bool {
        match self {
            Content::Str(s) => s.is_empty(),
            Content::Chunks(c) => c.is_empty(),
        }
    }
}

#[derive(Debug, Clone)]
struct Call {
    id: Option<String>,
    name: String,
    /// the normalized arguments string (the reference's `json.dumps` of the
    /// parsed arguments, or the string as sent when it is not JSON)
    args: String,
}

#[derive(Debug, Clone)]
enum Msg {
    System(Content),
    User(Content),
    Assistant {
        content: Content,
        calls: Vec<Call>,
    },
    Tool {
        call_id: Option<String>,
        content: Content,
    },
}

impl Msg {
    fn role(&self) -> u8 {
        match self {
            Msg::System(_) => 0,
            Msg::User(_) => 1,
            Msg::Assistant { .. } => 2,
            Msg::Tool { .. } => 3,
        }
    }
}

/// An OpenAI content value as protocol content: text parts become text
/// chunks, picture parts a picture chunk. A part counts as a picture by the
/// same rule the runner's `find_images` uses (an `image` / `image_url` key or
/// type `image`), so the placeholders always match the decoded pictures.
fn content_of(v: Option<&Value>) -> Result<Content, String> {
    match v {
        None | Some(Value::Null) => Ok(Content::Str(String::new())),
        Some(Value::String(s)) => Ok(Content::Str(s.clone())),
        Some(Value::Array(parts)) => {
            let mut out = Vec::with_capacity(parts.len());
            for p in parts {
                if crate::video_input::is_video_part(p) {
                    return Err("video is not served on this model".to_owned());
                }
                if p.get("image").is_some()
                    || p.get("image_url").is_some()
                    || p.get("type").and_then(Value::as_str) == Some("image")
                {
                    out.push(Chunk::Image);
                    continue;
                }
                match p.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        out.push(Chunk::Text(
                            p.get("text")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                        ))
                    }
                    Some("thinking") => out.push(Chunk::Think(
                        p.get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    )),
                    Some(other) => {
                        return Err(format!("unsupported content part {other:?} on this model"));
                    }
                    None => return Err("content part without a type".to_owned()),
                }
            }
            Ok(Content::Chunks(out))
        }
        Some(other) => Err(format!("unsupported content value {other}")),
    }
}

/// The reference's `_normalize_json_content` then `_parse_json_content`:
/// empty -> `{}`, JSON -> re-dumped Python-style, anything else -> the string
/// as a JSON string.
fn normalize_args(v: Option<&Value>) -> String {
    let parsed = match v {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.is_empty() => json!({}),
        Some(Value::String(s)) => {
            serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(other) => other.clone(),
    };
    super::py_json::dumps(&parsed)
}

/// A turn's content where the protocol takes no pictures (every turn but
/// the user's).
fn text_content_of(v: Option<&Value>, role: &str) -> Result<Content, String> {
    let c = content_of(v)?;
    if let Content::Chunks(chunks) = &c
        && chunks.contains(&Chunk::Image)
    {
        return Err(format!(
            "pictures are taken in user turns only, not in a {role} turn"
        ));
    }
    Ok(c)
}

fn parse_message(m: &Value) -> Result<Msg, String> {
    let obj = m.as_object().ok_or("every message must be a JSON object")?;
    let role = obj.get("role").and_then(Value::as_str).unwrap_or_default();
    Ok(match role {
        "system" | "developer" => Msg::System(text_content_of(obj.get("content"), role)?),
        "user" => Msg::User(content_of(obj.get("content"))?),
        "tool" => Msg::Tool {
            call_id: obj
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            content: text_content_of(obj.get("content"), role)?,
        },
        "assistant" => {
            let mut content = text_content_of(obj.get("content"), role)?;
            let thought = obj
                .get("reasoning_content")
                .filter(|v| !v.is_null())
                .or_else(|| obj.get("reasoning").filter(|v| !v.is_null()))
                .and_then(Value::as_str);
            if let Some(t) = thought {
                // the reference puts the turn's reasoning first, closed
                content = match content {
                    Content::Str(s) => {
                        Content::Chunks(vec![Chunk::Think(t.to_owned()), Chunk::Text(s)])
                    }
                    Content::Chunks(mut c) => {
                        c.insert(0, Chunk::Think(t.to_owned()));
                        Content::Chunks(c)
                    }
                };
            }
            let mut calls = Vec::new();
            if let Some(Value::Array(tc)) = obj.get("tool_calls") {
                for c in tc {
                    let f = c.get("function").unwrap_or(c);
                    calls.push(Call {
                        id: c.get("id").and_then(Value::as_str).map(str::to_owned),
                        name: f
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                        args: normalize_args(f.get("arguments")),
                    });
                }
            }
            Msg::Assistant { content, calls }
        }
        other => {
            return Err(format!(
                "unsupported message role {other:?}, expected system, developer, user, assistant \
                 or tool"
            ));
        }
    })
}

/// The reference's `_aggregate_content_chunks_impl` (v15: chunks of one
/// message joined with "", messages with "\n\n").
fn aggregate(contents: &[&Content]) -> Content {
    const MSG_JOIN: &str = "\n\n";
    let mut all: Vec<Chunk> = Vec::new();
    let mut cur = String::new();
    let mut have_text = false;
    for c in contents {
        let needs_sep = have_text;
        if c.is_empty() {
            continue;
        }
        match c {
            Content::Str(s) => {
                if needs_sep {
                    cur.push_str(MSG_JOIN);
                }
                cur.push_str(s);
                have_text = true;
            }
            Content::Chunks(chunks) => {
                let mut sep = needs_sep;
                for ch in chunks {
                    match ch {
                        Chunk::Text(t) => {
                            if t.is_empty() {
                                continue;
                            }
                            if have_text && sep {
                                cur.push_str(MSG_JOIN);
                            }
                            cur.push_str(t);
                            have_text = true;
                            sep = false;
                        }
                        other => {
                            if have_text {
                                all.push(Chunk::Text(std::mem::take(&mut cur)));
                                have_text = false;
                            }
                            all.push(other.clone());
                        }
                    }
                }
            }
        }
    }
    if all.is_empty() {
        return Content::Str(cur);
    }
    if have_text {
        all.push(Chunk::Text(cur));
    }
    Content::Chunks(all)
}

/// The reference's `_aggregate_messages` for v15.
fn normalize(msgs: Vec<Msg>) -> Vec<Msg> {
    let mut out: Vec<Msg> = Vec::new();
    let mut latest_ids: Vec<String> = Vec::new();
    let mut i = 0;
    while i < msgs.len() {
        let role = msgs[i].role();
        let j = msgs[i..]
            .iter()
            .position(|m| m.role() != role)
            .map_or(msgs.len(), |k| i + k);
        let group = &msgs[i..j];
        match role {
            1 => {
                let cs: Vec<&Content> = group
                    .iter()
                    .filter_map(|m| match m {
                        Msg::User(c) => Some(c),
                        _ => None,
                    })
                    .collect();
                out.push(Msg::User(aggregate(&cs)));
            }
            2 => {
                let mut cs = Vec::new();
                let mut calls = Vec::new();
                for m in group {
                    if let Msg::Assistant { content, calls: c } = m {
                        cs.push(content);
                        calls.extend(c.iter().cloned());
                    }
                }
                latest_ids.extend(calls.iter().filter_map(|c| c.id.clone()));
                out.push(Msg::Assistant {
                    content: aggregate(&cs),
                    calls,
                });
            }
            3 => {
                let mut tools: Vec<(usize, Msg)> = group
                    .iter()
                    .enumerate()
                    .map(|(k, m)| match m {
                        Msg::Tool { call_id, content } => (
                            k,
                            Msg::Tool {
                                call_id: call_id.clone(),
                                content: aggregate(&[content]),
                            },
                        ),
                        other => (k, other.clone()),
                    })
                    .collect();
                // the calls' order, then the results' own (unknown ids last)
                let rank = |m: &Msg| match m {
                    Msg::Tool { call_id, .. } => call_id
                        .as_ref()
                        .and_then(|id| latest_ids.iter().position(|x| x == id))
                        .unwrap_or(usize::MAX),
                    _ => usize::MAX,
                };
                tools.sort_by_key(|(k, m)| (rank(m), *k));
                out.extend(tools.into_iter().map(|(_, m)| m));
                latest_ids.clear();
            }
            _ => {
                out.extend(group.iter().map(|m| match m {
                    Msg::System(c) => Msg::System(aggregate(&[c])),
                    other => other.clone(),
                }));
            }
        }
        i = j;
    }
    if !msgs.is_empty() && out.is_empty() {
        out.push(Msg::User(Content::Str(String::new())));
    }
    out
}

/// The reference's tool rendering: `Tool.model_dump(exclude strict)` -
/// type, then the function's name, description ("" when absent) and
/// parameters ({} when absent), in that order.
fn tools_json(tools: &[Value]) -> Result<String, String> {
    let mut list = Vec::with_capacity(tools.len());
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .ok_or("every tool needs a function name")?;
        let mut func = Map::new();
        func.insert("name".into(), Value::String(name.to_owned()));
        func.insert(
            "description".into(),
            f.get("description")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or(json!("")),
        );
        func.insert(
            "parameters".into(),
            f.get("parameters")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or(json!({})),
        );
        let mut tool = Map::new();
        tool.insert("type".into(), json!("function"));
        tool.insert("function".into(), Value::Object(func));
        list.push(Value::Object(tool));
    }
    Ok(super::py_json::dumps(&Value::Array(list)))
}

fn push_content(r: &mut Rendered, c: &Content) {
    match c {
        Content::Str(s) => r.dt(s),
        Content::Chunks(chunks) => {
            for ch in chunks {
                match ch {
                    Chunk::Text(t) => r.dt(t),
                    Chunk::Think(t) => {
                        r.sp("[THINK]");
                        r.dt(t);
                        r.sp("[/THINK]");
                    }
                    Chunk::Image => r.sp("[IMG]"),
                }
            }
        }
    }
}

/// Encode `messages` (+ `tools`) the way the reference does; the model's turn
/// starts right after (no generation prompt to add).
pub(crate) fn encode(
    messages: &[Value],
    tools: Option<&[Value]>,
    c: &Controls,
) -> Result<Rendered, String> {
    let parsed = messages
        .iter()
        .map(parse_message)
        .collect::<Result<Vec<_>, _>>()?;
    let msgs = normalize(parsed);
    let tools = tools.unwrap_or_default();
    let first_user = msgs.iter().position(|m| matches!(m, Msg::User(_)));
    let mut r = Rendered::default();
    r.sp("<s>");
    for (i, m) in msgs.iter().enumerate() {
        match m {
            Msg::System(content) => {
                r.sp("[SYSTEM_PROMPT]");
                push_content(&mut r, content);
                r.sp("[/SYSTEM_PROMPT]");
            }
            Msg::User(content) => {
                if Some(i) == first_user {
                    if !tools.is_empty() {
                        r.sp("[AVAILABLE_TOOLS]");
                        r.dt(&tools_json(tools)?);
                        r.sp("[/AVAILABLE_TOOLS]");
                    }
                    // top-level keys sorted (the reference's), the schema's
                    // own order kept
                    let mut s = Map::new();
                    if let Some(schema) = &c.json_schema {
                        s.insert("json_schema".into(), schema.clone());
                    }
                    s.insert("reasoning_effort".into(), json!(c.effort.name()));
                    r.sp("[MODEL_SETTINGS]");
                    r.dt(&super::py_json::dumps(&Value::Object(s)));
                    r.sp("[/MODEL_SETTINGS]");
                }
                r.sp("[INST]");
                push_content(&mut r, content);
                r.sp("[/INST]");
            }
            Msg::Assistant { content, calls } => {
                push_content(&mut r, content);
                for call in calls {
                    r.sp("[TOOL_CALLS]");
                    r.dt(&call.name);
                    r.sp("[ARGS]");
                    r.dt(&call.args);
                }
                r.sp("</s>");
            }
            Msg::Tool { content, .. } => {
                r.sp("[TOOL_RESULTS]");
                push_content(&mut r, content);
                r.sp("[/TOOL_RESULTS]");
            }
        }
    }
    Ok(r)
}

#[cfg(test)]
#[path = "mistral5_tests.rs"]
mod tests;
