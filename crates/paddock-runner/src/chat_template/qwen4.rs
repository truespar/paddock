//! Qwen4's chat protocol, encoded natively: a port of the reference encoder
//! Qwen ships beside the weights (`encoding_qwen4.py`), used instead of
//! rendering the compatibility Jinja template the checkpoint also carries.
//!
//! Why not the template. The reference builds a conversation as segments and
//! tokenizes each on its own: protocol scaffolding with control tokens
//! recognized, message data (text, reasoning, tool schemas, tool calls, tool
//! results) with them refused. A flat string can say neither half of that:
//!
//! - data can never become a control token - a literal `<think>` in a user
//!   message stays text (the content shield gets this right for templates
//!   too, by masking);
//! - a segment edge is a BPE edge. Rendered flat, the effort line's closing
//!   `.` and the tools block's `\n\n` meet in one pre-token (`.\n\n`, which is
//!   one vocabulary entry), and a JSON tool result's closing `}` meets the
//!   turn's `\n`; the ids the model was trained on have them apart. Qwen's
//!   template says so itself: re-tokenizing its string does not reproduce the
//!   encoder's ids.
//!
//! [`encode`] returns the rendered text - byte-identical to the template's
//! (tested), so everything downstream that reads the prompt string (thinking
//! detection, media slots) is unchanged - plus the segments, which
//! `GgufTokenizer::encode_segments` encodes.
//!
//! One deliberate departure from the Python encoder: a run of tool results is
//! reordered to its calls' order only when every result in it is text, as
//! the template does. Pictures are collected from the request before the
//! prompt is built, in message order; moving a tool result that carries one
//! would pair it with another result's picture slot.

use std::ops::Range;

use serde_json::{Map, Value};

/// Reasoning effort, the template's four levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Effort {
    XHigh,
    High,
    Low,
    Off,
}

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Effort::XHigh => "xhigh",
            Effort::High => "high",
            Effort::Low => "low",
            Effort::Off => "off",
        }
    }
}

/// The thinking controls a request carries in `chat_template_kwargs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Controls {
    pub effort: Effort,
    /// Keep the reasoning of assistant turns before the last user turn
    /// (default on).
    pub preserve_thinking: bool,
}

/// Read `enable_thinking`, `reasoning_effort` and `preserve_thinking` the way
/// the reference validates them: unset effort is `high`, `enable_thinking =
/// false` is `off`, and the two disagreeing is an error rather than a guess.
/// A null value is unset.
pub(crate) fn controls(kwargs: Option<&Value>) -> Result<Controls, String> {
    let obj = match kwargs {
        None => None,
        Some(Value::Object(o)) => Some(o),
        Some(_) => return Err("chat_template_kwargs must be a JSON object".to_owned()),
    };
    let get = |k: &str| obj.and_then(|o| o.get(k)).filter(|v| !v.is_null());
    let enable = match get("enable_thinking") {
        None => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => {
            return Err(format!(
                "unsupported enable_thinking value {v}, expected true, false or null"
            ));
        }
    };
    let effort = match get("reasoning_effort") {
        None => None,
        Some(Value::String(s)) => Some(match s.as_str() {
            "xhigh" => Effort::XHigh,
            "high" => Effort::High,
            "low" => Effort::Low,
            "off" => Effort::Off,
            other => {
                return Err(format!(
                    "unsupported reasoning_effort {other:?}, expected xhigh, high, low or off"
                ));
            }
        }),
        Some(v) => {
            return Err(format!(
                "unsupported reasoning_effort {v}, expected xhigh, high, low or off"
            ));
        }
    };
    let effort = match (enable, effort) {
        (None | Some(true), None) => Effort::High,
        (Some(true), Some(Effort::Off)) => {
            return Err(
                "conflicting thinking settings: enable_thinking=true with reasoning_effort=off"
                    .to_owned(),
            );
        }
        (None | Some(true), Some(e)) => e,
        (Some(false), None | Some(Effort::Off)) => Effort::Off,
        (Some(false), Some(e)) => {
            return Err(format!(
                "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
                e.name()
            ));
        }
    };
    let preserve_thinking = match get("preserve_thinking") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(v) => {
            return Err(format!(
                "unsupported preserve_thinking value {v}, expected true, false or null"
            ));
        }
    };
    Ok(Controls {
        effort,
        preserve_thinking,
    })
}

/// A rendered conversation and its segments (`special`: scaffolding encoded
/// with control tokens recognized; otherwise data encoded as plain text).
/// The segments cover `text` in order, every byte once.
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
    /// data: never a control token
    fn dt(&mut self, s: &str) {
        self.push(s, false);
    }
}

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VIDEO: &str = "<|vision_start|><|video_pad|><|vision_end|>";
const AUDIO: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// Encode `messages` (+ `tools`) the way the reference encoder does, the
/// generation prompt included.
pub(crate) fn encode(
    messages: &[Value],
    tools: Option<&[Value]>,
    c: Controls,
) -> Result<Rendered, String> {
    let msgs = normalize(messages, c.preserve_thinking)?;
    let tools = normalize_tools(tools.unwrap_or_default())?;
    let mut r = Rendered::default();

    // the effort instruction is a system turn of its own, ahead of the
    // caller's, and it carries the tools block
    r.sp(&format!("{IM_START}system\n"));
    r.dt(&format!("Reasoning effort is set to {}.", c.effort.name()));
    if !tools.is_empty() {
        r.sp("\n\n");
        tools_block(&mut r, &tools);
    }
    r.sp(&format!("{IM_END}\n"));

    for m in &msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or_default();
        match role {
            "system" | "user" => {
                r.sp(&format!("{IM_START}{role}\n"));
                for (s, special) in content(m.get("content"))? {
                    r.push(&s, special);
                }
                r.sp(&format!("{IM_END}\n"));
            }
            "assistant" => assistant(&mut r, m)?,
            "tool" => {
                r.sp(&format!("{IM_START}tool\n"));
                for (s, special) in content(m.get("content"))? {
                    r.push(&s, special);
                }
                r.sp(&format!("\n{IM_END}\n"));
            }
            _ => unreachable!("normalize checked the role"),
        }
    }

    // the generation prompt: an open think block, pre-closed when off (no
    // padding newline either way)
    r.sp(&format!("{IM_START}assistant\n"));
    r.sp("<think>");
    if c.effort == Effort::Off {
        r.sp("</think>");
    }
    Ok(r)
}

/// Roles, reasoning field names, `preserve_thinking`, tool-result order.
fn normalize(messages: &[Value], preserve: bool) -> Result<Vec<Map<String, Value>>, String> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let mut m = m
            .as_object()
            .cloned()
            .ok_or("every message must be a JSON object")?;
        let role = m.get("role").and_then(Value::as_str).unwrap_or_default();
        let role = match role {
            // developer renders as a system turn
            "developer" => "system",
            "system" | "user" | "assistant" | "tool" => role,
            other => {
                return Err(format!(
                    "unsupported message role {other:?}, expected system, developer, user, \
                     assistant or tool"
                ));
            }
        };
        m.insert("role".to_owned(), Value::String(role.to_owned()));
        if !m.contains_key("reasoning_content")
            && let Some(r) = m.remove("reasoning")
        {
            m.insert("reasoning_content".to_owned(), r);
        }
        out.push(m);
    }
    if !preserve {
        // a tool or system turn does not start a new task; with no user turn
        // at all every reasoning block is kept
        if let Some(last_user) = out
            .iter()
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        {
            for m in &mut out[..last_user] {
                if m.get("role").and_then(Value::as_str) == Some("assistant") {
                    m.insert("reasoning_content".to_owned(), Value::Array(Vec::new()));
                }
            }
        }
    }
    Ok(reorder_tool_results(out))
}

/// Each run of tool results in the order of the calls before it, matched by
/// `tool_call_id` (or `id`) - left as sent when any result in the run does
/// not resolve, or carries more than text (module docs).
fn reorder_tool_results(msgs: Vec<Map<String, Value>>) -> Vec<Map<String, Value>> {
    let mut out = Vec::with_capacity(msgs.len());
    let mut index: Vec<(String, usize)> = Vec::new();
    let mut it = msgs.into_iter().peekable();
    while let Some(m) = it.next() {
        match m.get("role").and_then(Value::as_str) {
            Some("assistant") => {
                index.clear();
                if let Some(Value::Array(calls)) = m.get("tool_calls") {
                    for (pos, call) in calls.iter().enumerate() {
                        let Some(id) = call.get("id").filter(|v| !v.is_null()) else {
                            continue;
                        };
                        let id = id_text(id);
                        // a repeated id keeps its first position
                        if !index.iter().any(|(k, _)| *k == id) {
                            index.push((id, pos));
                        }
                    }
                }
                out.push(m);
            }
            Some("tool") => {
                let mut run = vec![m];
                while it
                    .peek()
                    .is_some_and(|n| n.get("role").and_then(Value::as_str) == Some("tool"))
                {
                    run.extend(it.next());
                }
                let keyed: Option<Vec<usize>> = run
                    .iter()
                    .map(|t| {
                        // Python's dict.get(tool_call_id, id): a present key
                        // wins even when null
                        let cid = match t.get("tool_call_id") {
                            Some(v) => v,
                            None => t.get("id").unwrap_or(&Value::Null),
                        };
                        if cid.is_null() || !text_only(t.get("content")) {
                            return None;
                        }
                        let cid = id_text(cid);
                        index.iter().find(|(k, _)| *k == cid).map(|(_, p)| *p)
                    })
                    .collect();
                match keyed {
                    Some(pos) => {
                        let mut order: Vec<usize> = (0..run.len()).collect();
                        // stable: equal positions keep their arrival order
                        order.sort_by_key(|&i| pos[i]);
                        let mut run: Vec<Option<_>> = run.into_iter().map(Some).collect();
                        out.extend(order.into_iter().filter_map(|i| run[i].take()));
                    }
                    None => out.extend(run),
                }
            }
            _ => out.push(m),
        }
    }
    out
}

/// A call id compared as Python's `str(id)` would print it.
fn id_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Content with no media part: a string, null, or a list of strings / text
/// parts.
fn text_only(c: Option<&Value>) -> bool {
    match c {
        None | Some(Value::Null | Value::String(_)) => true,
        Some(Value::Array(parts)) => parts
            .iter()
            .all(|p| p.is_string() || p.get("type").and_then(Value::as_str) == Some("text")),
        Some(_) => false,
    }
}

/// A message's content as segments: text is data, media parts are their
/// placeholder scaffolding, anything else is its JSON as data.
fn content(c: Option<&Value>) -> Result<Vec<(String, bool)>, String> {
    let mut out = Vec::new();
    match c {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => out.push((s.clone(), false)),
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(s) = part.as_str() {
                    out.push((s.to_owned(), false));
                    continue;
                }
                let ty = part.get("type").and_then(Value::as_str);
                match ty {
                    Some("text") => {
                        let t = part.get("text").and_then(Value::as_str).unwrap_or_default();
                        out.push((t.to_owned(), false));
                    }
                    Some("image" | "image_url") => out.push((IMAGE.to_owned(), true)),
                    Some("video" | "video_url") => out.push((VIDEO.to_owned(), true)),
                    Some("audio" | "audio_url") => out.push((AUDIO.to_owned(), true)),
                    other => {
                        return Err(format!(
                            "unsupported content part type {:?}, expected text, image, \
                             image_url, video, video_url, audio or audio_url",
                            other.unwrap_or("<none>")
                        ));
                    }
                }
            }
        }
        Some(other) => out.push((super::py_json::dumps(other), false)),
    }
    Ok(out)
}

/// The reasoning block's text: a string verbatim, a list's text parts joined
/// (other parts as JSON), anything else as JSON.
fn reasoning_text(r: Option<&Value>) -> String {
    match r {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Value::String(s) => s.clone(),
                Value::Object(o) if matches!(o.get("type"), None | Some(Value::Null)) => o
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("text") => o
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                other => super::py_json::dumps(other),
            })
            .collect(),
        Some(other) => super::py_json::dumps(other),
    }
}

/// Python's `str.isspace`: Unicode White_Space plus the four ASCII
/// separators (U+001C..U+001F) it also counts.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn assistant(r: &mut Rendered, m: &Map<String, Value>) -> Result<(), String> {
    r.sp(&format!("{IM_START}assistant\n"));
    // the content's outer data edges are trimmed, stopping at the first
    // media segment: a stray newline a turn was generated with would
    // otherwise re-encode differently and move the cached prefix
    let mut body = content(m.get("content"))?;
    for (s, special) in body.iter_mut() {
        if s.is_empty() {
            continue;
        }
        if *special {
            break;
        }
        *s = s.trim_start_matches(py_space).to_owned();
        if !s.is_empty() {
            break;
        }
    }
    for (s, special) in body.iter_mut().rev() {
        if s.is_empty() {
            continue;
        }
        if *special {
            break;
        }
        *s = s.trim_end_matches(py_space).to_owned();
        if !s.is_empty() {
            break;
        }
    }
    // every historical turn has exactly one tight think block; an empty one
    // is `<think></think>`
    let reasoning = reasoning_text(m.get("reasoning_content"));
    r.sp("<think>");
    r.dt(reasoning.trim_matches(py_space));
    r.sp("</think>");
    for (s, special) in &body {
        r.push(s, *special);
    }
    if let Some(Value::Array(calls)) = m.get("tool_calls") {
        for call in calls {
            tool_call(r, call)?;
        }
    }
    r.sp(IM_END);
    r.sp("\n");
    Ok(())
}

/// `<tool_call>` / `</tool_call>` are control tokens; everything between them
/// is one data segment, so its ids are those of the text encoded whole (a cut
/// at `<function=` would split `=bash` the model reads as `=b` + `ash`).
fn tool_call(r: &mut Rendered, call: &Value) -> Result<(), String> {
    let (name, args) = match call.get("function") {
        Some(f @ Value::Object(_)) => (f.get("name"), f.get("arguments")),
        _ => (call.get("name"), call.get("arguments")),
    };
    let name = match name {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => super::py_json::dumps(other),
    };
    let mut body = format!("<function={name}>\n");
    for (k, v) in arguments(args)? {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        match &v {
            Value::String(s) => body.push_str(s),
            other => body.push_str(&super::py_json::dumps(other)),
        }
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    r.sp("<tool_call>\n");
    r.dt(&body);
    r.sp("</tool_call>");
    Ok(())
}

/// A call's arguments as ordered pairs: a JSON object (or the JSON string of
/// one - the OpenAI spelling), or a list of objects whose pairs run in order.
/// Anything unreadable is an error, as in the reference's strict mode.
fn arguments(a: Option<&Value>) -> Result<Vec<(String, Value)>, String> {
    let parsed;
    let a = match a {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => {
            let s = s.trim();
            if s.is_empty() {
                return Ok(Vec::new());
            }
            parsed = serde_json::from_str::<Value>(s)
                .map_err(|_| format!("tool call arguments are not valid JSON: {s:?}"))?;
            &parsed
        }
        Some(v) => v,
    };
    match a {
        Value::Object(o) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                let Value::Object(o) = item else {
                    return Err(format!(
                        "tool call argument list elements must be objects, got {item}"
                    ));
                };
                out.extend(o.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Ok(out)
        }
        other => Err(format!(
            "tool call arguments must be an object, got {other}"
        )),
    }
}

/// Tools as `{"type": "function", "function": {..}}`, whatever shape they
/// came in.
fn normalize_tools(tools: &[Value]) -> Result<Vec<Value>, String> {
    tools
        .iter()
        .map(|t| {
            let Value::Object(o) = t else {
                return Err(format!("unsupported tool spec {t}"));
            };
            if o.get("type").and_then(Value::as_str) == Some("function")
                && o.contains_key("function")
            {
                return Ok(t.clone());
            }
            let function = o.get("function").cloned().unwrap_or_else(|| t.clone());
            let mut w = Map::new();
            w.insert("type".to_owned(), Value::String("function".to_owned()));
            w.insert("function".to_owned(), function);
            Ok(Value::Object(w))
        })
        .collect()
}

fn tools_block(r: &mut Rendered, tools: &[Value]) {
    r.sp(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        r.dt(&super::py_json::dumps(t));
        r.sp("\n");
    }
    r.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    // only <tool_call> has boundary tokens; the example's names are text
    r.sp("<tool_call>\n");
    r.dt(
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n",
    );
    r.sp("</tool_call>");
}

#[cfg(test)]
#[path = "qwen4_tests.rs"]
mod tests;
