//! Parse Mistral 5 assistant output into reasoning, content and tool calls.
//!
//! The model opens its own reasoning (the prompt ends at `[/INST]` or
//! `[/TOOL_RESULTS]`) and writes the turn as
//!
//! ```text
//! [THINK]THOUGHT[/THINK]ANSWER[TOOL_CALLS]NAME[ARGS]{json}[TOOL_CALLS]NAME[ARGS]{json}</s>
//! ```
//!
//! - the thought is reasoning, everything after `[/THINK]` up to the first
//!   `[TOOL_CALLS]` the answer; a turn that skips the thought is all answer;
//! - each call is `[TOOL_CALLS]` + the function name + `[ARGS]` + its
//!   arguments as JSON; parallel calls follow back to back;
//! - `</s>` is the eos (a stop token - it never reaches the text).
//!
//! Every marker is a single special token (`[THINK]` 34, `[/THINK]` 35,
//! `[TOOL_CALLS]` 9, `[ARGS]` 32), so a marker never splits across streaming
//! deltas. A call is complete once the next call opens or its arguments
//! parse as whole JSON (the last one has no closer of its own before the
//! eos); until then it streams nothing.

use serde_json::Value;

use crate::parsers::ToolHints;
pub use crate::parsers::{Parsed, ToolCallRaw};

pub(crate) const THINK: &str = "[THINK]";
pub(crate) const THINK_END: &str = "[/THINK]";
pub(crate) const CALLS: &str = "[TOOL_CALLS]";
pub(crate) const ARGS: &str = "[ARGS]";
pub(crate) const EOS: &str = "</s>";

/// Parse one assistant turn. `hints: None` = the request declared no tools ->
/// call syntax stays visible content, verbatim.
pub fn parse(text: &str, hints: Option<&ToolHints>) -> Parsed {
    let mut out = Parsed::default();
    let text = text.split(EOS).next().unwrap_or("");
    // the thought: from a leading [THINK] to its close (or the end, while
    // it is still being written)
    let (reasoning, rest) = match text.trim_start().strip_prefix(THINK) {
        Some(body) => match body.find(THINK_END) {
            Some(e) => (Some(&body[..e]), &body[e + THINK_END.len()..]),
            None => (Some(body), ""),
        },
        None => (None, text),
    };
    if let Some(r) = reasoning.map(str::trim).filter(|r| !r.is_empty()) {
        out.reasoning = Some(r.to_owned());
    }
    let (answer, calls) = match rest.find(CALLS) {
        Some(i) => (&rest[..i], Some(&rest[i..])),
        None => (rest, None),
    };
    let mut content = answer.trim().to_owned();
    if let Some(calls) = calls {
        if hints.is_none() {
            // no tools declared: the call syntax is just text
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(calls.trim());
        } else {
            let parts: Vec<&str> = calls.split(CALLS).skip(1).collect();
            for (k, part) in parts.iter().enumerate() {
                let last = k + 1 == parts.len();
                let Some((name, args)) = part.split_once(ARGS) else {
                    // a name still being typed (or a call with no arguments
                    // marker - nothing to hand a client)
                    break;
                };
                let name = name.trim();
                let parsed = serde_json::from_str::<Value>(args.trim());
                match parsed {
                    Ok(v) if !name.is_empty() => {
                        out.tool_calls.push(ToolCallRaw {
                            name: name.to_owned(),
                            arguments: match v {
                                Value::Null => "{}".to_owned(),
                                other => other.to_string(),
                            },
                        });
                        out.complete_calls = out.tool_calls.len();
                    }
                    // a finished call whose arguments are not JSON: keep
                    // what the model wrote visible rather than drop it
                    _ if !last => {
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(part.trim());
                    }
                    // the last call's JSON is still arriving
                    _ => {}
                }
            }
        }
    }
    if !content.is_empty() {
        out.content = Some(content);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hints() -> ToolHints {
        ToolHints::default()
    }

    #[test]
    fn reasoning_then_answer() {
        let p = parse("[THINK]The user wants X.[/THINK]Here is X.", None);
        assert_eq!(p.reasoning.as_deref(), Some("The user wants X."));
        assert_eq!(p.content.as_deref(), Some("Here is X."));
        assert!(p.tool_calls.is_empty());
    }

    #[test]
    fn parallel_calls() {
        let t = "[THINK]two lookups[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 3}[TOOL_CALLS]get_time[ARGS]{}";
        let p = parse(t, Some(&hints()));
        assert_eq!(p.tool_calls.len(), 2);
        assert_eq!(p.complete_calls, 2);
        assert_eq!(p.tool_calls[0].name, "get_weather");
        assert_eq!(p.tool_calls[0].arguments, "{\"city\":\"Paris\",\"days\":3}");
        assert_eq!(p.tool_calls[1].arguments, "{}");
        assert_eq!(p.content, None);
        assert_eq!(p.finish_reason(), "tool_calls");
    }

    #[test]
    fn answer_then_call() {
        let t = "[THINK]search[/THINK]Let me search.[TOOL_CALLS]web_search[ARGS]{\"q\": \"x\"}";
        let p = parse(t, Some(&hints()));
        assert_eq!(p.content.as_deref(), Some("Let me search."));
        assert_eq!(p.tool_calls.len(), 1);
    }

    #[test]
    fn an_open_call_streams_nothing() {
        let p = parse(
            "[THINK]x[/THINK][TOOL_CALLS]get_weather[ARGS]{\"ci",
            Some(&hints()),
        );
        assert!(p.tool_calls.is_empty());
        assert_eq!(p.content, None);
        let p = parse("[THINK]x[/THINK][TOOL_CALLS]get_wea", Some(&hints()));
        assert!(p.tool_calls.is_empty());
    }

    #[test]
    fn open_thought_streams_as_reasoning() {
        let p = parse("[THINK]still thinking", None);
        assert_eq!(p.reasoning.as_deref(), Some("still thinking"));
        assert_eq!(p.content, None);
    }

    #[test]
    fn no_tools_declared_keeps_the_call_visible() {
        let p = parse("[TOOL_CALLS]f[ARGS]{}", None);
        assert!(p.tool_calls.is_empty());
        assert_eq!(p.content.as_deref(), Some("[TOOL_CALLS]f[ARGS]{}"));
    }

    #[test]
    fn streaming_prefixes_hold() {
        let full = "[THINK]Let me think about it[/THINK]The answer is 42.";
        let mut last = (String::new(), String::new());
        for end in (1..=full.len()).filter(|&e| full.is_char_boundary(e)) {
            // markers are single tokens: a stream never shows half of one
            if [THINK, THINK_END].iter().any(|m| {
                full.match_indices(m)
                    .any(|(i, _)| i < end && end < i + m.len())
            }) {
                continue;
            }
            let p = parse(&full[..end], None);
            let r = p.reasoning.unwrap_or_default();
            let c = p.content.unwrap_or_default();
            assert!(r.starts_with(&last.0), "reasoning shrank at {end}");
            assert!(c.starts_with(&last.1), "content shrank at {end}");
            last = (r, c);
        }
        assert_eq!(last.0, "Let me think about it");
        assert_eq!(last.1, "The answer is 42.");
    }
}
