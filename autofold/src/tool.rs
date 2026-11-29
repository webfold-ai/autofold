//! `foldlm_tool` — the function-calling surface for `foldlm`.
//!
//! The foldlm carries on as a normal token LM; a tool call is encoded as a
//! structured sub-sequence in its regular output. This module:
//!
//!   1. defines a [`ToolSchema`] (which tools exist, what args each takes)
//!   2. reserves a small set of "tool protocol" tokens the foldlm vocab MUST allocate
//!   3. extracts [`ToolCall`] structs from a decoded text stream
//!
//! ## The protocol
//!
//! A tool call, after token decoding, is:
//!
//! ```text
//! <CALL> tool_name { key = value , key = value } <END>
//! ```
//!
//! Whitespace inside the call is flexible; the post-processor tolerates it.
//! Outside a call, foldlm emits text normally — no other change.
//!
//! ## Why a post-processor (and not a constrained decoder)
//!
//! The closed-form ridge read already produces a probability over the full vocab.
//! Constraining the decoder would mean either (a) running the grammar as a finite-
//! state machine alongside the read, which the corpus hasn't collapsed yet, or
//! (b) learning a separate tool-token head. Both are real work for v1. For v0
//! the schema lives in `ToolSchema` and the post-processor validates emitted text
//! against it — a wrong tool name or unknown arg is rejected, not silently passed.
//!
//! ## Reserved tokens
//!
//! The foldlm vocab MUST contain these tokens at the positions [`Protocol`] returns.
//! The convention is "near the end of the vocab" so they don't collide with normal
//! text — `foldlm`'s byte/char vocabularies don't enumerate that range.
//!
//! [`Protocol::attach_to_vocab`] returns a new vocab with the reserved tokens
//! appended and the protocol wired up.
//!
//! ```ignore
//! use autofold::tool::{Protocol, ToolSchema, ToolDef, extract_tool_calls};
//!
//! let proto = Protocol::default();
//! let schema = ToolSchema::new(vec![
//!     ToolDef::new("transcribe", vec![("audio_ref", ArgKind::Text)]),
//!     ToolDef::new("end_call",    vec![]),
//! ]);
//! let (vocab, proto) = proto.attach_to_vocab(my_vocab);
//! // ... foldlm.run(vocab) → emits ids including reserved tokens ...
//! let text = decode(&ids, &vocab);
//! let calls = extract_tool_calls(&text, &schema);
//! ```

use apeiron::map::hashtrinity::Table;

/// The argument types the schema accepts. Anything else is rejected at extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArgKind {
    Text,
    Number,
    Bool,
}

/// One named argument in a [`ToolDef`]. The schema is permissive about the
/// value type — `ArgKind` is documented, not enforced — so a numeric argument
/// that comes back as a string parses fine and the caller can convert.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArgDef {
    pub name: String,
    pub kind: ArgKind,
}

impl ArgDef {
    pub fn new(name: impl Into<String>, kind: ArgKind) -> Self {
        Self {
            name: name.into(),
            kind,
        }
    }
}

/// One tool the agent may call.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ToolDef {
    pub name: String,
    pub args: Vec<ArgDef>,
}

impl ToolDef {
    pub fn new(name: impl Into<String>, args: Vec<(&str, ArgKind)>) -> Self {
        Self {
            name: name.into(),
            args: args.into_iter().map(|(n, k)| ArgDef::new(n, k)).collect(),
        }
    }
}

/// The set of tools available to the foldlm agent. Tools not in the schema are
/// rejected by [`extract_tool_calls`] — that is the schema's whole job at v0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolSchema {
    tools: Vec<ToolDef>,
}

impl ToolSchema {
    pub fn new(tools: Vec<ToolDef>) -> Self {
        Self { tools }
    }

    pub fn tools(&self) -> &[ToolDef] {
        &self.tools
    }

    pub fn find(&self, name: &str) -> Option<&ToolDef> {
        self.tools.iter().find(|t| t.name == name)
    }
}

/// One extracted tool call from a decoded text stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub tool: String,
    pub args: Table<String, String>,
}

impl ToolCall {
    pub fn arg(&self, name: &str) -> Option<&str> {
        self.args.get_at(name).map(String::as_str)
    }

    /// The number of args in this call.
    pub fn arg_count(&self) -> usize {
        let mut n = 0usize;
        for _ in &self.args {
            n += 1;
        }
        n
    }
}

/// The reserved token strings. The foldlm vocab MUST contain all of these;
/// see [`Protocol::attach_to_vocab`] for the helper that wires them in.
pub const RESERVED: &[&str] = &[
    "<CALL>",  // start of a tool call
    "<END>",   // end of a tool call
    "<LB>",    // { inside a call
    "<RB>",    // } inside a call
    "<EQ>",    // = inside a call
    "<COMMA>", // , inside a call
];

/// Wired reserved-token ids. Stable across a session: `attach_to_vocab` always
/// returns the same mapping for a given input vocab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Protocol {
    pub call_id: usize,
    pub end_id: usize,
    pub lb_id: usize,
    pub rb_id: usize,
    pub eq_id: usize,
    pub comma_id: usize,
}

impl Default for Protocol {
    fn default() -> Self {
        // The reserved tokens start at the first id that is guaranteed
        // unused — the length of any vocab the protocol is attached to.
        // Before `attach_to_vocab` runs, the ids are placeholders; after,
        // they reflect the real position.
        Self {
            call_id: usize::MAX - 6,
            end_id: usize::MAX - 5,
            lb_id: usize::MAX - 4,
            rb_id: usize::MAX - 3,
            eq_id: usize::MAX - 2,
            comma_id: usize::MAX - 1,
        }
    }
}

impl Protocol {
    /// Append the reserved tokens to `vocab` and return the wired protocol.
    ///
    /// `vocab` should be the foldlm's full token list (chars, bytes, or BPE —
    /// whatever the foldlm carries). The reserved tokens are appended in
    /// [`RESERVED`] order and must not already be present; this is a hard
    /// invariant the caller is expected to enforce. `foldlm`'s own vocab
    /// builder never produces `<...>` tokens, so this holds in practice.
    pub fn attach_to_vocab(mut self, mut vocab: Vec<String>) -> (Vec<String>, Self) {
        let base = vocab.len();
        for &t in RESERVED {
            vocab.push(t.to_string());
        }
        self.call_id = base + 0;
        self.end_id = base + 1;
        self.lb_id = base + 2;
        self.rb_id = base + 3;
        self.eq_id = base + 4;
        self.comma_id = base + 5;
        (vocab, self)
    }

    /// True if `id` is one of the reserved protocol tokens.
    pub fn is_reserved(&self, id: usize) -> bool {
        id == self.call_id
            || id == self.end_id
            || id == self.lb_id
            || id == self.rb_id
            || id == self.eq_id
            || id == self.comma_id
    }
}

/// Errors returned by [`extract_tool_calls`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolError {
    /// A `<CALL>` was opened but never closed before the end of input.
    UnclosedCall,
    /// The tool name inside `<CALL>...<END>` is not in the schema.
    UnknownTool(String),
    /// An arg key inside a tool call is not declared in the schema.
    UnknownArg { tool: String, arg: String },
    /// `<END>` appeared outside any tool call.
    StrayEnd,
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolError::UnclosedCall => {
                f.write_str("tool call opened with <CALL> but no <END>")
            }
            ToolError::UnknownTool(n) => write!(f, "tool '{n}' is not in the schema"),
            ToolError::UnknownArg { tool, arg } => {
                write!(f, "arg '{arg}' is not declared on tool '{tool}'")
            }
            ToolError::StrayEnd => f.write_str("<END> appeared outside a tool call"),
        }
    }
}

impl std::error::Error for ToolError {}

/// Pull the tool calls out of a decoded text stream.
///
/// The text is scanned left-to-right; everything outside `<CALL>...<END>` is
/// discarded. Inside a call the parser is greedy on `name { key = value , key =
/// value }`; whitespace is flexible; quoting is NOT supported at v0 (values may
/// not contain commas or `=`).
///
/// Returns the parsed calls in source order. The first error short-circuits
/// and the partial result is dropped — the agent should regenerate rather than
/// dispatch a half-parsed call.
pub fn extract_tool_calls(
    text: &str,
    schema: &ToolSchema,
) -> Result<Vec<ToolCall>, ToolError> {
    let mut out = Vec::new();
    let mut rest = text;

    while let Some(open) = rest.find("<CALL>") {
        let before = &rest[..open];
        // Strip text before the call only for diagnostic value (not returned).
        let _ = before;
        let after = &rest[open + "<CALL>".len()..];
        let close = after.find("<END>").ok_or(ToolError::UnclosedCall)?;
        let inner = after[..close].trim();
        let call = parse_one(inner, schema)?;
        out.push(call);
        rest = &after[close + "<END>".len()..];
    }

    if rest.contains("<END>") {
        return Err(ToolError::StrayEnd);
    }

    Ok(out)
}

fn parse_one(inner: &str, schema: &ToolSchema) -> Result<ToolCall, ToolError> {
    // `name { k = v , k = v }`
    let lb = inner
        .find('{')
        .ok_or_else(|| ToolError::UnknownTool(inner.to_string()))?;
    let rb = inner
        .rfind('}')
        .ok_or_else(|| ToolError::UnknownTool(inner.to_string()))?;
    if rb <= lb {
        return Err(ToolError::UnknownTool(inner.to_string()));
    }
    let name = inner[..lb].trim();
    let body = &inner[lb + 1..rb];

    let def = schema
        .find(name)
        .ok_or_else(|| ToolError::UnknownTool(name.to_string()))?;

    let mut args: Table<String, String> = Table::new();
    if !body.trim().is_empty() {
        for piece in body.split(',') {
            let piece = piece.trim();
            if piece.is_empty() {
                continue;
            }
            let eq = piece.find('=').ok_or_else(|| ToolError::UnknownArg {
                tool: name.to_string(),
                arg: piece.to_string(),
            })?;
            let key = piece[..eq].trim();
            let value = piece[eq + 1..].trim();
            if !def.args.iter().any(|a| a.name == key) {
                return Err(ToolError::UnknownArg {
                    tool: name.to_string(),
                    arg: key.to_string(),
                });
            }
            args.insert(key.to_string(), value.to_string());
        }
    }

    Ok(ToolCall {
        tool: def.name.clone(),
        args,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> ToolSchema {
        ToolSchema::new(vec![
            ToolDef::new(
                "transcribe",
                vec![("audio_ref", ArgKind::Text), ("language", ArgKind::Text)],
            ),
            ToolDef::new("end_call", vec![]),
            ToolDef::new("route_speaker", vec![("speaker_id", ArgKind::Number)]),
        ])
    }

    #[test]
    fn extract_a_single_call_with_no_args() {
        let calls =
            extract_tool_calls("hello world <CALL> end_call {} <END> bye", &schema())
                .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool, "end_call");
        assert_eq!(calls[0].arg_count(), 0);
    }

    #[test]
    fn extract_a_single_call_with_two_args() {
        let calls = extract_tool_calls(
            "<CALL> transcribe { audio_ref = clip_42 , language = en-AU } <END>",
            &schema(),
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool, "transcribe");
        assert_eq!(calls[0].arg("audio_ref"), Some("clip_42"));
        assert_eq!(calls[0].arg("language"), Some("en-AU"));
    }

    #[test]
    fn extract_multiple_calls_in_source_order() {
        let text = "see <CALL> transcribe { audio_ref = a } <END> then <CALL> route_speaker { speaker_id = 2 } <END> done";
        let calls = extract_tool_calls(text, &schema()).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].tool, "transcribe");
        assert_eq!(calls[1].tool, "route_speaker");
        assert_eq!(calls[1].arg("speaker_id"), Some("2"));
    }

    #[test]
    fn reject_unknown_tool() {
        let err = extract_tool_calls("<CALL> not_a_tool {} <END>", &schema()).unwrap_err();
        assert_eq!(err, ToolError::UnknownTool("not_a_tool".into()));
    }

    #[test]
    fn reject_unknown_arg() {
        let err =
            extract_tool_calls("<CALL> transcribe { not_an_arg = v } <END>", &schema())
                .unwrap_err();
        assert!(
            matches!(err, ToolError::UnknownArg { tool, arg } if tool == "transcribe" && arg == "not_an_arg")
        );
    }

    #[test]
    fn reject_unclosed_call() {
        let err = extract_tool_calls("oops <CALL> end_call {", &schema()).unwrap_err();
        assert_eq!(err, ToolError::UnclosedCall);
    }

    #[test]
    fn reject_stray_end() {
        let err = extract_tool_calls("hello <END> world", &schema()).unwrap_err();
        assert_eq!(err, ToolError::StrayEnd);
    }

    #[test]
    fn text_outside_calls_is_ignored() {
        let text = "I'll just talk normally here <CALL> end_call {} <END> and then some more chatter";
        let calls = extract_tool_calls(text, &schema()).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool, "end_call");
    }

    #[test]
    fn protocol_attach_appends_reserved_tokens() {
        let proto = Protocol::default();
        let base: Vec<String> = (0..100).map(|i| format!("tok_{i}")).collect();
        let (vocab, wired) = proto.attach_to_vocab(base);
        assert_eq!(vocab.len(), 106);
        assert_eq!(vocab[100], "<CALL>");
        assert_eq!(vocab[101], "<END>");
        assert_eq!(vocab[105], "<COMMA>");
        assert_eq!(wired.call_id, 100);
        assert_eq!(wired.end_id, 101);
        assert!(wired.is_reserved(100));
        assert!(!wired.is_reserved(50));
    }
}
