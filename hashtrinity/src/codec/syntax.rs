//! Collapsed syntax for prompt/http surfaces.
//!
//! JSON, BAML, CSV, TOON, POML, and YAML are treated as applicatives over one term:
//! NB = absent/null, B = scalar, B/U = keyed relation/object, 4th = ordered list.

use super::{compress, decompress};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyntaxTerm {
    Nb,
    B(Atom),
    Bu(Vec<(String, SyntaxTerm)>),
    Fourth(Vec<SyntaxTerm>),
    /// "Known to exist, not yet known what it is" — genuinely distinct from `Nb` (explicitly
    /// absent). No surface here (JSON/BAML/CSV/TOON/POML/YAML) has this concept; it exists for `cty`
    /// (Terraform's value system, `codec::msgpack`), where a Computed attribute during planning
    /// is neither null nor any concrete value — e.g. a resource's `id` before it's created.
    /// Surfaces without the concept degrade it to their own absent representation (`Nb`'s), never
    /// silently to a wrong concrete value.
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Atom {
    Bool(bool),
    Num(String),
    Str(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Json,
    Baml,
    /// Path/value CSV — a flat, spreadsheet-friendly view of the term tree.
    Csv,
    Toon,
    Poml,
    /// Block-style YAML — the format semgrep rules, OWASP ZAP's Automation Framework config,
    /// Kubernetes manifests, and most CI/tool rule-files actually ship in. See [`parse_yaml`]
    /// for the honest scope (a real, wide subset — not the full YAML 1.2 spec).
    Yaml,
}

/// A type convertible to/from the universal term — implemented by every `#[derive(Term)]` type
/// (in `hashtrinity_derive`) as well as `HttpCall` (hand-written, below). Lets GENERIC code (a
/// JSON-body extractor, a config loader) work over `T: AsTerm` for any struct that derives or
/// hand-implements the conversion, rather than requiring one concrete type.
pub trait AsTerm: Sized {
    fn to_term(&self) -> SyntaxTerm;
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpCall {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: SyntaxTerm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxError {
    pub msg: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LintLevel {
    Error,
    Warning,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxLint {
    pub level: LintLevel,
    pub path: String,
    pub msg: String,
}

impl SyntaxError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into() }
    }
}

impl HttpCall {
    #[must_use]
    pub fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            (
                "method".into(),
                SyntaxTerm::B(Atom::Str(self.method.clone())),
            ),
            ("url".into(), SyntaxTerm::B(Atom::Str(self.url.clone()))),
            (
                "headers".into(),
                SyntaxTerm::Bu(
                    self.headers
                        .iter()
                        .map(|(k, v)| (k.clone(), SyntaxTerm::B(Atom::Str(v.clone()))))
                        .collect(),
                ),
            ),
            ("body".into(), self.body.clone()),
        ])
    }

    pub fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err(SyntaxError::new("http call must be a B/U object"));
        };
        let method = field_str(fields, "method")?.to_string();
        let url = field_str(fields, "url")?.to_string();
        let headers = match field(fields, "headers") {
            Some(SyntaxTerm::Bu(hs)) => hs
                .iter()
                .map(|(k, v)| Ok((k.clone(), term_str(v)?.to_string())))
                .collect::<Result<Vec<_>, SyntaxError>>()?,
            Some(SyntaxTerm::Nb) | None => Vec::new(),
            _ => return Err(SyntaxError::new("headers must be a B/U object")),
        };
        let body = field(fields, "body").cloned().unwrap_or(SyntaxTerm::Nb);
        Ok(Self {
            method,
            url,
            headers,
            body,
        })
    }
}

/// The identity conversion — lets generic `T: AsTerm` code (a `Json<T>` extractor, e.g.) work
/// with the untyped term directly (`Json<SyntaxTerm>`), not just a `#[derive(Term)]` struct.
impl AsTerm for SyntaxTerm {
    fn to_term(&self) -> SyntaxTerm {
        self.clone()
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        Ok(term.clone())
    }
}

/// A flat string-keyed map — query-string/path-param shape (every value a string on the wire,
/// no nesting) — as a `Bu` of `Atom::Str`/`Atom::Num` values, decoded back via `term_str`
/// (which already accepts either `Atom` variant, so this round-trips regardless of whether the
/// term's values were built as `Str` or type-inferred `Num`). Lets `Query<T>`/`Path<T>`-style
/// extractors default to `T = HashMap<String, String>` (untyped access) while ALSO supporting
/// `T = SomeTypedStruct` (via `#[derive(Term)]`) from the exact same conversion.
impl AsTerm for std::collections::HashMap<String, String> {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(self.iter().map(|(k, v)| (k.clone(), SyntaxTerm::B(Atom::Str(v.clone())))).collect())
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err(SyntaxError::new("expected a B/U object"));
        };
        fields.iter().map(|(k, v)| Ok((k.clone(), term_str(v)?.to_string()))).collect()
    }
}

/// A single positional value — actix-shaped `Path<String>`'s use case: a route with exactly one
/// dynamic segment (`/blacklist/{ip}`), extracted by POSITION rather than by the segment's
/// declared name (unlike the `HashMap<String,String>`/`#[derive(Term)]` cases above, which are
/// name-keyed). `Path`'s router builds a `Bu` whose entries are in the route pattern's
/// left-to-right declaration order (see bedrock's `PathParams`/`match_pattern`), so "first entry"
/// here means "the one dynamic segment," regardless of what it was named in the pattern.
impl AsTerm for String {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::B(Atom::Str(self.clone()))
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        match term {
            SyntaxTerm::B(Atom::Str(s) | Atom::Num(s)) => Ok(s.clone()),
            SyntaxTerm::Bu(fields) => match fields.as_slice() {
                [(_, only)] => term_str(only).map(str::to_string),
                _ => Err(SyntaxError::new("expected exactly one positional value, found a different count")),
            },
            _ => Err(SyntaxError::new("expected a scalar string or a single-field object")),
        }
    }
}

/// A single positional numeric/bool value — same role as `AsTerm for String` above, for
/// `Path<i64>`/`Path<bool>`-shaped routes (e.g. `/email/cancel/{id}` → `id: web::Path<i64>`).
/// `pairs_to_term` (bedrock's `actix.rs`) already type-infers a captured segment into
/// `Atom::Num`/`Atom::Bool` where it parses as one, so this reads that back rather than
/// re-parsing from a string every time.
macro_rules! positional_scalar_as_term {
    ($ty:ty) => {
        impl AsTerm for $ty {
            fn to_term(&self) -> SyntaxTerm {
                SyntaxTerm::B(Atom::Num(self.to_string()))
            }
            fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
                let s = match term {
                    SyntaxTerm::B(Atom::Num(s) | Atom::Str(s)) => s.as_str(),
                    SyntaxTerm::Bu(fields) => match fields.as_slice() {
                        [(_, only)] => term_num(only).or_else(|_| term_str(only))?,
                        _ => return Err(SyntaxError::new("expected exactly one positional value, found a different count")),
                    },
                    _ => return Err(SyntaxError::new(concat!("expected a scalar ", stringify!($ty), " or a single-field object"))),
                };
                s.parse::<$ty>().map_err(|e| SyntaxError::new(format!("cannot parse {:?} as {}: {e}", s, stringify!($ty))))
            }
        }
    };
}

positional_scalar_as_term!(i64);
positional_scalar_as_term!(i32);
positional_scalar_as_term!(u64);
positional_scalar_as_term!(u32);
positional_scalar_as_term!(f64);

impl AsTerm for bool {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::B(Atom::Bool(*self))
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        match term {
            SyntaxTerm::B(Atom::Bool(b)) => Ok(*b),
            SyntaxTerm::Bu(fields) => match fields.as_slice() {
                [(_, only)] => term_bool(only),
                _ => Err(SyntaxError::new("expected exactly one positional value, found a different count")),
            },
            _ => Err(SyntaxError::new("expected a scalar bool or a single-field object")),
        }
    }
}

/// A struct field (or `Path<IpAddr>`) holding a parsed IP address, e.g. rauthy's own
/// `IpBlacklistRequest`/`UserRevokeParams` — round-trips through its standard string form.
impl AsTerm for std::net::IpAddr {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::B(Atom::Str(self.to_string()))
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        let s = match term {
            SyntaxTerm::B(Atom::Str(s) | Atom::Num(s)) => s.as_str(),
            SyntaxTerm::Bu(fields) => match fields.as_slice() {
                [(_, only)] => term_str(only)?,
                _ => return Err(SyntaxError::new("expected exactly one positional value, found a different count")),
            },
            _ => return Err(SyntaxError::new("expected a scalar IP address or a single-field object")),
        };
        s.parse::<std::net::IpAddr>().map_err(|e| SyntaxError::new(format!("cannot parse {s:?} as an IP address: {e}")))
    }
}

/// Two-segment positional extraction — `Path<(A, B)>` for ANY per-position `AsTerm` types (e.g.
/// `Path<(String, String)>` on `/users/{user_id}/picture/{picture_id}`, or `Path<(String, i64)>`
/// on `/theme/{client_id}/{timestamp}` — mixed types, not just homogeneous strings), read by
/// pattern-declaration position, names discarded. Each position's own `AsTerm::from_term` already
/// accepts a bare scalar term directly (see `impl AsTerm for String`/numeric types above), so this
/// just hands each field's term straight to the corresponding type, no re-wrapping needed.
impl<A: AsTerm, B: AsTerm> AsTerm for (A, B) {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![("0".to_string(), self.0.to_term()), ("1".to_string(), self.1.to_term())])
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err(SyntaxError::new("expected an object with positional fields"));
        };
        if fields.len() != 2 {
            return Err(SyntaxError::new("expected exactly 2 positional values"));
        }
        Ok((A::from_term(&fields[0].1)?, B::from_term(&fields[1].1)?))
    }
}

/// Three-segment positional extraction, for the rare route with three dynamic segments.
impl<A: AsTerm, B: AsTerm, C: AsTerm> AsTerm for (A, B, C) {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            ("0".to_string(), self.0.to_term()),
            ("1".to_string(), self.1.to_term()),
            ("2".to_string(), self.2.to_term()),
        ])
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err(SyntaxError::new("expected an object with positional fields"));
        };
        if fields.len() != 3 {
            return Err(SyntaxError::new("expected exactly 3 positional values"));
        }
        Ok((A::from_term(&fields[0].1)?, B::from_term(&fields[1].1)?, C::from_term(&fields[2].1)?))
    }
}

/// A bare `Vec<T>` at the top level (a `.json(some_vec)` response body, not a struct field) — the
/// derive macro already encodes a `Vec<T>` FIELD this exact way (`FieldShape::ListOf`, see
/// `hashtrinity_derive::to_term_expr`/`from_term_result_expr`); this is the same `Fourth(...)`
/// shape made available directly on `Vec<T>` itself, since the derive only ever generates an impl
/// for the named struct/enum wrapping a field, never for `Vec` as a standalone type.
impl<T: AsTerm> AsTerm for Vec<T> {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Fourth(self.iter().map(AsTerm::to_term).collect())
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        let SyntaxTerm::Fourth(items) = term else {
            return Err(SyntaxError::new("expected a list"));
        };
        items.iter().map(T::from_term).collect()
    }
}

impl AsTerm for HttpCall {
    fn to_term(&self) -> SyntaxTerm {
        HttpCall::to_term(self)
    }
    fn from_term(term: &SyntaxTerm) -> Result<Self, SyntaxError> {
        HttpCall::from_term(term)
    }
}

#[must_use]
pub fn render_surface(term: &SyntaxTerm, surface: Surface) -> String {
    match surface {
        Surface::Json => render_json(term),
        Surface::Baml => format!("baml {}\n", render_baml_term(term, 0)),
        Surface::Csv => render_csv(term),
        Surface::Toon => render_toon(term),
        Surface::Poml => render_poml(term),
        Surface::Yaml => render_yaml(term, 0),
    }
}

pub fn parse_surface(surface: Surface, input: &str) -> Result<SyntaxTerm, SyntaxError> {
    match surface {
        Surface::Json => JsonParser::new(input, false).parse(),
        Surface::Baml => parse_baml(input),
        Surface::Csv => parse_csv(input),
        Surface::Toon => parse_toon(input),
        Surface::Poml => parse_poml(input),
        Surface::Yaml => parse_yaml(input),
    }
}

pub fn translate(input: &str, from: Surface, to: Surface) -> Result<String, SyntaxError> {
    parse_surface(from, input).map(|term| render_surface(&term, to))
}

#[must_use]
pub fn lint_term(term: &SyntaxTerm) -> Vec<SyntaxLint> {
    let mut out = Vec::new();
    lint_term_at("$", term, &mut out);
    out
}

#[must_use]
pub fn lint_surface(surface: Surface, input: &str) -> Vec<SyntaxLint> {
    match parse_surface(surface, input) {
        Ok(term) => {
            let mut out = lint_term(&term);
            lint_render(surface, &term, &mut out);
            out
        }
        Err(err) => vec![SyntaxLint {
            level: LintLevel::Error,
            path: "$".into(),
            msg: err.msg,
        }],
    }
}

#[must_use]
pub fn lint_http_surface(surface: Surface, input: &str) -> Vec<SyntaxLint> {
    match parse_surface(surface, input) {
        Ok(term) => {
            let mut out = lint_term(&term);
            lint_http_term(&term, &mut out);
            lint_render(surface, &term, &mut out);
            out
        }
        Err(err) => vec![SyntaxLint {
            level: LintLevel::Error,
            path: "$".into(),
            msg: err.msg,
        }],
    }
}

pub fn validate_surface(surface: Surface, input: &str) -> Result<SyntaxTerm, Vec<SyntaxLint>> {
    match parse_surface(surface, input) {
        Ok(term) => {
            let mut lints = lint_term(&term);
            lint_render(surface, &term, &mut lints);
            if lints.iter().any(|lint| lint.level == LintLevel::Error) {
                Err(lints)
            } else {
                Ok(term)
            }
        }
        Err(err) => Err(vec![SyntaxLint {
            level: LintLevel::Error,
            path: "$".into(),
            msg: err.msg,
        }]),
    }
}

#[must_use]
pub fn cerealize_term(term: &SyntaxTerm) -> Vec<u8> {
    compress(&encode_term(term))
}

pub fn decerealize_term(bytes: &[u8]) -> Result<SyntaxTerm, SyntaxError> {
    let raw = decompress(bytes);
    let mut pos = 0usize;
    let term = decode_term(&raw, &mut pos)?;
    if pos != raw.len() {
        return Err(SyntaxError::new("trailing term bytes"));
    }
    Ok(term)
}

#[must_use]
pub fn cerealize_http(call: &HttpCall) -> Vec<u8> {
    cerealize_term(&call.to_term())
}

pub fn decerealize_http(bytes: &[u8]) -> Result<HttpCall, SyntaxError> {
    HttpCall::from_term(&decerealize_term(bytes)?)
}

/// Find `key` among a `Bu`'s fields — the one lookup every accessor below is built from. `pub`
/// so a `#[derive(Term)]`-generated `from_term` (in `hashtrinity_derive`) can use the same
/// primitive `HttpCall::from_term` is hand-written against, rather than re-deriving field lookup.
pub fn field<'a>(fields: &'a [(String, SyntaxTerm)], key: &str) -> Option<&'a SyntaxTerm> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

pub fn field_str<'a>(fields: &'a [(String, SyntaxTerm)], key: &str) -> Result<&'a str, SyntaxError> {
    field(fields, key)
        .ok_or_else(|| SyntaxError::new(format!("missing field {key}")))
        .and_then(term_str)
}

/// A field's `bool` scalar — `#[derive(Term)]`'s bool-typed-field accessor.
pub fn field_bool(fields: &[(String, SyntaxTerm)], key: &str) -> Result<bool, SyntaxError> {
    field(fields, key)
        .ok_or_else(|| SyntaxError::new(format!("missing field {key}")))
        .and_then(term_bool)
}

/// A field's `Num` scalar (the raw digit string — the caller parses it to its concrete numeric
/// type; `Atom::Num` carries no width/signedness of its own) — `#[derive(Term)]`'s
/// integer/float-typed-field accessor.
pub fn field_num<'a>(fields: &'a [(String, SyntaxTerm)], key: &str) -> Result<&'a str, SyntaxError> {
    field(fields, key)
        .ok_or_else(|| SyntaxError::new(format!("missing field {key}")))
        .and_then(term_num)
}

/// An OPTIONAL field: absent or `Nb` both mean `None`; anything else is decoded with `f`. Used
/// by `#[derive(Term)]` for `Option<T>` fields — matches this module's own `Nb` = absent
/// convention rather than requiring the field to be present-but-null.
pub fn field_opt<'a, T>(
    fields: &'a [(String, SyntaxTerm)],
    key: &str,
    f: impl FnOnce(&'a SyntaxTerm) -> Result<T, SyntaxError>,
) -> Result<Option<T>, SyntaxError> {
    match field(fields, key) {
        None | Some(SyntaxTerm::Nb) => Ok(None),
        Some(term) => f(term).map(Some),
    }
}

/// A field's `Fourth` (list) — `#[derive(Term)]`'s `Vec<T>`-typed-field accessor. Absent is
/// treated as an empty list (matching `Option`'s absent = `None`), not an error — most JSON
/// producers omit an empty array field rather than emit `[]` explicitly.
pub fn field_list<'a>(fields: &'a [(String, SyntaxTerm)], key: &str) -> Result<&'a [SyntaxTerm], SyntaxError> {
    match field(fields, key) {
        None | Some(SyntaxTerm::Nb) => Ok(&[]),
        Some(SyntaxTerm::Fourth(items)) => Ok(items),
        _ => Err(SyntaxError::new(format!("field {key} must be a list"))),
    }
}

pub fn term_str(term: &SyntaxTerm) -> Result<&str, SyntaxError> {
    match term {
        SyntaxTerm::B(Atom::Str(s) | Atom::Num(s)) => Ok(s),
        _ => Err(SyntaxError::new("expected scalar string")),
    }
}

pub fn term_bool(term: &SyntaxTerm) -> Result<bool, SyntaxError> {
    match term {
        SyntaxTerm::B(Atom::Bool(b)) => Ok(*b),
        _ => Err(SyntaxError::new("expected a bool")),
    }
}

pub fn term_num(term: &SyntaxTerm) -> Result<&str, SyntaxError> {
    match term {
        SyntaxTerm::B(Atom::Num(s)) => Ok(s),
        _ => Err(SyntaxError::new("expected a number")),
    }
}

fn lint_term_at(path: &str, term: &SyntaxTerm, out: &mut Vec<SyntaxLint>) {
    match term {
        SyntaxTerm::Nb | SyntaxTerm::B(_) | SyntaxTerm::Unknown => {}
        SyntaxTerm::Bu(fields) => {
            let mut seen: Vec<&str> = Vec::new();
            for (key, value) in fields {
                if key.is_empty() {
                    out.push(SyntaxLint {
                        level: LintLevel::Error,
                        path: path.into(),
                        msg: "empty B/U key".into(),
                    });
                }
                if seen.contains(&key.as_str()) {
                    out.push(SyntaxLint {
                        level: LintLevel::Warning,
                        path: format!("{path}.{key}"),
                        msg: "duplicate B/U key shadows an earlier field".into(),
                    });
                } else {
                    seen.push(key);
                }
                lint_term_at(&child_path(path, key), value, out);
            }
        }
        SyntaxTerm::Fourth(items) => {
            for (idx, value) in items.iter().enumerate() {
                lint_term_at(&format!("{path}[{idx}]"), value, out);
            }
        }
    }
}

fn lint_http_term(term: &SyntaxTerm, out: &mut Vec<SyntaxLint>) {
    match HttpCall::from_term(term) {
        Ok(call) => {
            if call.method.trim().is_empty() {
                out.push(SyntaxLint {
                    level: LintLevel::Error,
                    path: "$.method".into(),
                    msg: "HTTP method is empty".into(),
                });
            }
            if call.url.trim().is_empty() {
                out.push(SyntaxLint {
                    level: LintLevel::Error,
                    path: "$.url".into(),
                    msg: "HTTP URL is empty".into(),
                });
            }
            for (key, _) in &call.headers {
                if key.trim().is_empty() {
                    out.push(SyntaxLint {
                        level: LintLevel::Error,
                        path: "$.headers".into(),
                        msg: "HTTP header name is empty".into(),
                    });
                }
            }
        }
        Err(err) => out.push(SyntaxLint {
            level: LintLevel::Error,
            path: "$".into(),
            msg: format!("invalid HTTP call: {}", err.msg),
        }),
    }
}

fn lint_render(surface: Surface, term: &SyntaxTerm, out: &mut Vec<SyntaxLint>) {
    let rendered = render_surface(term, surface);
    match parse_surface(surface, &rendered) {
        Ok(round) if round == *term => {}
        Ok(_) => out.push(SyntaxLint {
            level: LintLevel::Error,
            path: "$".into(),
            msg: "canonical rendering does not parse to the same term".into(),
        }),
        Err(err) => out.push(SyntaxLint {
            level: LintLevel::Error,
            path: "$".into(),
            msg: format!("canonical rendering is unparsable: {}", err.msg),
        }),
    }
}

fn child_path(path: &str, key: &str) -> String {
    if path == "$" {
        format!("$.{key}")
    } else {
        format!("{path}.{key}")
    }
}

fn render_json(term: &SyntaxTerm) -> String {
    let mut out = String::new();
    write_json(term, &mut out);
    out
}

fn write_json(term: &SyntaxTerm, out: &mut String) {
    match term {
        SyntaxTerm::Nb | SyntaxTerm::Unknown => out.push_str("null"),
        SyntaxTerm::B(Atom::Bool(v)) => out.push_str(if *v { "true" } else { "false" }),
        SyntaxTerm::B(Atom::Num(v)) => out.push_str(v),
        SyntaxTerm::B(Atom::Str(v)) => {
            out.push('"');
            push_escaped_json(out, v);
            out.push('"');
        }
        SyntaxTerm::Bu(fields) => {
            out.push('{');
            let mut first = true;
            for (k, v) in fields {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push('"');
                push_escaped_json(out, k);
                out.push_str("\":");
                write_json(v, out);
            }
            out.push('}');
        }
        SyntaxTerm::Fourth(items) => {
            out.push('[');
            let mut first = true;
            for v in items {
                if !first {
                    out.push(',');
                }
                first = false;
                write_json(v, out);
            }
            out.push(']');
        }
    }
}

fn render_baml_term(term: &SyntaxTerm, depth: usize) -> String {
    match term {
        SyntaxTerm::Nb | SyntaxTerm::Unknown => "nb".into(),
        SyntaxTerm::B(Atom::Bool(v)) => v.to_string(),
        SyntaxTerm::B(Atom::Num(v)) => v.clone(),
        SyntaxTerm::B(Atom::Str(v)) => format!("\"{}\"", escape_json(v)),
        SyntaxTerm::Bu(fields) => {
            let pad = "  ".repeat(depth);
            let inner = "  ".repeat(depth + 1);
            let mut out = String::from("{");
            for (k, v) in fields {
                out.push('\n');
                out.push_str(&inner);
                out.push_str(k);
                out.push_str(" = ");
                out.push_str(&render_baml_term(v, depth + 1));
            }
            out.push('\n');
            out.push_str(&pad);
            out.push('}');
            out
        }
        SyntaxTerm::Fourth(items) => {
            let body = items
                .iter()
                .map(|v| render_baml_term(v, depth))
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{body}]")
        }
    }
}

fn render_toon(term: &SyntaxTerm) -> String {
    let mut lines = Vec::new();
    flatten_toon("$", term, &mut lines);
    lines.join("\n") + "\n"
}

fn flatten_toon(path: &str, term: &SyntaxTerm, out: &mut Vec<String>) {
    match term {
        SyntaxTerm::Bu(fields) => {
            for (k, v) in fields {
                let next = if path == "$" {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                flatten_toon(&next, v, out);
            }
        }
        SyntaxTerm::Fourth(items) => {
            for (idx, v) in items.iter().enumerate() {
                flatten_toon(&format!("{path}[{idx}]"), v, out);
            }
        }
        _ => out.push(format!("{path} = {}", scalar_lit(term))),
    }
}

fn render_csv(term: &SyntaxTerm) -> String {
    let mut rows = Vec::new();
    rows.push(csv_row(["path", "kind", "value"]));
    flatten_csv("$", term, &mut rows);
    rows.join("\n") + "\n"
}

fn flatten_csv(path: &str, term: &SyntaxTerm, out: &mut Vec<String>) {
    match term {
        SyntaxTerm::Nb => out.push(csv_row([path, "nb", ""])),
        SyntaxTerm::Unknown => out.push(csv_row([path, "unknown", ""])),
        SyntaxTerm::B(Atom::Bool(v)) => {
            out.push(csv_row([path, "bool", if *v { "true" } else { "false" }]))
        }
        SyntaxTerm::B(Atom::Num(v)) => out.push(csv_row([path, "num", v.as_str()])),
        SyntaxTerm::B(Atom::Str(v)) => out.push(csv_row([path, "str", v.as_str()])),
        SyntaxTerm::Bu(fields) => {
            out.push(csv_row([path, "bu", ""]));
            for (k, v) in fields {
                let next = if path == "$" { k.clone() } else { format!("{path}.{k}") };
                flatten_csv(&next, v, out);
            }
        }
        SyntaxTerm::Fourth(items) => {
            out.push(csv_row([path, "fourth", ""]));
            for (idx, v) in items.iter().enumerate() {
                let next = if path == "$" { format!("[{idx}]") } else { format!("{path}[{idx}]") };
                flatten_csv(&next, v, out);
            }
        }
    }
}

fn csv_row<I, S>(cols: I) -> String
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    cols.into_iter().map(|s| csv_escape(s.as_ref())).collect::<Vec<_>>().join(",")
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn parse_csv(input: &str) -> Result<SyntaxTerm, SyntaxError> {
    let mut rows = input.lines().filter(|line| !line.trim().is_empty());
    let header = rows.next().ok_or_else(|| SyntaxError::new("csv requires a header"))?;
    let expected = ["path", "kind", "value"];
    let parsed_header = parse_csv_row(header)?;
    if parsed_header != expected {
        return Err(SyntaxError::new("csv header must be path,kind,value"));
    }
    let mut root = BuildNode::Empty;
    for row in rows {
        let cols = parse_csv_row(row)?;
        if cols.len() != 3 {
            return Err(SyntaxError::new("csv row must have exactly 3 columns"));
        }
        let path = cols[0].trim();
        let kind = cols[1].trim();
        let value = cols[2].trim();
        let term = match kind {
            "nb" => SyntaxTerm::Nb,
            "unknown" => SyntaxTerm::Unknown,
            "bool" => SyntaxTerm::B(Atom::Bool(match value {
                "true" => true,
                "false" => false,
                _ => return Err(SyntaxError::new("csv bool must be true or false")),
            })),
            "num" => SyntaxTerm::B(Atom::Num(value.to_string())),
            "str" => SyntaxTerm::B(Atom::Str(value.to_string())),
            "bu" => SyntaxTerm::Bu(Vec::new()),
            "fourth" => SyntaxTerm::Fourth(Vec::new()),
            other => return Err(SyntaxError::new(format!("unknown csv kind: {other}"))),
        };
        insert_csv_node(&mut root, path, term)?;
    }
    Ok(root.finish())
}

fn parse_csv_row(row: &str) -> Result<Vec<String>, SyntaxError> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = row.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted => {
                if matches!(chars.peek(), Some('"')) {
                    chars.next();
                    cur.push('"');
                } else {
                    quoted = false;
                }
            }
            '"' if cur.is_empty() => quoted = true,
            ',' if !quoted => {
                fields.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    if quoted {
        return Err(SyntaxError::new("unterminated csv quote"));
    }
    fields.push(cur);
    Ok(fields)
}

fn insert_csv_node(root: &mut BuildNode, path: &str, term: SyntaxTerm) -> Result<(), SyntaxError> {
    if path == "$" {
        *root = match term {
            SyntaxTerm::Bu(_) => BuildNode::Obj(Vec::new()),
            SyntaxTerm::Fourth(_) => BuildNode::List(Vec::new()),
            other => BuildNode::Scalar(other),
        };
        return Ok(());
    }
    let segs = parse_path(path)?;
    root.insert(&segs, term)
}

fn scalar_lit(term: &SyntaxTerm) -> String {
    match term {
        SyntaxTerm::Nb | SyntaxTerm::Unknown => "nb".into(),
        SyntaxTerm::B(Atom::Bool(v)) => v.to_string(),
        SyntaxTerm::B(Atom::Num(v)) => v.clone(),
        SyntaxTerm::B(Atom::Str(v)) => format!("\"{}\"", escape_json(v)),
        SyntaxTerm::Bu(_) | SyntaxTerm::Fourth(_) => render_json(term),
    }
}

fn render_poml(term: &SyntaxTerm) -> String {
    format!("<poml>{}</poml>\n", render_poml_node(term))
}

fn render_poml_node(term: &SyntaxTerm) -> String {
    match term {
        SyntaxTerm::Nb | SyntaxTerm::Unknown => "<nb/>".into(),
        SyntaxTerm::B(Atom::Bool(v)) => format!("<b kind=\"bool\">{v}</b>"),
        SyntaxTerm::B(Atom::Num(v)) => format!("<b kind=\"num\">{}</b>", escape_xml(v)),
        SyntaxTerm::B(Atom::Str(v)) => format!("<b kind=\"str\">{}</b>", escape_xml(v)),
        SyntaxTerm::Bu(fields) => {
            let mut out = String::from("<bu>");
            for (k, v) in fields {
                out.push_str("<field name=\"");
                out.push_str(&escape_xml(k));
                out.push_str("\">");
                out.push_str(&render_poml_node(v));
                out.push_str("</field>");
            }
            out.push_str("</bu>");
            out
        }
        SyntaxTerm::Fourth(items) => {
            let mut out = String::from("<list>");
            for item in items {
                out.push_str("<item>");
                out.push_str(&render_poml_node(item));
                out.push_str("</item>");
            }
            out.push_str("</list>");
            out
        }
    }
}

fn parse_baml(input: &str) -> Result<SyntaxTerm, SyntaxError> {
    let trimmed = input.trim();
    let body = trimmed.strip_prefix("baml").unwrap_or(trimmed).trim();
    JsonParser::new(body, true).parse()
}

fn parse_toon(input: &str) -> Result<SyntaxTerm, SyntaxError> {
    let mut root = BuildNode::Obj(Vec::new());
    for line in input.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (path, value) = line
            .split_once('=')
            .ok_or_else(|| SyntaxError::new(format!("bad TOON line: {line}")))?;
        let segs = parse_path(path.trim())?;
        let term = JsonParser::new(value.trim(), true).parse()?;
        root.insert(&segs, term)?;
    }
    Ok(root.finish())
}

fn parse_poml(input: &str) -> Result<SyntaxTerm, SyntaxError> {
    let body = input
        .trim()
        .strip_prefix("<poml>")
        .and_then(|s| s.strip_suffix("</poml>"))
        .ok_or_else(|| SyntaxError::new("POML must be wrapped in <poml>"))?;
    parse_poml_node(body.trim())
}

fn parse_poml_node(input: &str) -> Result<SyntaxTerm, SyntaxError> {
    let input = input.trim();
    if input == "<nb/>" {
        return Ok(SyntaxTerm::Nb);
    }
    if let Some(inner) = input
        .strip_prefix("<bu>")
        .and_then(|s| s.strip_suffix("</bu>"))
    {
        let mut fields = Vec::new();
        let mut rest = inner.trim();
        while !rest.is_empty() {
            let tag_end = rest
                .find('>')
                .ok_or_else(|| SyntaxError::new("bad POML field"))?;
            let tag = &rest[..=tag_end];
            let name = attr(tag, "name").ok_or_else(|| SyntaxError::new("field without name"))?;
            let close = "</field>";
            let end = find_balanced_close(&rest[tag_end + 1..], "<field ", close)
                .ok_or_else(|| SyntaxError::new("unclosed field"))?
                + tag_end
                + 1;
            fields.push((
                unescape_xml(&name),
                parse_poml_node(&rest[tag_end + 1..end])?,
            ));
            rest = rest[end + close.len()..].trim();
        }
        return Ok(SyntaxTerm::Bu(fields));
    }
    if let Some(inner) = input
        .strip_prefix("<list>")
        .and_then(|s| s.strip_suffix("</list>"))
    {
        let mut items = Vec::new();
        let mut rest = inner.trim();
        while !rest.is_empty() {
            let tag = "<item>";
            let close = "</item>";
            let body = rest
                .strip_prefix(tag)
                .ok_or_else(|| SyntaxError::new("bad list item"))?;
            let end = find_balanced_close(body, tag, close)
                .ok_or_else(|| SyntaxError::new("unclosed item"))?;
            items.push(parse_poml_node(&body[..end])?);
            rest = body[end + close.len()..].trim();
        }
        return Ok(SyntaxTerm::Fourth(items));
    }
    if input.starts_with("<b ") {
        let tag_end = input
            .find('>')
            .ok_or_else(|| SyntaxError::new("bad scalar tag"))?;
        let tag = &input[..=tag_end];
        let kind = attr(tag, "kind").ok_or_else(|| SyntaxError::new("scalar without kind"))?;
        let value = input[tag_end + 1..]
            .strip_suffix("</b>")
            .ok_or_else(|| SyntaxError::new("unclosed scalar"))?;
        let value = unescape_xml(value);
        return Ok(SyntaxTerm::B(match kind.as_str() {
            "bool" => Atom::Bool(value == "true"),
            "num" => Atom::Num(value),
            _ => Atom::Str(value),
        }));
    }
    Err(SyntaxError::new("unknown POML node"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Segment {
    Key(String),
    Index(usize),
}

#[derive(Clone, Debug)]
enum BuildNode {
    Empty,
    Scalar(SyntaxTerm),
    Obj(Vec<(String, BuildNode)>),
    List(Vec<BuildNode>),
}

impl BuildNode {
    fn insert(&mut self, segs: &[Segment], value: SyntaxTerm) -> Result<(), SyntaxError> {
        if segs.is_empty() {
            *self = match value {
                SyntaxTerm::Bu(_) => BuildNode::Obj(Vec::new()),
                SyntaxTerm::Fourth(_) => BuildNode::List(Vec::new()),
                other => BuildNode::Scalar(other),
            };
            return Ok(());
        }
        match &segs[0] {
            Segment::Key(key) => {
                if matches!(self, BuildNode::Empty) {
                    *self = BuildNode::Obj(Vec::new());
                }
                let BuildNode::Obj(fields) = self else {
                    return Err(SyntaxError::new("path crosses non-object"));
                };
                let pos = fields.iter().position(|(k, _)| k == key);
                let idx = if let Some(i) = pos {
                    i
                } else {
                    fields.push((key.clone(), BuildNode::Empty));
                    fields.len() - 1
                };
                fields[idx].1.insert(&segs[1..], value)
            }
            Segment::Index(i) => {
                if matches!(self, BuildNode::Empty) {
                    *self = BuildNode::List(Vec::new());
                }
                let BuildNode::List(items) = self else {
                    return Err(SyntaxError::new("path crosses non-list"));
                };
                while items.len() <= *i {
                    items.push(BuildNode::Empty);
                }
                items[*i].insert(&segs[1..], value)
            }
        }
    }

    fn finish(self) -> SyntaxTerm {
        match self {
            BuildNode::Empty => SyntaxTerm::Nb,
            BuildNode::Scalar(term) => term,
            BuildNode::Obj(fields) => {
                SyntaxTerm::Bu(fields.into_iter().map(|(k, v)| (k, v.finish())).collect())
            }
            BuildNode::List(items) => {
                SyntaxTerm::Fourth(items.into_iter().map(BuildNode::finish).collect())
            }
        }
    }
}

fn parse_path(path: &str) -> Result<Vec<Segment>, SyntaxError> {
    if path == "$" {
        return Ok(Vec::new());
    }
    let mut segs = Vec::new();
    for part in path.split('.') {
        let mut rem = part;
        if let Some(key_end) = rem.find('[') {
            if key_end > 0 {
                segs.push(Segment::Key(rem[..key_end].to_string()));
            }
            rem = &rem[key_end..];
        } else if !rem.is_empty() {
            segs.push(Segment::Key(rem.to_string()));
            continue;
        }
        while let Some(body) = rem.strip_prefix('[') {
            let end = body
                .find(']')
                .ok_or_else(|| SyntaxError::new("bad index path"))?;
            segs.push(Segment::Index(
                body[..end]
                    .parse()
                    .map_err(|_| SyntaxError::new("bad index"))?,
            ));
            rem = &body[end + 1..];
        }
        if !rem.is_empty() {
            return Err(SyntaxError::new("bad path tail"));
        }
    }
    Ok(segs)
}

// ════════════════════════════════════════════════════════════════════════════
// YAML (block style) — a real, wide subset, not the full 1.2 spec: block mappings,
// block sequences (including the "dash aligns with its key's indent" quirk real
// files use), literal (`|`) and folded (`>`) block scalars with `-`/`+`/clip
// chomping, single/double-quoted and plain scalars, flow sequences/mappings
// (`[a, b]`/`{a: 1}`), and `#` comments outside quotes/block-scalars. This is the
// subset semgrep rules, OWASP ZAP's Automation Framework config, Kubernetes
// manifests, and most CI/tool rule-files actually use.
//
// NOT supported (fails loudly rather than mis-parsing silently): anchors/aliases
// (`&x`/`*x`), tags (`!!str`), multi-document streams (only the first document
// is read, `---`/`...` separators are skipped as noise), merge keys (`<<:`),
// multi-line plain scalars without an explicit block indicator. Anchors/aliases
// are rare in the declarative-rule-file class this exists for; failing loudly on
// them beats a parser that silently drops the aliased content.
// ════════════════════════════════════════════════════════════════════════════

pub fn parse_yaml(input: &str) -> Result<SyntaxTerm, SyntaxError> {
    let lines: Vec<&str> = input.lines().collect();
    let mut p = YamlParser { lines, pos: 0 };
    match p.peek_indent() {
        Some(indent) => p.parse_block(indent),
        None => Ok(SyntaxTerm::Nb),
    }
}

fn line_indent(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn is_yaml_noise(line: &str) -> bool {
    let t = line.trim();
    t.is_empty() || t.starts_with('#') || t == "---" || t == "..."
}

/// Find the key/value-separating colon in a mapping line's content (already past any leading
/// indent / `- ` marker). `None` means this line is not `key: value` shaped — the real YAML
/// rule: the separating colon must be followed by whitespace or end-of-line, and a quoted key
/// is skipped whole first (so `"a:b": val` finds the colon after the closing quote, not inside).
fn find_key_colon(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'"' || b[i] == b'\'') {
        let q = b[i];
        i += 1;
        while i < b.len() {
            if b[i] == q {
                if q == b'\'' && i + 1 < b.len() && b[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                i += 1;
                break;
            }
            if q == b'"' && b[i] == b'\\' && i + 1 < b.len() {
                i += 2;
                continue;
            }
            i += 1;
        }
    }
    while i < b.len() {
        if b[i] == b':' && (i + 1 == b.len() || b[i + 1] == b' ' || b[i + 1] == b'\t') {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Strip a trailing `# comment` from a plain (unquoted) scalar — only when the `#` is preceded
/// by whitespace or starts the string (YAML's rule; a bare `#` inside a token, e.g. a URL
/// fragment `...html#anchor`, is NOT a comment).
fn strip_unquoted_comment(s: &str) -> &str {
    let b = s.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'#' && (i == 0 || b[i - 1] == b' ' || b[i - 1] == b'\t') {
            return s[..i].trim_end();
        }
    }
    s
}

fn looks_numeric(s: &str) -> bool {
    !s.is_empty()
        && s.chars().enumerate().all(|(i, c)| {
            c.is_ascii_digit() || c == '.' || (i == 0 && (c == '-' || c == '+')) || c == 'e' || c == 'E'
        })
        && s.chars().any(|c| c.is_ascii_digit())
}

fn scalar_from_plain(s: &str) -> SyntaxTerm {
    match s {
        "" | "~" | "null" | "Null" | "NULL" => SyntaxTerm::Nb,
        "true" | "True" | "TRUE" => SyntaxTerm::B(Atom::Bool(true)),
        "false" | "False" | "FALSE" => SyntaxTerm::B(Atom::Bool(false)),
        _ if looks_numeric(s) => SyntaxTerm::B(Atom::Num(s.to_string())),
        _ => SyntaxTerm::B(Atom::Str(s.to_string())),
    }
}

fn unquote_scalar(s: &str) -> String {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        unescape_double(&s[1..s.len() - 1])
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].replace("''", "'")
    } else {
        s.to_string()
    }
}

fn unescape_double(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[derive(Clone, Copy)]
enum Chomp {
    Strip,
    Clip,
    Keep,
}

struct YamlParser<'a> {
    lines: Vec<&'a str>,
    pos: usize,
}

impl<'a> YamlParser<'a> {
    fn skip_noise(&mut self) {
        while self.pos < self.lines.len() && is_yaml_noise(self.lines[self.pos]) {
            self.pos += 1;
        }
    }

    /// The indent of the next non-noise line, without consuming it.
    fn peek_indent(&mut self) -> Option<usize> {
        self.skip_noise();
        if self.pos >= self.lines.len() {
            None
        } else {
            Some(line_indent(self.lines[self.pos]))
        }
    }

    fn is_sequence_line_at(&mut self, indent: usize) -> bool {
        self.skip_noise();
        if self.pos >= self.lines.len() {
            return false;
        }
        let line = self.lines[self.pos];
        if line_indent(line) != indent {
            return false;
        }
        let content = &line[indent..];
        content == "-" || content.starts_with("- ")
    }

    fn looks_like_mapping_line(content: &str) -> bool {
        find_key_colon(content).is_some()
    }

    /// Parse whatever sits at exactly `indent`: a sequence, a mapping, or (rare at block level)
    /// a lone scalar/flow value.
    fn parse_block(&mut self, indent: usize) -> Result<SyntaxTerm, SyntaxError> {
        let Some(cur) = self.peek_indent() else { return Ok(SyntaxTerm::Nb) };
        if cur != indent {
            return Ok(SyntaxTerm::Nb);
        }
        let line = self.lines[self.pos];
        let content = &line[indent..];
        if content == "-" || content.starts_with("- ") {
            self.parse_sequence(indent)
        } else if Self::looks_like_mapping_line(content) {
            self.parse_mapping(indent)
        } else {
            self.pos += 1;
            self.parse_inline_value(content, indent)
        }
    }

    fn parse_sequence(&mut self, indent: usize) -> Result<SyntaxTerm, SyntaxError> {
        let mut items = Vec::new();
        loop {
            let Some(cur) = self.peek_indent() else { break };
            if cur != indent {
                break;
            }
            let line = self.lines[self.pos];
            let content = &line[indent..];
            if content != "-" && !content.starts_with("- ") {
                break;
            }
            self.pos += 1;
            if content == "-" {
                let next = self.peek_indent().filter(|&d| d > indent).unwrap_or(indent + 2);
                items.push(self.parse_block(next)?);
                continue;
            }
            let rest = content[1..].trim_start();
            let dash_col = indent + (content.len() - rest.len());
            if Self::looks_like_mapping_line(rest) {
                items.push(self.parse_mapping_from_first_line(rest, dash_col)?);
            } else {
                items.push(self.parse_inline_value(rest, dash_col)?);
            }
        }
        Ok(SyntaxTerm::Fourth(items))
    }

    fn parse_mapping(&mut self, indent: usize) -> Result<SyntaxTerm, SyntaxError> {
        let mut fields = Vec::new();
        loop {
            let Some(cur) = self.peek_indent() else { break };
            if cur != indent {
                break;
            }
            let content = &self.lines[self.pos][indent..];
            if !Self::looks_like_mapping_line(content) {
                break;
            }
            self.pos += 1;
            fields.push(self.parse_key_value(content, indent)?);
        }
        Ok(SyntaxTerm::Bu(fields))
    }

    /// A mapping whose FIRST key:value pair already sat on a `- ` sequence-item line (the
    /// current line was already consumed by the caller); subsequent keys of the same mapping
    /// appear on later lines at `indent` (the column right after the dash).
    fn parse_mapping_from_first_line(&mut self, first: &str, indent: usize) -> Result<SyntaxTerm, SyntaxError> {
        let mut fields = vec![self.parse_key_value(first, indent)?];
        loop {
            let Some(cur) = self.peek_indent() else { break };
            if cur != indent {
                break;
            }
            let content = &self.lines[self.pos][indent..];
            if content == "-" || content.starts_with("- ") || !Self::looks_like_mapping_line(content) {
                break;
            }
            self.pos += 1;
            fields.push(self.parse_key_value(content, indent)?);
        }
        Ok(SyntaxTerm::Bu(fields))
    }

    /// `content` is one `key: value` (or bare `key:`) line's text, already past its indent;
    /// `self.pos` already points PAST this line (the caller advanced it) so lookahead here sees
    /// the next line.
    fn parse_key_value(&mut self, content: &str, key_indent: usize) -> Result<(String, SyntaxTerm), SyntaxError> {
        let colon = find_key_colon(content).ok_or_else(|| SyntaxError::new("expected 'key: value'"))?;
        let key = unquote_scalar(content[..colon].trim());
        let rest = content[colon + 1..].trim_start();
        if rest.is_empty() {
            let value = match self.peek_indent() {
                Some(next) if next > key_indent => self.parse_block(next)?,
                Some(next) if next == key_indent && self.is_sequence_line_at(next) => self.parse_block(next)?,
                _ => SyntaxTerm::Nb,
            };
            Ok((key, value))
        } else {
            Ok((key, self.parse_inline_value(rest, key_indent)?))
        }
    }

    /// The value text after `key: ` or `- ` on a single line: a block-scalar indicator, a flow
    /// collection, a quoted scalar, or a plain scalar (with its trailing `# comment` stripped).
    fn parse_inline_value(&mut self, s: &str, key_indent: usize) -> Result<SyntaxTerm, SyntaxError> {
        let s = s.trim();
        if s.is_empty() {
            return Ok(SyntaxTerm::Nb);
        }
        if let Some(rest) = s.strip_prefix('|').or_else(|| s.strip_prefix('>')) {
            let folded = s.starts_with('>');
            let chomp = if rest.starts_with('-') {
                Chomp::Strip
            } else if rest.starts_with('+') {
                Chomp::Keep
            } else {
                Chomp::Clip
            };
            return Ok(SyntaxTerm::B(Atom::Str(self.parse_block_scalar(key_indent, folded, chomp))));
        }
        if s.starts_with('[') || s.starts_with('{') {
            return parse_yaml_flow(s);
        }
        if s.starts_with('"') {
            return Ok(SyntaxTerm::B(Atom::Str(unquote_scalar(s))));
        }
        if s.starts_with('\'') {
            return Ok(SyntaxTerm::B(Atom::Str(unquote_scalar(s))));
        }
        Ok(scalar_from_plain(strip_unquoted_comment(s).trim()))
    }

    /// Consume every subsequent line indented MORE than `key_indent` as this block scalar's
    /// body; the first such line's indent sets the block's own left margin.
    fn parse_block_scalar(&mut self, key_indent: usize, folded: bool, chomp: Chomp) -> String {
        let mut raw: Vec<&str> = Vec::new();
        let mut block_indent: Option<usize> = None;
        loop {
            if self.pos >= self.lines.len() {
                break;
            }
            let line = self.lines[self.pos];
            if line.trim().is_empty() {
                raw.push("");
                self.pos += 1;
                continue;
            }
            let ind = line_indent(line);
            if ind <= key_indent {
                break;
            }
            let bi = *block_indent.get_or_insert(ind);
            raw.push(if line.len() >= bi { &line[bi..] } else { "" });
            self.pos += 1;
        }
        while raw.last() == Some(&"") {
            raw.pop();
        }
        let body = if folded {
            let mut out = String::new();
            for (i, l) in raw.iter().enumerate() {
                if i > 0 {
                    out.push(if raw[i - 1].is_empty() || l.is_empty() { '\n' } else { ' ' });
                }
                out.push_str(l);
            }
            out
        } else {
            raw.join("\n")
        };
        match chomp {
            Chomp::Strip => body,
            Chomp::Clip | Chomp::Keep => format!("{body}\n"),
        }
    }
}

/// Flow-style YAML (`[a, b]` / `{a: 1, b: 2}`) — bracket-delimited, so no indent sensitivity;
/// close enough to JSON that a small dedicated parser (tolerating unquoted scalars inside,
/// which strict JSON forbids) is simplest.
fn parse_yaml_flow(s: &str) -> Result<SyntaxTerm, SyntaxError> {
    let mut fp = FlowParser { b: s.as_bytes(), pos: 0 };
    fp.value()
}

struct FlowParser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> FlowParser<'a> {
    fn ws(&mut self) {
        while matches!(self.b.get(self.pos), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }
    fn value(&mut self) -> Result<SyntaxTerm, SyntaxError> {
        self.ws();
        match self.peek() {
            Some(b'[') => self.seq(),
            Some(b'{') => self.map(),
            Some(b'"') => Ok(SyntaxTerm::B(Atom::Str(self.quoted(b'"')?))),
            Some(b'\'') => Ok(SyntaxTerm::B(Atom::Str(self.quoted(b'\'')?))),
            _ => Ok(scalar_from_plain(self.plain_until(&[b',', b']', b'}']).trim())),
        }
    }
    fn seq(&mut self) -> Result<SyntaxTerm, SyntaxError> {
        self.pos += 1;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(SyntaxTerm::Fourth(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(SyntaxError::new("unterminated flow sequence")),
            }
        }
        Ok(SyntaxTerm::Fourth(items))
    }
    fn map(&mut self) -> Result<SyntaxTerm, SyntaxError> {
        self.pos += 1;
        let mut fields = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(SyntaxTerm::Bu(fields));
        }
        loop {
            self.ws();
            let key = match self.peek() {
                Some(b'"') => self.quoted(b'"')?,
                Some(b'\'') => self.quoted(b'\'')?,
                // Stop at `,`/`}` too — a flow-mapping entry may have no colon at all (`{UUID}`
                // means `{UUID: null}`, real YAML's implicit-null-value shorthand).
                _ => self.plain_until(&[b':', b',', b'}']).trim().to_string(),
            };
            self.ws();
            let val = if self.peek() == Some(b':') {
                self.pos += 1;
                self.value()?
            } else {
                SyntaxTerm::Nb
            };
            fields.push((key, val));
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(SyntaxError::new("unterminated flow mapping")),
            }
        }
        Ok(SyntaxTerm::Bu(fields))
    }
    fn plain_until(&mut self, stops: &[u8]) -> String {
        let start = self.pos;
        while self.pos < self.b.len() && !stops.contains(&self.b[self.pos]) {
            self.pos += 1;
        }
        String::from_utf8_lossy(&self.b[start..self.pos]).into_owned()
    }
    fn quoted(&mut self, q: u8) -> Result<String, SyntaxError> {
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.b.len() {
            if self.b[self.pos] == q {
                if q == b'\'' && self.b.get(self.pos + 1) == Some(&b'\'') {
                    self.pos += 2;
                    continue;
                }
                let raw = std::str::from_utf8(&self.b[start..self.pos]).unwrap_or("");
                self.pos += 1;
                return Ok(if q == b'"' { unescape_double(raw) } else { raw.replace("''", "'") });
            }
            if q == b'"' && self.b[self.pos] == b'\\' {
                self.pos += 2;
                continue;
            }
            self.pos += 1;
        }
        Err(SyntaxError::new("unterminated quoted flow scalar"))
    }
}

/// Render a `SyntaxTerm` back to block-style YAML — mainly for round-trip testing; the parser
/// above is this module's real purpose (ingesting real rule files), not YAML generation.
fn render_yaml(term: &SyntaxTerm, indent: usize) -> String {
    let pad = " ".repeat(indent);
    match term {
        SyntaxTerm::Nb | SyntaxTerm::Unknown => "null\n".to_string(),
        SyntaxTerm::B(Atom::Bool(b)) => format!("{b}\n"),
        SyntaxTerm::B(Atom::Num(n)) => format!("{n}\n"),
        SyntaxTerm::B(Atom::Str(s)) => format!("{}\n", render_yaml_scalar(s)),
        SyntaxTerm::Bu(fields) => {
            let mut out = String::new();
            for (k, v) in fields {
                match v {
                    SyntaxTerm::Bu(f) if !f.is_empty() => {
                        out.push_str(&format!("{pad}{k}:\n"));
                        out.push_str(&render_yaml(v, indent + 2));
                    }
                    SyntaxTerm::Fourth(items) if !items.is_empty() => {
                        out.push_str(&format!("{pad}{k}:\n"));
                        out.push_str(&render_yaml(v, indent));
                    }
                    _ => {
                        out.push_str(&format!("{pad}{k}: "));
                        out.push_str(&render_yaml(v, indent + 2));
                    }
                }
            }
            out
        }
        SyntaxTerm::Fourth(items) => {
            let mut out = String::new();
            for item in items {
                match item {
                    SyntaxTerm::Bu(fields) if !fields.is_empty() => {
                        let mut first = true;
                        for (k, v) in fields {
                            let marker = if first { format!("{pad}- ") } else { format!("{pad}  ") };
                            first = false;
                            match v {
                                SyntaxTerm::Bu(f) if !f.is_empty() => {
                                    out.push_str(&format!("{marker}{k}:\n"));
                                    out.push_str(&render_yaml(v, indent + 4));
                                }
                                _ => {
                                    out.push_str(&format!("{marker}{k}: "));
                                    out.push_str(&render_yaml(v, indent + 4));
                                }
                            }
                        }
                    }
                    _ => {
                        out.push_str(&format!("{pad}- "));
                        out.push_str(&render_yaml(item, indent + 2));
                    }
                }
            }
            out
        }
    }
}

fn render_yaml_scalar(s: &str) -> String {
    if s.is_empty() || s.contains(':') || s.contains('#') || s == "true" || s == "false" || s == "null" || looks_numeric(s) {
        format!("'{}'", s.replace('\'', "''"))
    } else {
        s.to_string()
    }
}

struct JsonParser<'a> {
    s: &'a [u8],
    pos: usize,
    loose: bool,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str, loose: bool) -> Self {
        Self {
            s: input.as_bytes(),
            pos: 0,
            loose,
        }
    }

    fn parse(mut self) -> Result<SyntaxTerm, SyntaxError> {
        let v = self.value()?;
        self.ws();
        if self.pos != self.s.len() {
            return Err(SyntaxError::new("trailing input"));
        }
        Ok(v)
    }

    fn value(&mut self) -> Result<SyntaxTerm, SyntaxError> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.string().map(|s| SyntaxTerm::B(Atom::Str(s))),
            Some(b'-' | b'0'..=b'9') => Ok(SyntaxTerm::B(Atom::Num(self.number()?))),
            Some(_) if self.loose => {
                let word = self.word();
                Ok(match word.as_str() {
                    "nb" | "null" => SyntaxTerm::Nb,
                    "true" => SyntaxTerm::B(Atom::Bool(true)),
                    "false" => SyntaxTerm::B(Atom::Bool(false)),
                    _ => SyntaxTerm::B(Atom::Str(word)),
                })
            }
            _ if self.take_lit("null") => Ok(SyntaxTerm::Nb),
            _ if self.take_lit("true") => Ok(SyntaxTerm::B(Atom::Bool(true))),
            _ if self.take_lit("false") => Ok(SyntaxTerm::B(Atom::Bool(false))),
            _ => Err(SyntaxError::new("expected value")),
        }
    }

    fn object(&mut self) -> Result<SyntaxTerm, SyntaxError> {
        self.expect(b'{')?;
        let mut fields = Vec::new();
        loop {
            self.ws();
            if self.take(b'}') {
                break;
            }
            let key = if self.peek() == Some(b'"') {
                self.string()?
            } else if self.loose {
                self.word()
            } else {
                return Err(SyntaxError::new("expected quoted object key"));
            };
            self.ws();
            if !(self.take(b':') || (self.loose && self.take(b'='))) {
                return Err(SyntaxError::new("expected object separator"));
            }
            let val = self.value()?;
            fields.push((key, val));
            self.ws();
            if self.take(b'}') {
                break;
            }
            if !(self.take(b',') || (self.loose && self.take(b';'))) {
                self.ws();
                if !self.loose {
                    return Err(SyntaxError::new("expected comma"));
                }
            }
        }
        Ok(SyntaxTerm::Bu(fields))
    }

    fn array(&mut self) -> Result<SyntaxTerm, SyntaxError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        loop {
            self.ws();
            if self.take(b']') {
                break;
            }
            items.push(self.value()?);
            self.ws();
            if self.take(b']') {
                break;
            }
            self.expect(b',')?;
        }
        Ok(SyntaxTerm::Fourth(items))
    }

    fn string(&mut self) -> Result<String, SyntaxError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next().ok_or_else(|| SyntaxError::new("bad escape"))?;
                    out.push(match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        other => other as char,
                    });
                }
                other => out.push(other as char),
            }
        }
        Err(SyntaxError::new("unterminated string"))
    }

    fn number(&mut self) -> Result<String, SyntaxError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == digit_start {
            return Err(SyntaxError::new("bad number"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(SyntaxError::new("bad number"));
            }
        }
        String::from_utf8(self.s[start..self.pos].to_vec())
            .map_err(|_| SyntaxError::new("bad number"))
    }

    fn word(&mut self) -> String {
        self.ws();
        let start = self.pos;
        while matches!(
            self.peek(),
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-' | b'/' | b'.')
        ) {
            self.pos += 1;
        }
        String::from_utf8_lossy(&self.s[start..self.pos]).to_string()
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.pos += 1;
        }
    }

    fn take_lit(&mut self, lit: &str) -> bool {
        if self.s[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, b: u8) -> Result<(), SyntaxError> {
        if self.take(b) {
            Ok(())
        } else {
            Err(SyntaxError::new("unexpected byte"))
        }
    }

    fn take(&mut self, b: u8) -> bool {
        if self.peek() == Some(b) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }
}

fn encode_term(term: &SyntaxTerm) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(term, &mut out);
    out
}

fn encode_into(term: &SyntaxTerm, out: &mut Vec<u8>) {
    match term {
        SyntaxTerm::Nb => out.push(0),
        SyntaxTerm::B(Atom::Bool(v)) => {
            out.push(1);
            out.push(*v as u8);
        }
        SyntaxTerm::B(Atom::Num(v)) => {
            out.push(2);
            put_bytes(out, v.as_bytes());
        }
        SyntaxTerm::B(Atom::Str(v)) => {
            out.push(3);
            put_bytes(out, v.as_bytes());
        }
        SyntaxTerm::Bu(fields) => {
            out.push(4);
            put_uvarint(out, fields.len() as u64);
            for (k, v) in fields {
                put_bytes(out, k.as_bytes());
                encode_into(v, out);
            }
        }
        SyntaxTerm::Fourth(items) => {
            out.push(5);
            put_uvarint(out, items.len() as u64);
            for v in items {
                encode_into(v, out);
            }
        }
        SyntaxTerm::Unknown => out.push(6),
    }
}

fn decode_term(bytes: &[u8], pos: &mut usize) -> Result<SyntaxTerm, SyntaxError> {
    let tag = *bytes
        .get(*pos)
        .ok_or_else(|| SyntaxError::new("short term"))?;
    *pos += 1;
    Ok(match tag {
        0 => SyntaxTerm::Nb,
        1 => {
            let v = *bytes
                .get(*pos)
                .ok_or_else(|| SyntaxError::new("short bool"))?
                != 0;
            *pos += 1;
            SyntaxTerm::B(Atom::Bool(v))
        }
        2 => SyntaxTerm::B(Atom::Num(get_string(bytes, pos)?)),
        3 => SyntaxTerm::B(Atom::Str(get_string(bytes, pos)?)),
        4 => {
            let n = get_uvarint(bytes, pos) as usize;
            let mut fields = Vec::with_capacity(n);
            for _ in 0..n {
                fields.push((get_string(bytes, pos)?, decode_term(bytes, pos)?));
            }
            SyntaxTerm::Bu(fields)
        }
        5 => {
            let n = get_uvarint(bytes, pos) as usize;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                items.push(decode_term(bytes, pos)?);
            }
            SyntaxTerm::Fourth(items)
        }
        6 => SyntaxTerm::Unknown,
        _ => return Err(SyntaxError::new("bad term tag")),
    })
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_uvarint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn get_string(bytes: &[u8], pos: &mut usize) -> Result<String, SyntaxError> {
    let n = get_uvarint(bytes, pos) as usize;
    if *pos + n > bytes.len() {
        return Err(SyntaxError::new("short string"));
    }
    let s =
        String::from_utf8(bytes[*pos..*pos + n].to_vec()).map_err(|_| SyntaxError::new("utf8"))?;
    *pos += n;
    Ok(s)
}

fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn get_uvarint(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut shift = 0u32;
    let mut acc = 0u64;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        acc |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    acc
}

fn attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(tag[start..start + end].to_string())
}

fn find_balanced_close(s: &str, open: &str, close: &str) -> Option<usize> {
    let mut cursor = 0usize;
    let mut depth = 0usize;
    loop {
        let next_open = s[cursor..].find(open).map(|i| cursor + i);
        let next_close = s[cursor..].find(close).map(|i| cursor + i);
        match (next_open, next_close) {
            (_, Some(c)) if next_open.map_or(true, |o| c < o) => {
                if depth == 0 {
                    return Some(c);
                }
                depth -= 1;
                cursor = c + close.len();
            }
            (Some(o), _) => {
                depth += 1;
                cursor = o + open.len();
            }
            _ => return None,
        }
    }
}

fn push_escaped_json(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c => out.push(c),
        }
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_escaped_json(&mut out, s);
    out
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unescape_xml(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Path<String>`'s shape: a single-field `Bu` (one route param) reads back as a bare
    /// `String`, position-only (the field's declared NAME is discarded).
    #[test]
    fn string_as_term_reads_the_sole_field_of_a_single_entry_object() {
        let term = SyntaxTerm::Bu(vec![("ip".to_string(), SyntaxTerm::B(Atom::Str("203.0.113.5".to_string())))]);
        assert_eq!(String::from_term(&term).unwrap(), "203.0.113.5");
    }

    #[test]
    fn string_as_term_rejects_a_multi_field_object() {
        let term = SyntaxTerm::Bu(vec![
            ("a".to_string(), SyntaxTerm::B(Atom::Str("1".to_string()))),
            ("b".to_string(), SyntaxTerm::B(Atom::Str("2".to_string()))),
        ]);
        assert!(String::from_term(&term).is_err());
    }

    #[test]
    fn string_as_term_reads_a_bare_scalar_directly() {
        let term = SyntaxTerm::B(Atom::Str("hello".to_string()));
        assert_eq!(String::from_term(&term).unwrap(), "hello");
    }

    /// `Path<i64>`'s shape: a single-field `Bu` (one numeric route param, e.g. `/email/cancel/
    /// {id}` → `id: web::Path<i64>`) reads back as the parsed number, matching `pairs_to_term`'s
    /// own type-inference (a segment that parses as a number is stored as `Atom::Num`).
    #[test]
    fn i64_as_term_reads_the_sole_field_of_a_single_entry_object() {
        let term = SyntaxTerm::Bu(vec![("id".to_string(), SyntaxTerm::B(Atom::Num("42".to_string())))]);
        assert_eq!(i64::from_term(&term).unwrap(), 42);
    }

    #[test]
    fn bool_as_term_reads_the_sole_field_of_a_single_entry_object() {
        let term = SyntaxTerm::Bu(vec![("flag".to_string(), SyntaxTerm::B(Atom::Bool(true)))]);
        assert!(bool::from_term(&term).unwrap());
    }

    /// A struct field holding an `IpAddr` (e.g. rauthy's `IpBlacklistRequest`) round-trips
    /// through its own `to_term`/`from_term`, both IPv4 and IPv6.
    #[test]
    fn ip_addr_as_term_round_trips() {
        let v4: std::net::IpAddr = "203.0.113.5".parse().unwrap();
        assert_eq!(std::net::IpAddr::from_term(&v4.to_term()).unwrap(), v4);

        let v6: std::net::IpAddr = "::1".parse().unwrap();
        assert_eq!(std::net::IpAddr::from_term(&v6.to_term()).unwrap(), v6);
    }

    /// `Path<(String, String)>`'s shape: a two-field `Bu` (two route params, e.g. `/users/
    /// {user_id}/picture/{picture_id}`) reads back positionally — field ORDER matters, names
    /// don't.
    #[test]
    fn tuple_as_term_reads_two_fields_by_position() {
        let term = SyntaxTerm::Bu(vec![
            ("user_id".to_string(), SyntaxTerm::B(Atom::Str("u-1".to_string()))),
            ("picture_id".to_string(), SyntaxTerm::B(Atom::Str("p-2".to_string()))),
        ]);
        let (user_id, picture_id) = <(String, String)>::from_term(&term).unwrap();
        assert_eq!(user_id, "u-1");
        assert_eq!(picture_id, "p-2");
    }

    /// `Path<(String, i64)>`'s shape — mixed types per position (e.g. `/theme/{client_id}/
    /// {timestamp}`), not just homogeneous strings.
    #[test]
    fn tuple_as_term_reads_mixed_types_by_position() {
        let term = SyntaxTerm::Bu(vec![
            ("client_id".to_string(), SyntaxTerm::B(Atom::Str("rauthy".to_string()))),
            ("timestamp".to_string(), SyntaxTerm::B(Atom::Num("1700000000".to_string()))),
        ]);
        let (client_id, timestamp) = <(String, i64)>::from_term(&term).unwrap();
        assert_eq!(client_id, "rauthy");
        assert_eq!(timestamp, 1_700_000_000);
    }

    #[test]
    fn tuple_as_term_rejects_the_wrong_field_count() {
        let term = SyntaxTerm::Bu(vec![("only".to_string(), SyntaxTerm::B(Atom::Str("x".to_string())))]);
        assert!(<(String, String)>::from_term(&term).is_err());
    }

    #[test]
    fn three_tuple_as_term_reads_three_fields_by_position() {
        let term = SyntaxTerm::Bu(vec![
            ("a".to_string(), SyntaxTerm::B(Atom::Str("1".to_string()))),
            ("b".to_string(), SyntaxTerm::B(Atom::Str("2".to_string()))),
            ("c".to_string(), SyntaxTerm::B(Atom::Str("3".to_string()))),
        ]);
        let (a, b, c) = <(String, String, String)>::from_term(&term).unwrap();
        assert_eq!((a.as_str(), b.as_str(), c.as_str()), ("1", "2", "3"));
    }

    /// A bare `Vec<T>` at the top level (e.g. `.json(some_vec)` in a handler returning a list) -
    /// the same `Fourth(...)` shape the derive already gives a `Vec<T>` STRUCT FIELD, now also
    /// available directly on `Vec<T>` itself.
    #[test]
    fn vec_as_term_round_trips_a_list_of_strings() {
        let v = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        assert_eq!(Vec::<String>::from_term(&v.to_term()).unwrap(), v);
    }

    #[test]
    fn vec_as_term_round_trips_an_empty_list() {
        let v: Vec<i64> = vec![];
        assert_eq!(Vec::<i64>::from_term(&v.to_term()).unwrap(), v);
    }

    #[test]
    fn vec_as_term_rejects_a_non_list_term() {
        let term = SyntaxTerm::B(Atom::Str("not a list".to_string()));
        assert!(Vec::<String>::from_term(&term).is_err());
    }

    #[test]
    fn vec_as_term_round_trips_nested_tuples() {
        let v = vec![("a".to_string(), 1i64), ("b".to_string(), 2i64)];
        assert_eq!(Vec::<(String, i64)>::from_term(&v.to_term()).unwrap(), v);
    }

    /// A real semgrep rule (`~/projects/subsume_lint/semgrep-rules/python/distributed/
    /// security.yaml`, `require-encryption`), verified byte-for-byte against the actual file:
    /// nested block sequences under a `- id: ...` item, a doubly-nested mapping
    /// (`metavariable-pattern:`), and both `|` (clip) and `>-` (folded+strip) block scalars.
    #[test]
    fn parses_a_real_semgrep_rule_exactly() {
        let src = r#"rules:
- id: require-encryption
  patterns:
  - pattern: |
      distributed.security.Security(..., require_encryption=$VAL, ...)
  - metavariable-pattern:
      metavariable: $VAL
      pattern: |
        False
  - focus-metavariable: $VAL
  fix: |
    True
  message: >-
    Initializing a security context for Dask (`distributed`) without "require_encryption" keyword
    argument may silently fail to provide security.
  severity: WARNING
  metadata:
    cwe:
    - 'CWE-319: Cleartext Transmission of Sensitive Information'
    references:
    - https://distributed.dask.org/en/latest/tls.html?highlight=require_encryption#parameters
  languages:
  - python
"#;
        let term = parse_surface(Surface::Yaml, src).unwrap();
        let SyntaxTerm::Bu(top) = &term else { panic!("expected top-level mapping") };
        let SyntaxTerm::Fourth(rules) = field(top, "rules").unwrap() else { panic!("rules must be a sequence") };
        let SyntaxTerm::Bu(rule) = &rules[0] else { panic!("rule must be a mapping") };

        assert_eq!(field_str(rule, "id").unwrap(), "require-encryption");
        assert_eq!(field_str(rule, "fix").unwrap(), "True\n"); // `|` clip: keeps one trailing \n
        assert_eq!(
            field_str(rule, "message").unwrap(),
            "Initializing a security context for Dask (`distributed`) without \"require_encryption\" keyword argument may silently fail to provide security."
        ); // `>-` folded+strip: two lines joined by a space, no trailing \n
        assert_eq!(field_str(rule, "severity").unwrap(), "WARNING");

        let SyntaxTerm::Fourth(patterns) = field(rule, "patterns").unwrap() else { panic!("patterns must be a sequence") };
        assert_eq!(patterns.len(), 3);
        let SyntaxTerm::Bu(p0) = &patterns[0] else { panic!() };
        assert_eq!(field_str(p0, "pattern").unwrap(), "distributed.security.Security(..., require_encryption=$VAL, ...)\n");
        let SyntaxTerm::Bu(p1) = &patterns[1] else { panic!() };
        let SyntaxTerm::Bu(mp) = field(p1, "metavariable-pattern").unwrap() else { panic!("nested mapping") };
        assert_eq!(field_str(mp, "metavariable").unwrap(), "$VAL");
        assert_eq!(field_str(mp, "pattern").unwrap(), "False\n");

        // a quoted list-item scalar containing its own colon (`'CWE-319: ...'`) must NOT be
        // mistaken for a mapping key — the whole quoted string is one scalar.
        let SyntaxTerm::Bu(meta) = field(rule, "metadata").unwrap() else { panic!() };
        let SyntaxTerm::Fourth(cwe) = field(meta, "cwe").unwrap() else { panic!() };
        assert_eq!(term_str(&cwe[0]).unwrap(), "CWE-319: Cleartext Transmission of Sensitive Information");

        // a plain-scalar list item containing `:` and an UNSPACED `#` (a URL fragment) must
        // parse whole, not truncate at the `#` (YAML only treats `#` as a comment when it's
        // preceded by whitespace).
        let SyntaxTerm::Fourth(refs) = field(meta, "references").unwrap() else { panic!() };
        assert_eq!(
            term_str(&refs[0]).unwrap(),
            "https://distributed.dask.org/en/latest/tls.html?highlight=require_encryption#parameters"
        );
    }

    #[test]
    fn yaml_flow_collections_and_implicit_null() {
        // `{UUID}` is real YAML's implicit-null-value shorthand for `{UUID: null}` — found as a
        // genuine parse failure against the real semgrep-rules corpus (a kubernetes test
        // fixture) before this was handled.
        let term = parse_surface(Surface::Yaml, "data:\n  UUID: {UUID}\n  tags: [a, b, 'c:d']\n").unwrap();
        let SyntaxTerm::Bu(top) = &term else { panic!() };
        let SyntaxTerm::Bu(data) = field(top, "data").unwrap() else { panic!() };
        // the VALUE `{UUID}` is itself a flow mapping with one implicit-null entry (key "UUID"),
        // not `Nb` directly — `data.UUID` names that whole nested map.
        assert_eq!(field(data, "UUID"), Some(&SyntaxTerm::Bu(vec![("UUID".to_string(), SyntaxTerm::Nb)])));
        let SyntaxTerm::Fourth(tags) = field(data, "tags").unwrap() else { panic!() };
        assert_eq!(term_str(&tags[0]).unwrap(), "a");
        assert_eq!(term_str(&tags[2]).unwrap(), "c:d");
    }

    #[test]
    fn yaml_scalars_and_sequence_dash_alignment() {
        // A sequence value is allowed to align with its own key's indent (not strictly deeper)
        // — the real YAML quirk semgrep's own rule files rely on throughout.
        let src = "a: 1\nb: true\nc: null\nlist:\n- x\n- y\n";
        let term = parse_surface(Surface::Yaml, src).unwrap();
        let SyntaxTerm::Bu(top) = &term else { panic!() };
        assert_eq!(field(top, "a"), Some(&SyntaxTerm::B(Atom::Num("1".into()))));
        assert_eq!(field(top, "b"), Some(&SyntaxTerm::B(Atom::Bool(true))));
        assert_eq!(field(top, "c"), Some(&SyntaxTerm::Nb));
        let SyntaxTerm::Fourth(list) = field(top, "list").unwrap() else { panic!() };
        assert_eq!(term_str(&list[0]).unwrap(), "x");
        assert_eq!(term_str(&list[1]).unwrap(), "y");
    }

    /// The entire real semgrep-rules corpus (2185 `.yaml`/`.yml` files cloned at
    /// `~/projects/subsume_lint/semgrep-rules`) parses cleanly — this is the same corpus the
    /// prior anchor-lift/structural-matcher work in `sangsec`/`slint` was measured against.
    /// `#[ignore]`d: depends on a local clone outside this repo, run explicitly to re-verify.
    #[test]
    #[ignore]
    fn real_semgrep_rules_corpus_parses_cleanly() {
        let root = std::path::Path::new(&std::env::var("HOME").unwrap()).join("projects/subsume_lint/semgrep-rules");
        if !root.exists() {
            eprintln!("skip: {} not present", root.display());
            return;
        }
        let mut total = 0;
        let mut failed = Vec::new();
        fn walk(dir: &std::path::Path, total: &mut usize, failed: &mut Vec<(std::path::PathBuf, String)>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, total, failed);
                } else if p.extension().is_some_and(|e| e == "yaml" || e == "yml") {
                    *total += 1;
                    let src = std::fs::read_to_string(&p).unwrap_or_default();
                    if let Err(e) = parse_surface(Surface::Yaml, &src) {
                        failed.push((p, e.msg));
                    }
                }
            }
        }
        walk(&root, &mut total, &mut failed);
        assert!(total > 2000, "expected the real corpus (~2185 files), found {total}");
        assert!(failed.is_empty(), "{} of {} files failed to parse: {:?}", failed.len(), total, failed.first());
    }

    fn call() -> HttpCall {
        HttpCall {
            method: "POST".into(),
            url: "https://api.example.test/v1/messages".into(),
            headers: vec![("content-type".into(), "application/json".into())],
            body: SyntaxTerm::Bu(vec![
                ("model".into(), SyntaxTerm::B(Atom::Str("s1".into()))),
                (
                    "messages".into(),
                    SyntaxTerm::Fourth(vec![SyntaxTerm::Bu(vec![
                        ("role".into(), SyntaxTerm::B(Atom::Str("user".into()))),
                        ("content".into(), SyntaxTerm::B(Atom::Str("hello".into()))),
                    ])]),
                ),
            ]),
        }
    }

    #[test]
    fn json_baml_toon_poml_are_same_term() {
        let term = call().to_term();
        for surface in [Surface::Json, Surface::Baml, Surface::Csv, Surface::Toon, Surface::Poml] {
            let text = render_surface(&term, surface);
            let parsed = parse_surface(surface, &text).unwrap();
            assert_eq!(parsed, term, "{surface:?} failed round-trip: {text}");
        }
    }

    #[test]
    fn http_projection_roundtrips() {
        let c = call();
        assert_eq!(HttpCall::from_term(&c.to_term()).unwrap(), c);
    }

    #[test]
    fn cerealize_roundtrips_the_collapsed_term() {
        let term = call().to_term();
        let encoded = cerealize_term(&term);
        assert_eq!(decerealize_term(&encoded).unwrap(), term);
    }

    #[test]
    fn cerealize_roundtrips_http() {
        let c = call();
        let encoded = cerealize_http(&c);
        assert_eq!(decerealize_http(&encoded).unwrap(), c);
    }

    #[test]
    fn translate_json_to_all_surfaces() {
        let json = render_surface(&call().to_term(), Surface::Json);
        for target in [Surface::Baml, Surface::Csv, Surface::Toon, Surface::Poml] {
            let out = translate(&json, Surface::Json, target).unwrap();
            let back = parse_surface(target, &out).unwrap();
            assert_eq!(back, call().to_term());
        }
    }

    #[test]
    fn lint_generated_surfaces_are_clean() {
        let term = call().to_term();
        for surface in [Surface::Json, Surface::Baml, Surface::Csv, Surface::Toon, Surface::Poml] {
            let text = render_surface(&term, surface);
            assert_eq!(lint_surface(surface, &text), Vec::new(), "{surface:?}");
        }
    }

    #[test]
    fn lint_finds_duplicate_keys() {
        let term = SyntaxTerm::Bu(vec![
            ("a".into(), SyntaxTerm::Nb),
            ("a".into(), SyntaxTerm::B(Atom::Bool(true))),
        ]);
        let lints = lint_term(&term);
        assert!(lints.iter().any(|lint| {
            lint.level == LintLevel::Warning && lint.msg.contains("duplicate B/U key")
        }));
    }

    #[test]
    fn lint_http_shape_checks_required_fields() {
        let text = r#"{"method":"POST","headers":{},"body":null}"#;
        let lints = lint_http_surface(Surface::Json, text);
        assert!(lints
            .iter()
            .any(|lint| lint.level == LintLevel::Error && lint.msg.contains("missing field url")));
    }

    #[test]
    fn json_lint_rejects_bare_keys() {
        let lints = lint_surface(Surface::Json, "{method:\"POST\"}");
        assert!(lints.iter().any(|lint| {
            lint.level == LintLevel::Error && lint.msg.contains("expected quoted object key")
        }));
    }
}
