//! Protocol Buffers wire format — the applicative α=proto2-wire over the SAME `SyntaxTerm` every
//! other surface (JSON/BAML/TOON/POML) already uses, not a new value type. Unlike those, protobuf's
//! wire bytes aren't self-describing (a field's number carries no type), so encode/decode need a
//! schema alongside the term — parsed straight from the real `.proto` text (`ProtoSchema::parse`),
//! never hand-authored. Nested/embedded message fields (extremely common in real schemas — a
//! `SecurityContext` embeds a `Capabilities`, etc.) are the same recursion: the field's wire bytes
//! ARE another message's `encode`/`decode`, resolved by type name against a `ProtoRegistry`.
//!
//! Zero-dep, on purpose: protobuf's wire format is a plain binary framing scheme (a tag varint,
//! then a value framed by its wire type) — the same class of problem as HTTP/1.1 chunked-transfer
//! framing, not a cryptographic protocol. There is nothing here that needs a vetted external crate
//! the way TLS does; the varint codec below is the exact LEB128 `write_uvarint`/`read_uvarint` this
//! module's parent already carries for `Seed`'s own word format — reused, not reinvented.
//!
//! Verified byte-for-byte against real production output: `k8s.io/api`'s
//! `AWSElasticBlockStoreVolumeSource{VolumeID:"vol-123",FSType:"ext4",Partition:1,ReadOnly:true}`,
//! marshaled by the real (gogo-proto generated) Go `Marshal()`, is
//! `0a07766f6c2d31323312046578743418012001` — encoding the same value through this module produces
//! the identical bytes, both directions (see `tests::matches_real_k8s_wire_bytes`), and the same
//! holds one level of nesting deeper for `SecurityContext{Capabilities{...}}`
//! (`tests::matches_real_k8s_wire_bytes_nested_message`).

use super::syntax::{Atom, SyntaxTerm};
use super::{read_uvarint, write_uvarint};

/// A field's Go/proto kind — fixes the wire type (varint vs length-delimited) and how to read/write
/// the value. `Message` names another schema, resolved at encode/decode time via a `ProtoRegistry`
/// (a message type can't carry its own nested schema inline — real `.proto` files are mutually
/// recursive, e.g. `PodSpec` ↔ `Container` ↔ `Volume` ↔ …). `Map(key, value)` is real protobuf's
/// `map<K, V>` sugar — on the wire it's `repeated` an implicit two-field `{key=1, value=2}` entry
/// message (see `encode_map_field`/`decode_map_entry`), never a distinct wire type of its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtoKind {
    Int32,
    Int64,
    Bool,
    String,
    Bytes,
    Message(String),
    Map(Box<ProtoKind>, Box<ProtoKind>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtoField {
    pub number: u32,
    pub name: String,
    pub kind: ProtoKind,
    pub repeated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct ProtoSchema {
    pub fields: Vec<ProtoField>,
}

/// Message-name → schema, for resolving `ProtoKind::Message` fields. A flat list, not a
/// `HashMap` — a schema registry is small and built once per program, not a hot-path lookup table
/// (that's what `hashtrinity::Table` is for elsewhere in this crate).
#[derive(Clone, Debug, Default)]
pub struct ProtoRegistry {
    schemas: Vec<(String, ProtoSchema)>,
}

impl ProtoRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, name: impl Into<String>, schema: ProtoSchema) -> &mut Self {
        self.schemas.push((name.into(), schema));
        self
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ProtoSchema> {
        self.schemas.iter().find(|(n, _)| n == name).map(|(_, s)| s)
    }

    /// Parse and register every named message from real `.proto` source in one pass — the usual
    /// entry point when a message embeds others (`Capabilities`, `SELinuxOptions`, … all live in
    /// the SAME `generated.proto`).
    #[must_use]
    pub fn parse_messages(proto_src: &str, message_names: &[&str]) -> Self {
        let mut reg = Self::new();
        for name in message_names {
            if let Some(schema) = ProtoSchema::parse(proto_src, name) {
                reg.add(*name, schema);
            }
        }
        reg
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtoError {
    pub msg: String,
}

impl ProtoError {
    fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into() }
    }
}

impl ProtoSchema {
    fn field_by_number(&self, n: u32) -> Option<&ProtoField> {
        self.fields.iter().find(|f| f.number == n)
    }

    #[must_use]
    pub fn field_by_name(&self, name: &str) -> Option<&ProtoField> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// Find ONE `message Name { … }` block's inner text (braces excluded) within `text`, brace-depth
    /// matched so a nested `message`/`enum` inside doesn't end the search early.
    fn find_message_block<'a>(text: &'a str, name: &str) -> Option<&'a str> {
        let start_marker = format!("message {name} {{");
        let start = text.find(&start_marker)? + start_marker.len();
        let body = &text[start..];
        let mut depth = 1i32;
        let mut end = body.len();
        for (i, c) in body.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        Some(&body[..end])
    }

    /// Parse ONE `message Name { … }` block out of real `.proto` source text — the field list only
    /// (`optional`/`required`/`repeated` `type` `name` `= number;`), everything else (package,
    /// imports, options, comments, nested messages) skipped, not misparsed: this schema is exactly
    /// what the wire codec needs, nothing more. A `type` that isn't a recognised scalar keyword and
    /// doesn't name a nested `enum` declared in this SAME block is a `Message(type)` field,
    /// resolved later against a `ProtoRegistry`. A nested enum (extremely common in real schemas —
    /// `CheckPermissionResponse`'s own `Permissionship`, e.g.) is real protobuf's `Int32`: it's a
    /// plain varint on the wire, NOT a length-delimited embedded message — an earlier version
    /// treated every non-scalar type name as `Message`, so an enum field silently vanished on
    /// encode (`registry.get("Permissionship")` found nothing, and `encode_one`'s `Message` arm
    /// returns early on a missing schema) rather than actually being wrong output.
    ///
    /// `message_name` may be dot-qualified (`"GetProviderSchema.Response"`) to reach a NESTED
    /// message unambiguously — real schemas reuse plain names like `Response`/`Request` across many
    /// unrelated outer messages (tfplugin6.proto alone has 16 distinct `message Response { … }`
    /// blocks), so an unqualified lookup for one of those would silently grab whichever happens to
    /// appear FIRST in the file rather than the one actually meant. Each qualifying segment narrows
    /// the search text to that outer message's own block before searching for the next.
    #[must_use]
    pub fn parse(proto_src: &str, message_name: &str) -> Option<Self> {
        let mut scope = proto_src;
        let mut block = "";
        for seg in message_name.split('.') {
            block = Self::find_message_block(scope, seg)?;
            scope = block;
        }
        // An enum is real protobuf's `Int32` on the wire — a plain varint, never a length-delimited
        // embedded message — REGARDLESS of whether it's declared inside this message (`Schema`'s own
        // `NestedBlock.NestingMode`) or at file scope (`StringKind`, referenced by `Schema.Block`/
        // `Schema.Attribute` but declared outside `Schema` entirely): both are checked, since a type
        // name is either declared as a message OR an enum somewhere in the file, never guessable
        // from local context alone. Checking `proto_src` covers file-scope; checking `block` covers
        // a sibling nested enum in the SAME message that another field references by its bare name.
        let is_enum = |name: &str| {
            let marker = format!("enum {name} {{");
            block.contains(&marker) || proto_src.contains(&marker)
        };
        let resolve_scalar_or_message = |ty: &str| -> ProtoKind {
            match ty {
                "int32" | "sint32" | "uint32" | "sfixed32" | "fixed32" | "float" => ProtoKind::Int32,
                "int64" | "sint64" | "uint64" | "sfixed64" | "fixed64" | "double" => ProtoKind::Int64,
                "bool" => ProtoKind::Bool,
                "bytes" => ProtoKind::Bytes,
                "string" => ProtoKind::String,
                other if is_enum(other) => ProtoKind::Int32,
                other => ProtoKind::Message(other.to_string()),
            }
        };

        let mut fields = Vec::new();
        // A message's own field list must skip lines belonging to NESTED `message`/`enum` blocks
        // (`Schema` wraps `Block`/`Attribute`/`NestedBlock`; each has its own field numbering) —
        // without this, a nested message's field lines leak into the outer one's list, and a
        // number COLLISION (`Schema.block = 2` vs the nested `Block.attributes = 2`) makes
        // `field_by_number` return whichever happens to appear first in the raw text, not the
        // outer message's real field. `nested_depth` skips every line strictly inside such a
        // block (an enum's `NAME = number;` constants read exactly like a field declaration
        // syntactically, so enums must be skipped too, not just messages).
        let mut nested_depth: i32 = 0;
        for raw_line in block.lines() {
            let line = raw_line.split("//").next().unwrap_or(raw_line).trim();
            if nested_depth > 0 {
                nested_depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
                continue;
            }
            if line.starts_with("message ") || line.starts_with("enum ") {
                nested_depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
                continue;
            }
            if line.is_empty() || !line.ends_with(';') {
                continue;
            }
            let line = line.trim_end_matches(';').trim();
            let Some((decl, number_str)) = line.rsplit_once('=') else { continue };
            let Ok(number) = number_str.trim().parse::<u32>() else { continue };
            let decl = decl.trim();
            // `[optional|required|repeated] type name` — the label is optional in proto3 text too.
            let (repeated, rest) = if let Some(r) = decl.strip_prefix("repeated ") {
                (true, r.trim())
            } else if let Some(r) = decl.strip_prefix("optional ").or_else(|| decl.strip_prefix("required ")) {
                (false, r.trim())
            } else {
                (false, decl)
            };
            // `map<K, V> name` has its own internal comma/space, so it's parsed before the plain
            // whitespace-split path below (which would otherwise mis-tokenize it into 3+ pieces).
            if let Some(after_map) = rest.strip_prefix("map<") {
                let Some(close) = after_map.find('>') else { continue };
                let Some((key_ty, val_ty)) = after_map[..close].split_once(',') else { continue };
                let name = after_map[close + 1..].trim();
                if name.is_empty() {
                    continue;
                }
                let key_kind = resolve_scalar_or_message(key_ty.trim());
                let val_kind = resolve_scalar_or_message(val_ty.trim());
                fields.push(ProtoField {
                    number,
                    name: name.to_string(),
                    kind: ProtoKind::Map(Box::new(key_kind), Box::new(val_kind)),
                    repeated: false,
                });
                continue;
            }
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let [ty, name] = toks.as_slice() else { continue };
            let kind = resolve_scalar_or_message(ty);
            fields.push(ProtoField { number, name: (*name).to_string(), kind, repeated });
        }
        Some(Self { fields })
    }
}

fn wire_type(kind: &ProtoKind) -> u64 {
    match kind {
        ProtoKind::Int32 | ProtoKind::Int64 | ProtoKind::Bool => 0,
        ProtoKind::String | ProtoKind::Bytes | ProtoKind::Message(_) | ProtoKind::Map(_, _) => 2,
    }
}

/// The synthetic two-field `{key = 1, value = 2}` schema every map entry is wire-shaped as — real
/// protobuf's own `map<K, V>` desugaring, reused here so a map entry is encoded/decoded by the
/// SAME `encode`/`decode` recursion as any other embedded message, not a parallel code path.
fn map_entry_schema(key_kind: &ProtoKind, val_kind: &ProtoKind) -> ProtoSchema {
    ProtoSchema {
        fields: vec![
            ProtoField { number: 1, name: "key".to_string(), kind: key_kind.clone(), repeated: false },
            ProtoField { number: 2, name: "value".to_string(), kind: val_kind.clone(), repeated: false },
        ],
    }
}

/// A decoded map-entry key term, rendered to the string that indexes the outer `SyntaxTerm::Bu` —
/// real protobuf map keys are always a scalar (string/int32/int64/bool; never `Message`), so every
/// case here is a direct textual rendering, not a lossy approximation.
fn key_term_to_string(term: &SyntaxTerm) -> String {
    match term {
        SyntaxTerm::B(Atom::Str(s)) => s.clone(),
        SyntaxTerm::B(Atom::Num(n)) => n.clone(),
        SyntaxTerm::B(Atom::Bool(b)) => b.to_string(),
        _ => String::new(),
    }
}

/// The `Atom` a `Bu` map's own key string becomes when writing that key back out, per the map's
/// declared key kind — the inverse of `key_term_to_string`.
fn key_string_to_atom(kind: &ProtoKind, k: &str) -> Atom {
    match kind {
        ProtoKind::Bool => Atom::Bool(k == "true"),
        ProtoKind::Int32 | ProtoKind::Int64 => Atom::Num(k.to_string()),
        _ => Atom::Str(k.to_string()),
    }
}

/// Raw bytes → a lossless `String`, one `char` per byte (0..=255, all valid Unicode scalar
/// values) — NOT UTF-8 decoding. `ProtoKind::Bytes` fields (e.g. `DynamicValue.msgpack`,
/// arbitrary binary) are not valid UTF-8 in general, so `String::from_utf8_lossy` would corrupt
/// them (replacing invalid sequences with U+FFFD); this bijection round-trips every byte value
/// exactly, at the cost of no other surface being able to render it meaningfully. `pub` so a
/// consumer building a `Bytes`-kind field's `SyntaxTerm` value (e.g. a `DynamicValue.msgpack`
/// carrying real msgpack bytes) uses the SAME mapping `encode_one`/`decode` do, rather than a
/// second, possibly-mismatched implementation.
#[must_use]
pub fn bytes_to_str(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

/// The inverse of `bytes_to_str` — every char must be in the 0..=255 range for this to be a
/// faithful reconstruction, which holds for any string `bytes_to_str` produced.
#[must_use]
pub fn bytes_from_str(s: &str) -> Vec<u8> {
    s.chars().map(|c| c as u32 as u8).collect()
}

fn atom_str(a: &Atom) -> Option<&str> {
    match a {
        Atom::Str(s) => Some(s),
        _ => None,
    }
}

fn atom_i64(a: &Atom) -> Option<i64> {
    match a {
        Atom::Num(s) => s.parse().ok(),
        Atom::Bool(b) => Some(i64::from(*b)),
        _ => None,
    }
}

/// `SyntaxTerm::Bu` (field name → value) → the wire bytes, per `schema`, resolving any nested
/// `Message` fields against `registry`. Fields absent from the term, or whose value is `Nb`, are
/// omitted — proto2 optional-field semantics.
#[must_use]
pub fn encode(term: &SyntaxTerm, schema: &ProtoSchema, registry: &ProtoRegistry) -> Vec<u8> {
    let SyntaxTerm::Bu(entries) = term else { return Vec::new() };
    let mut out = Vec::new();
    // proto field order on the wire is conventionally ascending by number (gogo-proto's
    // `MarshalToSizedBuffer` writes descending internally but the buffer is filled backwards, so
    // the DECODED wire order is ascending) — walk the SCHEMA, not the term's own field order, so
    // wire output matches production regardless of what order the term's map iterates in.
    let mut ordered: Vec<&ProtoField> = schema.fields.iter().collect();
    ordered.sort_by_key(|f| f.number);
    for field in ordered {
        let Some((_, value)) = entries.iter().find(|(k, _)| k == &field.name) else { continue };
        encode_field(&mut out, field, value, registry);
    }
    out
}

fn encode_field(out: &mut Vec<u8>, field: &ProtoField, value: &SyntaxTerm, registry: &ProtoRegistry) {
    if let ProtoKind::Map(key_kind, val_kind) = &field.kind {
        let SyntaxTerm::Bu(map_entries) = value else { return };
        let entry_schema = map_entry_schema(key_kind, val_kind);
        let tag = (u64::from(field.number) << 3) | 2; // Map is always length-delimited, see `wire_type`
        for (k, v) in map_entries {
            let key_term = SyntaxTerm::B(key_string_to_atom(key_kind, k));
            let entry_term = SyntaxTerm::Bu(vec![("key".to_string(), key_term), ("value".to_string(), v.clone())]);
            let entry_bytes = encode(&entry_term, &entry_schema, registry);
            write_uvarint(out, tag);
            write_uvarint(out, entry_bytes.len() as u64);
            out.extend_from_slice(&entry_bytes);
        }
        return;
    }
    if field.repeated {
        let SyntaxTerm::Fourth(items) = value else { return };
        for item in items {
            encode_one(out, field, item, registry);
        }
        return;
    }
    encode_one(out, field, value, registry);
}

fn encode_one(out: &mut Vec<u8>, field: &ProtoField, value: &SyntaxTerm, registry: &ProtoRegistry) {
    let tag = (u64::from(field.number) << 3) | wire_type(&field.kind);
    match &field.kind {
        ProtoKind::Bool | ProtoKind::Int32 | ProtoKind::Int64 => {
            let SyntaxTerm::B(atom) = value else { return };
            let Some(v) = atom_i64(atom) else { return };
            write_uvarint(out, tag);
            write_uvarint(out, v as u64); // plain (non-zigzag) varint — matches proto2 int32/int64/bool
        }
        ProtoKind::String => {
            let SyntaxTerm::B(atom) = value else { return };
            let Some(s) = atom_str(atom) else { return };
            write_uvarint(out, tag);
            write_uvarint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        ProtoKind::Bytes => {
            let SyntaxTerm::B(atom) = value else { return };
            let Some(s) = atom_str(atom) else { return };
            let raw = bytes_from_str(s);
            write_uvarint(out, tag);
            write_uvarint(out, raw.len() as u64);
            out.extend_from_slice(&raw);
        }
        ProtoKind::Message(type_name) => {
            let Some(nested_schema) = registry.get(type_name) else { return };
            let nested_bytes = encode(value, nested_schema, registry);
            write_uvarint(out, tag);
            write_uvarint(out, nested_bytes.len() as u64);
            out.extend_from_slice(&nested_bytes);
        }
        ProtoKind::Map(_, _) => {} // handled in `encode_field` before reaching here — a map needs zero-or-more entries, not one
    }
}

/// The wire bytes → `SyntaxTerm::Bu`, per `schema`, resolving any nested `Message` fields against
/// `registry`. An unknown field number (not in `schema`) is skipped by its wire type, matching real
/// protobuf's forward-compatibility rule — never an error.
pub fn decode(bytes: &[u8], schema: &ProtoSchema, registry: &ProtoRegistry) -> Result<SyntaxTerm, ProtoError> {
    let mut pos = 0usize;
    let mut fields: Vec<(String, SyntaxTerm)> = Vec::new();
    while pos < bytes.len() {
        let tag = read_uvarint(bytes, &mut pos);
        let field_number = (tag >> 3) as u32;
        let wt = tag & 0x7;
        let known = schema.field_by_number(field_number);
        match wt {
            0 => {
                let v = read_uvarint(bytes, &mut pos);
                if let Some(f) = known {
                    push_scalar(&mut fields, f, v);
                }
            }
            2 => {
                let len = read_uvarint(bytes, &mut pos) as usize;
                let slice = bytes
                    .get(pos..pos + len)
                    .ok_or_else(|| ProtoError::new("truncated length-delimited field"))?;
                pos += len;
                if let Some(f) = known {
                    match &f.kind {
                        ProtoKind::Message(type_name) => {
                            let nested_schema = registry
                                .get(type_name)
                                .ok_or_else(|| ProtoError::new(format!("unknown message type {type_name}")))?;
                            let nested = decode(slice, nested_schema, registry)?;
                            push_value(&mut fields, f, nested);
                        }
                        ProtoKind::Map(key_kind, val_kind) => {
                            let entry_schema = map_entry_schema(key_kind, val_kind);
                            let entry = decode(slice, &entry_schema, registry)?;
                            let SyntaxTerm::Bu(entry_fields) = entry else {
                                return Err(ProtoError::new("map entry did not decode to a {key,value} pair"));
                            };
                            let key = entry_fields
                                .iter()
                                .find(|(k, _)| k == "key")
                                .map_or_else(String::new, |(_, v)| key_term_to_string(v));
                            let val =
                                entry_fields.iter().find(|(k, _)| k == "value").map_or(SyntaxTerm::Nb, |(_, v)| v.clone());
                            push_map_entry(&mut fields, f, key, val);
                        }
                        ProtoKind::Bytes => {
                            push_value(&mut fields, f, SyntaxTerm::B(Atom::Str(bytes_to_str(slice))));
                        }
                        _ => {
                            let s = String::from_utf8_lossy(slice).into_owned();
                            push_value(&mut fields, f, SyntaxTerm::B(Atom::Str(s)));
                        }
                    }
                }
            }
            1 => pos += 8, // 64-bit fixed — not modelled by `ProtoKind` yet, skipped per the forward-compat rule
            5 => pos += 4, // 32-bit fixed — same
            _ => return Err(ProtoError::new(format!("unknown wire type {wt}"))),
        }
    }
    Ok(SyntaxTerm::Bu(fields))
}

fn push_scalar(fields: &mut Vec<(String, SyntaxTerm)>, f: &ProtoField, v: u64) {
    let term = match f.kind {
        ProtoKind::Bool => SyntaxTerm::B(Atom::Bool(v != 0)),
        _ => SyntaxTerm::B(Atom::Num((v as i64).to_string())),
    };
    push_value(fields, f, term);
}

fn push_value(fields: &mut Vec<(String, SyntaxTerm)>, f: &ProtoField, term: SyntaxTerm) {
    if !f.repeated {
        fields.push((f.name.clone(), term));
        return;
    }
    if let Some((_, SyntaxTerm::Fourth(items))) = fields.iter_mut().find(|(k, _)| k == &f.name) {
        items.push(term);
    } else {
        fields.push((f.name.clone(), SyntaxTerm::Fourth(vec![term])));
    }
}

/// Merge one decoded `(key, value)` map entry into `f.name`'s `SyntaxTerm::Bu` — real protobuf
/// map semantics: entries for the SAME field number accumulate into one map, and a repeated key
/// (legal on the wire, if unusual) is last-one-wins, not appended twice.
fn push_map_entry(fields: &mut Vec<(String, SyntaxTerm)>, f: &ProtoField, key: String, val: SyntaxTerm) {
    if let Some((_, SyntaxTerm::Bu(map_entries))) = fields.iter_mut().find(|(k, _)| k == &f.name) {
        if let Some(existing) = map_entries.iter_mut().find(|(k, _)| *k == key) {
            existing.1 = val;
        } else {
            map_entries.push((key, val));
        }
    } else {
        fields.push((f.name.clone(), SyntaxTerm::Bu(vec![(key, val)])));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REAL_PROTO: &str = r#"
message AWSElasticBlockStoreVolumeSource {
  optional string volumeID = 1;
  optional string fsType = 2;
  optional int32 partition = 3;
  optional bool readOnly = 4;
}

message Capabilities {
  repeated string add = 1;
  repeated string drop = 2;
}

message SecurityContext {
  optional Capabilities capabilities = 1;
  optional bool privileged = 2;
}
"#;

    fn real_value() -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            ("volumeID".into(), SyntaxTerm::B(Atom::Str("vol-123".into()))),
            ("fsType".into(), SyntaxTerm::B(Atom::Str("ext4".into()))),
            ("partition".into(), SyntaxTerm::B(Atom::Num("1".into()))),
            ("readOnly".into(), SyntaxTerm::B(Atom::Bool(true))),
        ])
    }

    /// The real, measured wire bytes from `k8s.io/api`'s actual (gogo-proto generated) Go
    /// `Marshal()` on this exact value — captured live against `go test`, not invented.
    const REAL_K8S_WIRE_HEX: &str = "0a07766f6c2d31323312046578743418012001";

    fn from_hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    fn hex_of(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn schema_parses_the_real_proto_field_list() {
        let schema = ProtoSchema::parse(REAL_PROTO, "AWSElasticBlockStoreVolumeSource").expect("schema parses");
        assert_eq!(schema.fields.len(), 4);
        assert_eq!(schema.field_by_name("volumeID").unwrap().number, 1);
        assert_eq!(schema.field_by_name("partition").unwrap().kind, ProtoKind::Int32);
        assert_eq!(schema.field_by_name("readOnly").unwrap().kind, ProtoKind::Bool);
    }

    #[test]
    fn matches_real_k8s_wire_bytes() {
        let schema = ProtoSchema::parse(REAL_PROTO, "AWSElasticBlockStoreVolumeSource").expect("schema parses");
        let registry = ProtoRegistry::new();
        let encoded = encode(&real_value(), &schema, &registry);
        assert_eq!(hex_of(&encoded), REAL_K8S_WIRE_HEX, "must match real Go Marshal() output exactly");

        let decoded = decode(&from_hex(REAL_K8S_WIRE_HEX), &schema, &registry).expect("decode succeeds");
        assert_eq!(decoded, real_value(), "must reconstruct the identical value from real Go's bytes");
    }

    #[test]
    fn nested_message_field_detected_by_schema() {
        let schema = ProtoSchema::parse(REAL_PROTO, "SecurityContext").expect("schema parses");
        assert_eq!(
            schema.field_by_name("capabilities").unwrap().kind,
            ProtoKind::Message("Capabilities".to_string())
        );
    }

    /// Real, measured: `k8s.io/api`'s `SecurityContext{Capabilities:&Capabilities{Add:["NET_ADMIN"]},
    /// Privileged:true}`, marshaled by the real Go `Marshal()`, captured live against `go test` —
    /// `0a0b0a094e45545f41444d494e1001` — and reconstructed exactly by decode.
    #[test]
    fn matches_real_k8s_wire_bytes_nested_message() {
        const REAL_NESTED_WIRE_HEX: &str = "0a0b0a094e45545f41444d494e1001";
        let registry = ProtoRegistry::parse_messages(REAL_PROTO, &["Capabilities", "SecurityContext"]);
        let sc_schema = registry.get("SecurityContext").unwrap();

        let value = SyntaxTerm::Bu(vec![
            (
                "capabilities".into(),
                SyntaxTerm::Bu(vec![("add".into(), SyntaxTerm::Fourth(vec![SyntaxTerm::B(Atom::Str("NET_ADMIN".into()))]))]),
            ),
            ("privileged".into(), SyntaxTerm::B(Atom::Bool(true))),
        ]);

        let encoded = encode(&value, sc_schema, &registry);
        assert_eq!(hex_of(&encoded), REAL_NESTED_WIRE_HEX, "must match real Go Marshal() output exactly");

        let decoded = decode(&from_hex(REAL_NESTED_WIRE_HEX), sc_schema, &registry).unwrap();
        assert_eq!(decoded, value, "must reconstruct the identical nested value from real Go's bytes");
    }

    /// Real, measured: `google.golang.org/protobuf/encoding/protowire`'s own `AppendTag`/
    /// `AppendString`/`AppendVarint`/`AppendBytes` — the same primitives protoc-gen-go's generated
    /// `Marshal()` calls into — building a `map<string, int32>` field 5 = `{"a":1, "b":2}`:
    /// `2a050a016110012a050a01621002` (a tiny Go program run live this session, not invented). Each
    /// entry is the implicit `{key=1 string, value=2 int32}` message the protobuf spec desugars
    /// `map<K,V>` into, framed as its own repeated occurrence of field 5.
    #[test]
    fn matches_real_go_protowire_map_bytes() {
        const REAL_MAP_WIRE_HEX: &str = "2a050a016110012a050a01621002";
        let schema = ProtoSchema {
            fields: vec![ProtoField {
                number: 5,
                name: "counts".to_string(),
                kind: ProtoKind::Map(Box::new(ProtoKind::String), Box::new(ProtoKind::Int32)),
                repeated: false,
            }],
        };
        let registry = ProtoRegistry::new();
        let value = SyntaxTerm::Bu(vec![(
            "counts".to_string(),
            SyntaxTerm::Bu(vec![
                ("a".to_string(), SyntaxTerm::B(Atom::Num("1".to_string()))),
                ("b".to_string(), SyntaxTerm::B(Atom::Num("2".to_string()))),
            ]),
        )]);

        let encoded = encode(&value, &schema, &registry);
        assert_eq!(hex_of(&encoded), REAL_MAP_WIRE_HEX, "must match real Go protowire output exactly");

        let decoded = decode(&from_hex(REAL_MAP_WIRE_HEX), &schema, &registry).expect("decode succeeds");
        assert_eq!(decoded, value, "must reconstruct the identical map from real Go's bytes");
    }

    /// A map whose value is a `Message`, not a scalar — `map<string, Schema>`, exactly
    /// `tfplugin6.GetProviderSchema.Response.resource_schemas`'s own shape, the concrete need this
    /// extension exists for. Round-trip only (no external capture for this one — the point is
    /// confirming `ProtoKind::Message` inside a map entry recurses through the SAME registry
    /// lookup a top-level `Message` field already uses, not a parallel path).
    #[test]
    fn map_with_message_values_round_trips() {
        const SCHEMA_SRC: &str = r#"
message Attr {
  string type = 1;
}
message Response {
  map<string, Attr> resource_schemas = 2;
}
"#;
        let registry = ProtoRegistry::parse_messages(SCHEMA_SRC, &["Attr", "Response"]);
        let schema = registry.get("Response").unwrap();
        assert_eq!(
            schema.field_by_name("resource_schemas").unwrap().kind,
            ProtoKind::Map(Box::new(ProtoKind::String), Box::new(ProtoKind::Message("Attr".to_string())))
        );

        let value = SyntaxTerm::Bu(vec![(
            "resource_schemas".to_string(),
            SyntaxTerm::Bu(vec![
                ("null_resource".to_string(), SyntaxTerm::Bu(vec![("type".to_string(), SyntaxTerm::B(Atom::Str("object".to_string())))])),
                ("null_data".to_string(), SyntaxTerm::Bu(vec![("type".to_string(), SyntaxTerm::B(Atom::Str("string".to_string())))])),
            ]),
        )]);

        let encoded = encode(&value, schema, &registry);
        let decoded = decode(&encoded, schema, &registry).expect("decode succeeds");
        assert_eq!(decoded, value, "message-valued map entries must round-trip through the registry recursion");
    }

    /// `bytes` fields used to be decoded with `String::from_utf8_lossy`, same as `string` fields
    /// — silently CORRUPTING any bytes value that isn't valid UTF-8 (replacing invalid sequences
    /// with U+FFFD, `\u{FFFD}`). This is not hypothetical: `tfplugin6.DynamicValue.msgpack` is
    /// exactly a `bytes` field carrying genuinely non-UTF-8 binary — e.g. Terraform's own
    /// "unknown value" marker is the 3 raw bytes `0xd4 0x00 0x00`, and `0xd4` alone is an invalid
    /// UTF-8 continuation byte. Confirms the fix: every byte value 0..=255 round-trips exactly.
    #[test]
    fn bytes_field_round_trips_genuinely_non_utf8_binary() {
        const SCHEMA_SRC: &str = r#"
message DynamicValue {
    bytes msgpack = 1;
}
"#;
        let schema = ProtoSchema::parse(SCHEMA_SRC, "DynamicValue").expect("schema parses");
        let registry = ProtoRegistry::new();

        // Every byte 0..=255 in one blob, including Terraform's real "unknown" marker bytes.
        let raw: Vec<u8> = (0u8..=255).collect();
        let value = SyntaxTerm::Bu(vec![("msgpack".to_string(), SyntaxTerm::B(Atom::Str(bytes_to_str(&raw))))]);

        let encoded = encode(&value, &schema, &registry);
        // The wire bytes must contain the RAW bytes, not a UTF-8/lossy re-encoding of them.
        assert!(encoded.windows(raw.len()).any(|w| w == raw.as_slice()), "wire bytes must contain the exact raw byte sequence");

        let decoded = decode(&encoded, &schema, &registry).expect("decode succeeds");
        let SyntaxTerm::Bu(fields) = &decoded else { panic!("expected Bu") };
        let SyntaxTerm::B(Atom::Str(s)) = &fields[0].1 else { panic!("expected a string atom") };
        assert_eq!(bytes_from_str(s), raw, "every byte 0..=255 must round-trip exactly, no lossy substitution");
    }

    /// `map<string, X>` was previously silently DROPPED by the parser (its `map<string,` /
    /// `X>` / `name` tokens didn't match the plain `[type, name]` destructure) — confirms the
    /// field now actually appears in the parsed schema at all, the regression this whole
    /// extension exists to fix.
    #[test]
    fn map_field_no_longer_silently_dropped_by_parser() {
        const SCHEMA_SRC: &str = r#"
message GetProviderSchemaResponse {
  map<string, Schema> resource_schemas = 2;
  map<string, Schema> data_source_schemas = 3;
}
"#;
        let schema = ProtoSchema::parse(SCHEMA_SRC, "GetProviderSchemaResponse").expect("schema parses");
        assert_eq!(schema.fields.len(), 2, "both map fields must be present, not silently skipped");
        assert_eq!(schema.field_by_name("resource_schemas").unwrap().number, 2);
        assert_eq!(
            schema.field_by_name("data_source_schemas").unwrap().kind,
            ProtoKind::Map(Box::new(ProtoKind::String), Box::new(ProtoKind::Message("Schema".to_string())))
        );
    }

    /// The real ambiguity `ProtoSchema::parse` used to fall into: this excerpt is the ACTUAL text
    /// of two adjacent messages from the real `tfplugin6.5.proto` (vendored this session from
    /// `hashicorp/terraform`'s own published protocol file) — `GetProviderSchema` and
    /// `ValidateProviderConfig` each declare their OWN nested `message Response { … }` with
    /// completely different fields (the real file has 16 such `Response` messages total). An
    /// unqualified `ProtoSchema::parse(src, "Response")` would silently grab whichever comes FIRST
    /// in the file — this confirms the dot-qualified form reaches the SPECIFIC one meant, in both
    /// directions.
    #[test]
    fn dot_qualified_name_resolves_the_correct_nested_response_not_the_first_one_in_the_file() {
        const REAL_TFPLUGIN6_EXCERPT: &str = r#"
message GetProviderSchema {
    message Request {
    }
    message Response {
        Schema provider = 1;
        map<string, Schema> resource_schemas = 2;
        map<string, Schema> data_source_schemas = 3;
        map<string, Function> functions = 7;
        repeated Diagnostic diagnostics = 4;
        Schema provider_meta = 5;
        ServerCapabilities server_capabilities = 6;
    }
}

message ValidateProviderConfig {
    message Request {
        DynamicValue config = 1;
    }
    message Response {
        repeated Diagnostic diagnostics = 2;
    }
}
"#;
        let gps_response = ProtoSchema::parse(REAL_TFPLUGIN6_EXCERPT, "GetProviderSchema.Response")
            .expect("GetProviderSchema.Response must resolve");
        assert_eq!(gps_response.fields.len(), 7, "GetProviderSchema.Response has 7 fields, not ValidateProviderConfig.Response's 1");
        assert_eq!(
            gps_response.field_by_name("resource_schemas").unwrap().kind,
            ProtoKind::Map(Box::new(ProtoKind::String), Box::new(ProtoKind::Message("Schema".to_string())))
        );

        let vpc_response = ProtoSchema::parse(REAL_TFPLUGIN6_EXCERPT, "ValidateProviderConfig.Response")
            .expect("ValidateProviderConfig.Response must resolve");
        assert_eq!(vpc_response.fields.len(), 1, "the OTHER Response must not be confused with GetProviderSchema's");
        assert_eq!(vpc_response.field_by_name("diagnostics").unwrap().number, 2);
    }

    /// A REAL bug this session, found live via `galvanize-tfplugin6` decoding a real provider's
    /// schema into garbage: parsing an OUTER message that itself wraps NESTED messages used to
    /// leak the nested messages' own field lines into the outer one's field list — with no
    /// per-block scoping, `block.lines()` saw every `type name = number;`-shaped line in the
    /// ENTIRE nested hierarchy, not just the outer message's own top-level fields. This is
    /// catastrophic exactly when field NUMBERS collide across nesting levels — which the real
    /// `tfplugin6.proto`/`tfplugin5.proto` `Schema` message does: `Schema.block = 2` collides
    /// with the nested `Schema.Block.attributes = 2`, so `field_by_number(2)` returned whichever
    /// happened to appear FIRST in the raw text (the nested one, since nested messages are
    /// declared before the outer message's own fields in this real file) — decoding a real
    /// provider's `Schema` value then recursed using the WRONG type (`Message("Attribute")`
    /// instead of `Message("Block")`), corrupting every attribute into raw sub-message bytes
    /// under a spurious `type` key. This excerpt is `Schema`'s REAL shape (trimmed).
    #[test]
    fn parsing_a_message_does_not_leak_nested_messages_own_fields() {
        const REAL_SCHEMA_EXCERPT: &str = r#"
message Schema {
    message Block {
        int64 version = 1;
        repeated Attribute attributes = 2;
        repeated NestedBlock block_types = 3;
    }

    message Attribute {
        string name = 1;
        bytes type = 2;
        string description = 3;
        bool required = 4;
    }

    message NestedBlock {
        enum NestingMode {
            INVALID = 0;
            SINGLE = 1;
            LIST = 2;
        }
        string type_name = 1;
        Block block = 2;
        NestingMode nesting = 3;
    }

    int64 version = 1;
    Block block = 2;
}
"#;
        let schema = ProtoSchema::parse(REAL_SCHEMA_EXCERPT, "Schema").expect("Schema must resolve");
        assert_eq!(schema.fields.len(), 2, "Schema has exactly 2 fields of its OWN — version and block, not the nested messages' fields too");
        assert_eq!(schema.field_by_name("version").unwrap().kind, ProtoKind::Int64);
        assert_eq!(
            schema.field_by_name("block").unwrap().kind,
            ProtoKind::Message("Block".to_string()),
            "field 2 must be Schema's own `block` (a Block message), not the nested Block's own field 2 (`attributes`, an Attribute list)"
        );

        // The nested messages, parsed via their qualified paths, must each have ONLY their own
        // fields — not contaminated by their SIBLING nested messages either.
        let block = ProtoSchema::parse(REAL_SCHEMA_EXCERPT, "Schema.Block").expect("Schema.Block must resolve");
        assert_eq!(block.fields.len(), 3);
        assert_eq!(block.field_by_name("attributes").unwrap().kind, ProtoKind::Message("Attribute".to_string()));

        let nested_block = ProtoSchema::parse(REAL_SCHEMA_EXCERPT, "Schema.NestedBlock").expect("Schema.NestedBlock must resolve");
        assert_eq!(nested_block.fields.len(), 3, "NestedBlock's own 3 fields, not its sibling enum's 3 constants too");
        assert_eq!(
            nested_block.field_by_name("nesting").unwrap().kind,
            ProtoKind::Int32,
            "NestingMode is a nested enum (a varint), not accidentally treated as a message"
        );
    }
}
