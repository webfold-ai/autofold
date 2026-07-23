//! MessagePack — the applicative α=msgpack over the SAME `SyntaxTerm` every other surface
//! (JSON/BAML/TOON/POML/proto) already uses. Unlike `proto`, msgpack is self-describing (every
//! value carries its own type tag on the wire), so `decode` needs no schema — the schema-guided
//! step lives one layer up, in whatever assigns meaning to a decoded `Bu`/`Fourth` shape (e.g.
//! `galvanize-tfplugin6`'s cty attribute types).
//!
//! This is the wire format real Terraform/OpenTofu core and providers actually exchange resource
//! values in (`tfplugin6.DynamicValue.msgpack`) — confirmed by reading
//! `terraform-plugin-go`'s own `tftypes/value_msgpack.go` live this session (`NewDynamicValue`
//! calls `Value.MarshalMsgPack`, not JSON). One extra state beyond the other surfaces:
//! `SyntaxTerm::Unknown` ("known to exist, not yet known what it is" — a Computed attribute
//! during planning) is encoded as msgpack's ext type (`0xd4 0x00 0x00`, Terraform's own choice —
//! msgpack itself has no such primitive), and ANY ext byte on decode is read back as `Unknown`,
//! matching go-cty's own conservative rule ("assume all extensions are unknown values").
//!
//! Numbers keep `Atom::Num`'s existing decimal-string representation losslessly: encode picks
//! the narrowest exact form (int64, else float64, else the decimal string itself — matching
//! `marshalMsgPackNumber`'s own fallback order), decode renders whatever numeric wire type it
//! finds back to that same decimal string. Object-shaped `Bu` values are written with keys
//! sorted (matching `marshalMsgPackObject`'s convention for determinism); decode preserves
//! whatever order the wire has, which msgpack maps make legal either way.

use super::syntax::{Atom, SyntaxError, SyntaxTerm};

fn put_u8(out: &mut Vec<u8>, code: u8, b: u8) {
    out.push(code);
    out.push(b);
}

fn put_be16(out: &mut Vec<u8>, code: u8, v: u16) {
    out.push(code);
    out.extend_from_slice(&v.to_be_bytes());
}

fn put_be32(out: &mut Vec<u8>, code: u8, v: u32) {
    out.push(code);
    out.extend_from_slice(&v.to_be_bytes());
}

fn put_be64(out: &mut Vec<u8>, code: u8, v: u64) {
    out.push(code);
    out.extend_from_slice(&v.to_be_bytes());
}

fn encode_len(out: &mut Vec<u8>, len: usize, fix_base: u8, fix_max: usize, code8: Option<u8>, code16: u8, code32: u8) {
    if len <= fix_max {
        out.push(fix_base | len as u8);
    } else if let (Some(c8), true) = (code8, len <= u8::MAX as usize) {
        put_u8(out, c8, len as u8);
    } else if len <= u16::MAX as usize {
        put_be16(out, code16, len as u16);
    } else {
        put_be32(out, code32, len as u32);
    }
}

fn encode_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    encode_len(out, bytes.len(), 0xa0, 0x1f, Some(0xd9), 0xda, 0xdb);
    out.extend_from_slice(bytes);
}

fn encode_int(out: &mut Vec<u8>, v: i64) {
    if (0..=127).contains(&v) {
        out.push(v as u8);
    } else if (-32..0).contains(&v) {
        out.push((v as i8) as u8);
    } else if let Ok(v8) = i8::try_from(v) {
        out.push(0xd0);
        out.push(v8 as u8);
    } else if let Ok(v16) = i16::try_from(v) {
        put_be16(out, 0xd1, v16 as u16);
    } else if let Ok(v32) = i32::try_from(v) {
        put_be32(out, 0xd2, v32 as u32);
    } else {
        put_be64(out, 0xd3, v as u64);
    }
}

/// `Atom::Num`'s decimal string → the narrowest exact msgpack wire form, matching
/// `marshalMsgPackNumber`'s own fallback order: exact int64, else exact float64, else the
/// decimal string itself (arbitrary-precision numbers cty represents but msgpack's native
/// numeric types cannot).
fn encode_num(out: &mut Vec<u8>, s: &str) {
    if let Ok(i) = s.parse::<i64>() {
        encode_int(out, i);
        return;
    }
    if let Ok(f) = s.parse::<f64>() {
        if f.to_string() == s || format!("{f}") == s {
            put_be64(out, 0xcb, f.to_bits());
            return;
        }
    }
    encode_str(out, s);
}

fn encode_into(term: &SyntaxTerm, out: &mut Vec<u8>) {
    match term {
        SyntaxTerm::Nb => out.push(0xc0),
        SyntaxTerm::Unknown => out.extend_from_slice(&[0xd4, 0x00, 0x00]),
        SyntaxTerm::B(Atom::Bool(b)) => out.push(if *b { 0xc3 } else { 0xc2 }),
        SyntaxTerm::B(Atom::Num(s)) => encode_num(out, s),
        SyntaxTerm::B(Atom::Str(s)) => encode_str(out, s),
        SyntaxTerm::Fourth(items) => {
            encode_len(out, items.len(), 0x90, 0x0f, None, 0xdc, 0xdd);
            for item in items {
                encode_into(item, out);
            }
        }
        SyntaxTerm::Bu(fields) => {
            let mut sorted: Vec<&(String, SyntaxTerm)> = fields.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            encode_len(out, sorted.len(), 0x80, 0x0f, None, 0xde, 0xdf);
            for (k, v) in sorted {
                encode_str(out, k);
                encode_into(v, out);
            }
        }
    }
}

/// `SyntaxTerm` → msgpack bytes — the wire form real Terraform core/providers exchange as
/// `DynamicValue.msgpack`.
#[must_use]
pub fn encode(term: &SyntaxTerm) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(term, &mut out);
    out
}

fn take<'a>(bytes: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], SyntaxError> {
    let slice = bytes.get(*pos..*pos + n).ok_or_else(|| SyntaxError::new("truncated msgpack"))?;
    *pos += n;
    Ok(slice)
}

fn take_byte(bytes: &[u8], pos: &mut usize) -> Result<u8, SyntaxError> {
    let b = *bytes.get(*pos).ok_or_else(|| SyntaxError::new("truncated msgpack"))?;
    *pos += 1;
    Ok(b)
}

fn decode_len(bytes: &[u8], pos: &mut usize, code: u8, fix_base: u8, fix_mask: u8, code8: Option<u8>, code16: u8, code32: u8) -> Result<usize, SyntaxError> {
    if code & !fix_mask == fix_base {
        return Ok((code & fix_mask) as usize);
    }
    if Some(code) == code8 {
        return Ok(take_byte(bytes, pos)? as usize);
    }
    if code == code16 {
        return Ok(u16::from_be_bytes(take(bytes, pos, 2)?.try_into().unwrap()) as usize);
    }
    if code == code32 {
        return Ok(u32::from_be_bytes(take(bytes, pos, 4)?.try_into().unwrap()) as usize);
    }
    Err(SyntaxError::new(format!("bad msgpack length code {code:#x}")))
}

fn decode_str(bytes: &[u8], pos: &mut usize, code: u8) -> Result<String, SyntaxError> {
    let len = decode_len(bytes, pos, code, 0xa0, 0x1f, Some(0xd9), 0xda, 0xdb)?;
    let raw = take(bytes, pos, len)?;
    Ok(String::from_utf8_lossy(raw).into_owned())
}

/// msgpack bytes → `SyntaxTerm`, self-describing (no schema needed — every msgpack value carries
/// its own type tag). Any ext-type byte decodes to `Unknown`, matching go-cty's own rule of
/// treating every extension as an unknown value, not just Terraform's specific `0xd4 00 00`.
pub fn decode(bytes: &[u8]) -> Result<SyntaxTerm, SyntaxError> {
    let mut pos = 0usize;
    let term = decode_at(bytes, &mut pos)?;
    Ok(term)
}

fn decode_at(bytes: &[u8], pos: &mut usize) -> Result<SyntaxTerm, SyntaxError> {
    let code = take_byte(bytes, pos)?;
    match code {
        0xc0 => Ok(SyntaxTerm::Nb),
        0xc2 => Ok(SyntaxTerm::B(Atom::Bool(false))),
        0xc3 => Ok(SyntaxTerm::B(Atom::Bool(true))),
        // fixint (positive 0x00..=0x7f, negative 0xe0..=0xff)
        0x00..=0x7f => Ok(SyntaxTerm::B(Atom::Num((code as i64).to_string()))),
        0xe0..=0xff => Ok(SyntaxTerm::B(Atom::Num((code as i8 as i64).to_string()))),
        0xd0 => Ok(SyntaxTerm::B(Atom::Num((take_byte(bytes, pos)? as i8 as i64).to_string()))),
        0xd1 => Ok(SyntaxTerm::B(Atom::Num(
            (i16::from_be_bytes(take(bytes, pos, 2)?.try_into().unwrap()) as i64).to_string(),
        ))),
        0xd2 => Ok(SyntaxTerm::B(Atom::Num(
            (i32::from_be_bytes(take(bytes, pos, 4)?.try_into().unwrap()) as i64).to_string(),
        ))),
        0xd3 => Ok(SyntaxTerm::B(Atom::Num(
            i64::from_be_bytes(take(bytes, pos, 8)?.try_into().unwrap()).to_string(),
        ))),
        0xcc => Ok(SyntaxTerm::B(Atom::Num((take_byte(bytes, pos)? as i64).to_string()))),
        0xcd => Ok(SyntaxTerm::B(Atom::Num(
            (u16::from_be_bytes(take(bytes, pos, 2)?.try_into().unwrap()) as i64).to_string(),
        ))),
        0xce => Ok(SyntaxTerm::B(Atom::Num(
            (u32::from_be_bytes(take(bytes, pos, 4)?.try_into().unwrap()) as i64).to_string(),
        ))),
        0xcf => Ok(SyntaxTerm::B(Atom::Num(
            u64::from_be_bytes(take(bytes, pos, 8)?.try_into().unwrap()).to_string(),
        ))),
        0xca => {
            let f = f32::from_be_bytes(take(bytes, pos, 4)?.try_into().unwrap());
            Ok(SyntaxTerm::B(Atom::Num(f.to_string())))
        }
        0xcb => {
            let f = f64::from_be_bytes(take(bytes, pos, 8)?.try_into().unwrap());
            Ok(SyntaxTerm::B(Atom::Num(f.to_string())))
        }
        // fixstr / str8 / str16 / str32
        0xa0..=0xbf | 0xd9 | 0xda | 0xdb => Ok(SyntaxTerm::B(Atom::Str(decode_str(bytes, pos, code)?))),
        // bin8/16/32 — treated as a string (raw bytes; cty attribute values that are `bytes`,
        // e.g. Schema.Attribute.type's own cty-type spec, are read as UTF-8 by their consumer)
        0xc4 => {
            let len = take_byte(bytes, pos)? as usize;
            Ok(SyntaxTerm::B(Atom::Str(String::from_utf8_lossy(take(bytes, pos, len)?).into_owned())))
        }
        0xc5 => {
            let len = u16::from_be_bytes(take(bytes, pos, 2)?.try_into().unwrap()) as usize;
            Ok(SyntaxTerm::B(Atom::Str(String::from_utf8_lossy(take(bytes, pos, len)?).into_owned())))
        }
        0xc6 => {
            let len = u32::from_be_bytes(take(bytes, pos, 4)?.try_into().unwrap()) as usize;
            Ok(SyntaxTerm::B(Atom::Str(String::from_utf8_lossy(take(bytes, pos, len)?).into_owned())))
        }
        // fixarray / array16 / array32
        0x90..=0x9f | 0xdc | 0xdd => {
            let len = decode_len(bytes, pos, code, 0x90, 0x0f, None, 0xdc, 0xdd)?;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(decode_at(bytes, pos)?);
            }
            Ok(SyntaxTerm::Fourth(items))
        }
        // fixmap / map16 / map32
        0x80..=0x8f | 0xde | 0xdf => {
            let len = decode_len(bytes, pos, code, 0x80, 0x0f, None, 0xde, 0xdf)?;
            let mut fields = Vec::with_capacity(len);
            for _ in 0..len {
                let key_code = take_byte(bytes, pos)?;
                let key = decode_str(bytes, pos, key_code)?;
                fields.push((key, decode_at(bytes, pos)?));
            }
            Ok(SyntaxTerm::Bu(fields))
        }
        // fixext1..fixext16, ext8/16/32 — go-cty's own rule: every extension is Unknown.
        0xd4..=0xd8 => {
            let n = 1usize << (code - 0xd4);
            *pos += 1 + n; // 1 type byte + n data bytes
            Ok(SyntaxTerm::Unknown)
        }
        0xc7 => {
            let len = take_byte(bytes, pos)? as usize;
            *pos += 1 + len;
            Ok(SyntaxTerm::Unknown)
        }
        0xc8 => {
            let len = u16::from_be_bytes(take(bytes, pos, 2)?.try_into().unwrap()) as usize;
            *pos += 1 + len;
            Ok(SyntaxTerm::Unknown)
        }
        0xc9 => {
            let len = u32::from_be_bytes(take(bytes, pos, 4)?.try_into().unwrap()) as usize;
            *pos += 1 + len;
            Ok(SyntaxTerm::Unknown)
        }
        other => Err(SyntaxError::new(format!("unsupported msgpack code {other:#x}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from_hex(s: &str) -> Vec<u8> {
        (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
    }

    fn hex_of(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn null_and_unknown_encode_to_the_real_go_cty_bytes() {
        assert_eq!(hex_of(&encode(&SyntaxTerm::Nb)), "c0");
        // Terraform's own msgPackUnknownVal.MarshalMsgpack() — read live from
        // terraform-plugin-go's tftypes/value_msgpack.go this session.
        assert_eq!(hex_of(&encode(&SyntaxTerm::Unknown)), "d40000");
    }

    #[test]
    fn unknown_round_trips() {
        let bytes = encode(&SyntaxTerm::Unknown);
        assert_eq!(decode(&bytes).unwrap(), SyntaxTerm::Unknown);
    }

    #[test]
    fn small_int_uses_fixint_matching_real_msgpack() {
        // vmihailenco/msgpack (the library terraform-plugin-go uses) encodes small
        // non-negative ints as a single positive-fixint byte, same as any conformant
        // msgpack encoder — the MessagePack spec's own required minimal form.
        let bytes = encode(&SyntaxTerm::B(Atom::Num("5".to_string())));
        assert_eq!(hex_of(&bytes), "05");
        assert_eq!(decode(&bytes).unwrap(), SyntaxTerm::B(Atom::Num("5".to_string())));
    }

    #[test]
    fn string_round_trips_through_real_fixstr_encoding() {
        // "bar" is 3 bytes -> fixstr (0xa0 | 3 = 0xa3) + the 3 bytes, per spec.
        let bytes = encode(&SyntaxTerm::B(Atom::Str("bar".to_string())));
        assert_eq!(hex_of(&bytes), "a3626172");
        assert_eq!(decode(&bytes).unwrap(), SyntaxTerm::B(Atom::Str("bar".to_string())));
    }

    #[test]
    fn object_shaped_map_round_trips_sorted() {
        // {"foo": "bar"} — a real null_resource.triggers value, matching what a real
        // provider sends/expects on the wire (fixmap len=1, fixstr "foo", fixstr "bar").
        let term = SyntaxTerm::Bu(vec![("foo".to_string(), SyntaxTerm::B(Atom::Str("bar".to_string())))]);
        let bytes = encode(&term);
        assert_eq!(hex_of(&bytes), "81a3666f6fa3626172");
        assert_eq!(decode(&bytes).unwrap(), term);
    }

    #[test]
    fn nested_resource_value_round_trips() {
        // Shaped like null_resource's own state: {id: unknown, triggers: {foo: "bar"}}. The exact
        // bytes below came from a real Go program run live this session, using
        // `github.com/vmihailenco/msgpack/v5` — the SAME library terraform-plugin-go uses — via
        // the identical EncodeMapLen/EncodeString/Encode(msgPackUnknownType{}) call sequence
        // `marshalMsgPackObject`/`marshalMsgPack` themselves make (keys sorted: "id" < "triggers").
        const REAL_GO_MSGPACK_HEX: &str = "82a26964d40000a8747269676765727381a3666f6fa3626172";
        let term = SyntaxTerm::Bu(vec![
            ("id".to_string(), SyntaxTerm::Unknown),
            ("triggers".to_string(), SyntaxTerm::Bu(vec![("foo".to_string(), SyntaxTerm::B(Atom::Str("bar".to_string())))])),
        ]);
        let bytes = encode(&term);
        assert_eq!(hex_of(&bytes), REAL_GO_MSGPACK_HEX, "must match the real vmihailenco/msgpack output exactly");

        let decoded = decode(&from_hex(REAL_GO_MSGPACK_HEX)).unwrap();
        assert_eq!(decoded, term, "must reconstruct the identical value from the real Go bytes");
    }

    #[test]
    fn list_round_trips() {
        let term = SyntaxTerm::Fourth(vec![
            SyntaxTerm::B(Atom::Str("a".to_string())),
            SyntaxTerm::B(Atom::Str("b".to_string())),
        ]);
        let bytes = encode(&term);
        assert_eq!(hex_of(&bytes), "92a161a162");
        assert_eq!(decode(&bytes).unwrap(), term);
    }

    #[test]
    fn large_string_uses_str8_past_fixstr_range() {
        let s = "x".repeat(32); // 32 > fixstr's 31-byte max -> str8
        let bytes = encode(&SyntaxTerm::B(Atom::Str(s.clone())));
        assert_eq!(bytes[0], 0xd9);
        assert_eq!(bytes[1], 32);
        assert_eq!(decode(&bytes).unwrap(), SyntaxTerm::B(Atom::Str(s)));
    }

    #[test]
    fn any_extension_type_decodes_as_unknown_matching_go_ctys_conservative_rule() {
        // go-cty's msgpackUnmarshal: "as with go-cty, assume all extensions are unknown
        // values" — not just Terraform's specific ext-type-0 marker. A fixext2 (type=5,
        // 2 data bytes) must ALSO decode to Unknown, not error.
        let bytes = from_hex("d505aabb");
        assert_eq!(decode(&bytes).unwrap(), SyntaxTerm::Unknown);
    }

    #[test]
    fn negative_number_round_trips() {
        // Real vmihailenco/msgpack output for `enc(-42)`, captured live this session.
        let term = SyntaxTerm::B(Atom::Num("-42".to_string()));
        let bytes = encode(&term);
        assert_eq!(hex_of(&bytes), "d0d6", "must match the real vmihailenco/msgpack int8 encoding");
        assert_eq!(decode(&bytes).unwrap(), term);
    }

    #[test]
    fn float_round_trips() {
        // Real vmihailenco/msgpack output for `enc(3.5)`, captured live this session.
        let term = SyntaxTerm::B(Atom::Num("3.5".to_string()));
        let bytes = encode(&term);
        assert_eq!(hex_of(&bytes), "cb400c000000000000", "must match the real vmihailenco/msgpack float64 encoding");
        assert_eq!(decode(&bytes).unwrap(), term);
    }
}
