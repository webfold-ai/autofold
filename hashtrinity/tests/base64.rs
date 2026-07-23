//! `base64` masquerade — verified against the real `base64` crate directly (a scratch crate
//! depending on real `base64 = "0.22"`, run side by side during development; see `base64.rs`'s
//! module doc for the one class of malformed-input edge case where the specific `DecodeError`
//! variant can differ). Canonical RFC 4648 test vectors, all four engine presets, and the two
//! concrete usages found in sibling projects (`STANDARD` in `galvanize-k8s`, `URL_SAFE_NO_PAD` in
//! `sang-codspeed`).

use hashtrinity::base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use hashtrinity::base64::{DecodeError, Engine};

#[test]
fn rfc4648_standard_vectors_round_trip() {
    for (raw, encoded) in [
        ("", ""),
        ("f", "Zg=="),
        ("fo", "Zm8="),
        ("foo", "Zm9v"),
        ("foob", "Zm9vYg=="),
        ("fooba", "Zm9vYmE="),
        ("foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(STANDARD.encode(raw), encoded, "encode({raw:?})");
        assert_eq!(STANDARD.decode(encoded).unwrap(), raw.as_bytes(), "decode({encoded:?})");
    }
}

#[test]
fn no_pad_omits_padding_but_decodes_the_same_bytes() {
    assert_eq!(STANDARD_NO_PAD.encode("foob"), "Zm9vYg");
    assert_eq!(STANDARD_NO_PAD.decode("Zm9vYg").unwrap(), b"foob");
    assert_eq!(STANDARD_NO_PAD.encode("fooba"), "Zm9vYmE");
    assert_eq!(STANDARD_NO_PAD.decode("Zm9vYmE").unwrap(), b"fooba");
}

#[test]
fn url_safe_uses_dash_underscore_not_plus_slash() {
    // Bytes chosen (from real base64 crate output, verified directly) to force both `+`/`-` and
    // `/`/`_` to actually appear, not just theoretically differ.
    let bytes = [0xff_u8, 0xee, 0xdd, 0xcc];
    assert_eq!(STANDARD.encode(bytes), "/+7dzA==");
    assert_eq!(URL_SAFE.encode(bytes), "_-7dzA==");
    assert_eq!(URL_SAFE_NO_PAD.encode(bytes), "_-7dzA");
    assert_eq!(URL_SAFE.decode("_-7dzA==").unwrap(), bytes);
    assert_eq!(URL_SAFE_NO_PAD.decode("_-7dzA").unwrap(), bytes);
}

#[test]
fn galvanize_k8s_standard_usage_shape() {
    // galvanize-k8s/kubeconfig.rs: `B64.decode(base64_pem.trim())` on a PEM body's concatenated
    // base64 lines (STANDARD engine, real usage imports `base64::engine::general_purpose::STANDARD`).
    let der = vec![0x30, 0x82, 0x01, 0x0a, 0x02, 0x82, 0x01, 0x01, 0x00];
    let encoded = STANDARD.encode(&der);
    assert_eq!(STANDARD.decode(encoded.trim()).unwrap(), der);
}

#[test]
fn sang_codspeed_url_safe_no_pad_usage_shape() {
    // sang-codspeed/main.rs: `base64::Engine::encode(&URL_SAFE_NO_PAD, bytes)` via UFCS.
    let bytes = b"benchmark-run-id-12345";
    let encoded = Engine::encode(&URL_SAFE_NO_PAD, bytes);
    assert!(!encoded.contains('+') && !encoded.contains('/') && !encoded.contains('='));
    assert_eq!(URL_SAFE_NO_PAD.decode(&encoded).unwrap(), bytes);
}

#[test]
fn decode_never_silently_accepts_malformed_input() {
    // The guarantee that actually matters: malformed input is always rejected, even where the
    // specific DecodeError variant chosen might not match the real crate's (see the module doc).
    assert!(STANDARD.decode("not valid base64!!").is_err());
    assert!(STANDARD.decode("Z").is_err());
    assert!(STANDARD_NO_PAD.decode("Zg==").is_err()); // no-pad engine rejects padding present at all
}

#[test]
fn invalid_byte_reports_the_offending_character() {
    assert_eq!(STANDARD.decode("!!!!"), Err(DecodeError::InvalidByte(0, b'!')));
}

#[test]
fn error_display_is_human_readable() {
    assert_eq!(DecodeError::InvalidByte(4, b'!').to_string(), "Invalid symbol 33, offset 4");
    assert_eq!(DecodeError::InvalidLength(3).to_string(), "Invalid input length: 3");
    assert_eq!(DecodeError::InvalidPadding.to_string(), "Invalid padding");
}
