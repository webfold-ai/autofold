//! `hex` masquerade — verified against the real crate's own test vectors (`rust-hex`
//! `src/lib.rs`'s `#[cfg(test)] mod test`), so encode/decode agree byte-for-byte with the crate
//! being replaced, not just with themselves.

use hashtrinity::hex::{self, FromHex, FromHexError, ToHex};

#[test]
fn encode_matches_real_hex_test_vectors() {
    assert_eq!(hex::encode("foobar"), "666f6f626172");
    assert_eq!(hex::encode("Hello world!"), "48656c6c6f20776f726c6421");
    assert_eq!(hex::encode(vec![1, 2, 3, 15, 16]), "0102030f10");
}

#[test]
fn encode_upper_matches_real_hex() {
    assert_eq!(hex::encode_upper("Hello world!"), "48656C6C6F20776F726C6421");
    assert_eq!(hex::encode_upper(vec![1, 2, 3, 15, 16]), "0102030F10");
}

#[test]
fn decode_matches_real_hex() {
    assert_eq!(hex::decode("666f6f626172"), Ok(b"foobar".to_vec()));
    assert_eq!(
        hex::decode("48656c6c6f20776f726c6421"),
        Ok("Hello world!".to_owned().into_bytes())
    );
    assert_eq!(hex::decode("123"), Err(FromHexError::OddLength));
    assert!(hex::decode("foo").is_err());
}

#[test]
fn encode_to_slice_matches_real_hex() {
    let mut out = [0u8; 4 * 2];
    hex::encode_to_slice(b"kiwi", &mut out).unwrap();
    assert_eq!(&out, b"6b697769");
    hex::encode_to_slice_upper(b"kiwi", &mut out).unwrap();
    assert_eq!(&out, b"6B697769");

    let mut too_big = [0u8; 100];
    assert_eq!(
        hex::encode_to_slice(b"kiwi", &mut too_big),
        Err(FromHexError::InvalidStringLength)
    );
}

#[test]
fn decode_to_slice_matches_real_hex() {
    let mut out = [0u8; 4];
    hex::decode_to_slice(b"6b697769", &mut out).unwrap();
    assert_eq!(&out, b"kiwi");

    let mut short = [0u8; 4];
    assert_eq!(hex::decode_to_slice(b"6", &mut short), Err(FromHexError::OddLength));
}

#[test]
fn decode_in_slice_matches_real_hex() {
    let mut bytes: [u8; 8] = *b"6b697769";
    hex::decode_in_slice(&mut bytes).unwrap();
    assert_eq!(&bytes[0..4], b"kiwi");
}

#[test]
fn from_hex_array_and_vec() {
    assert_eq!(Vec::from_hex("666f6f626172").unwrap(), b"foobar");
    assert_eq!(Vec::from_hex("666F6F626172").unwrap(), b"foobar"); // mixed/upper case
    assert_eq!(<[u8; 6]>::from_hex("666f6f626172"), Ok([0x66, 0x6f, 0x6f, 0x62, 0x61, 0x72]));
    assert_eq!(<[u8; 5]>::from_hex("666f6f626172"), Err(FromHexError::InvalidStringLength));
}

#[test]
fn odd_length_and_empty_and_invalid_char() {
    assert_eq!(Vec::from_hex("1").unwrap_err(), FromHexError::OddLength);
    assert_eq!(Vec::from_hex("").unwrap(), b"");
    assert_eq!(
        Vec::from_hex("66ag").unwrap_err(),
        FromHexError::InvalidHexCharacter { c: 'g', index: 3 }
    );
}

#[test]
fn to_hex_trait_matches_real_hex() {
    assert_eq!([0x66, 0x6f, 0x6f, 0x62, 0x61, 0x72].encode_hex::<String>(), "666f6f626172");
    assert_eq!([0x66, 0x6f, 0x6f, 0x62, 0x61, 0x72].encode_hex_upper::<String>(), "666F6F626172");
    assert_eq!("Hello, world!".encode_hex::<String>(), "48656c6c6f2c20776f726c6421");
}

#[test]
fn error_display_matches_real_hex() {
    assert_eq!(
        FromHexError::InvalidHexCharacter { c: '\n', index: 5 }.to_string(),
        "Invalid character '\\n' at position 5"
    );
    assert_eq!(FromHexError::OddLength.to_string(), "Odd number of digits");
    assert_eq!(FromHexError::InvalidStringLength.to_string(), "Invalid string length");
}

#[cfg(feature = "syntax")]
#[test]
fn as_term_round_trips() {
    let bytes = b"binary\x00\x01\xff".to_vec();
    let term = hashtrinity::hex::to_term(&bytes);
    let back = hashtrinity::hex::from_term(&term).unwrap();
    assert_eq!(back, bytes);
}
