//! bech32 / bech32m (BIP-173 / BIP-350) — Bitcoin SegWit addresses, Nostr `npub`/`nsec`, Lightning.
//! The BCH checksum + base32. Gated on the BIP-173 SegWit-v0 known address.
const CHARSET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

fn polymod(values: &[u8]) -> u32 {
    let gen = [0x3b6a57b2u32, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];
    let mut chk = 1u32;
    for &v in values {
        let b = chk >> 25;
        chk = ((chk & 0x1ffffff) << 5) ^ v as u32;
        for (i, g) in gen.iter().enumerate() { if (b >> i) & 1 == 1 { chk ^= g; } }
    }
    chk
}
fn hrp_expand(hrp: &str) -> Vec<u8> {
    let mut v: Vec<u8> = hrp.bytes().map(|b| b >> 5).collect();
    v.push(0);
    v.extend(hrp.bytes().map(|b| b & 31));
    v
}
/// Encode `data` (already 5-bit groups) under `hrp`. `bech32m` selects the BIP-350 constant.
pub fn encode(hrp: &str, data: &[u8], bech32m: bool) -> String {
    let mut values = hrp_expand(hrp);
    values.extend_from_slice(data);
    values.extend_from_slice(&[0; 6]);
    let cst = if bech32m { 0x2bc830a3 } else { 1 };
    let poly = polymod(&values) ^ cst;
    let mut s = format!("{hrp}1");
    for &d in data { s.push(CHARSET[d as usize] as char); }
    for i in 0..6 { s.push(CHARSET[((poly >> (5 * (5 - i))) & 31) as usize] as char); }
    s
}
/// 8-bit → 5-bit regrouping (`pad` for encoding). The witness/program bit conversion.
pub fn convert_bits(data: &[u8], from: u32, to: u32, pad: bool) -> Option<Vec<u8>> {
    let (mut acc, mut bits, mut out) = (0u32, 0u32, Vec::new());
    let maxv = (1u32 << to) - 1;
    for &b in data {
        if (b as u32) >> from != 0 { return None; }
        acc = (acc << from) | b as u32; bits += from;
        while bits >= to { bits -= to; out.push(((acc >> bits) & maxv) as u8); }
    }
    if pad { if bits > 0 { out.push(((acc << (to - bits)) & maxv) as u8); } }
    else if bits >= from || (acc << (to - bits)) & maxv != 0 { return None; }
    Some(out)
}
/// A SegWit address (BIP-173/350): `witness_version` 0 → bech32, 1+ → bech32m.
pub fn segwit_encode(hrp: &str, witness_version: u8, program: &[u8]) -> String {
    let mut data = vec![witness_version];
    data.extend(convert_bits(program, 8, 5, true).unwrap());
    encode(hrp, &data, witness_version != 0)
}
/// Nostr `npub` — bech32 of the 32-byte x-only public key.
pub fn nostr_npub(pubkey: &[u8; 32]) -> String { encode("npub", &convert_bits(pubkey, 8, 5, true).unwrap(), false) }
