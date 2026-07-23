//! age (age-encryption.org/v1) — built entirely from primitives we already have: **X25519** (recipient
//! key agreement), **HKDF-SHA256** (wrap + payload keys), **ChaCha20-Poly1305** (the STREAM payload +
//! the file-key wrap), **HMAC-SHA256** (header MAC). No new crypto — age is the assembly. Zero-dep
//! outside `hashtrinity`. Built strictly to the v1 spec; round-trip verified here, real-tool interop
//! is the outstanding gate.
use crate::{chacha_poly::{chacha20poly1305_decrypt, chacha20poly1305_encrypt}, hkdf_sha256, hmac_sha256, rand_bytes, x25519};

fn a32(s: &[u8]) -> [u8; 32] { let mut a = [0u8; 32]; a.copy_from_slice(s); a }
fn basepoint() -> [u8; 32] { let mut b = [0u8; 32]; b[0] = 9; b }

// ── standard base64, no padding (age's stanza/MAC encoding) ─────────────────────────────────────────
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
fn b64e(d: &[u8]) -> String {
    let mut s = String::new(); let (mut acc, mut nb) = (0u32, 0u32);
    for &x in d { acc = (acc << 8) | x as u32; nb += 8; while nb >= 6 { nb -= 6; s.push(B64[((acc >> nb) & 63) as usize] as char); } }
    if nb > 0 { s.push(B64[((acc << (6 - nb)) & 63) as usize] as char); } s
}
fn b64d(s: &str) -> Option<Vec<u8>> {
    let v = |c: u8| -> Option<u32> { match c { b'A'..=b'Z' => Some((c - b'A') as u32), b'a'..=b'z' => Some((c - b'a' + 26) as u32), b'0'..=b'9' => Some((c - b'0' + 52) as u32), b'+' => Some(62), b'/' => Some(63), _ => None } };
    let (mut acc, mut nb) = (0u32, 0u32); let mut o = Vec::new();
    for c in s.bytes() { acc = (acc << 6) | v(c)?; nb += 6; if nb >= 8 { nb -= 8; o.push((acc >> nb) as u8); } }
    Some(o)
}

/// An X25519 identity: `(secret, public)`. `public = X25519(secret, 9)`.
pub fn age_keygen() -> ([u8; 32], [u8; 32]) {
    let sk = a32(&rand_bytes(32));
    let pk = x25519(&sk, &basepoint());
    (sk, pk)
}

fn stream_nonce(counter: u64, last: bool) -> [u8; 12] {
    let mut n = [0u8; 12]; n[3..11].copy_from_slice(&counter.to_be_bytes()); n[11] = last as u8; n
}

/// Encrypt to a single X25519 recipient (the age v1 file: text header + 16-byte payload nonce + the
/// ChaCha20-Poly1305 STREAM in 64 KiB chunks).
pub fn age_encrypt(recipient_pk: &[u8; 32], plaintext: &[u8]) -> Vec<u8> {
    let file_key = rand_bytes(16);
    // ── X25519 recipient stanza ──
    let eph_sk = a32(&rand_bytes(32));
    let eph_share = x25519(&eph_sk, &basepoint());
    let shared = x25519(&eph_sk, recipient_pk);
    let mut salt = eph_share.to_vec(); salt.extend_from_slice(recipient_pk);
    let wrap_key = hkdf_sha256(&salt, &shared, b"age-encryption.org/v1/X25519", 32);
    let (mut body, tag) = chacha20poly1305_encrypt(&a32(&wrap_key), &[0u8; 12], &file_key, b"");
    body.extend_from_slice(&tag); // 16 + 16 = 32
    // ── header + MAC ──
    let header = format!("age-encryption.org/v1\n-> X25519 {}\n{}\n", b64e(&eph_share), b64e(&body));
    let mac_input = format!("{header}---");
    let hmac_key = hkdf_sha256(b"", &file_key, b"header", 32);
    let mac = hmac_sha256(&hmac_key, mac_input.as_bytes());
    let mut out = format!("{mac_input} {}\n", b64e(&mac)).into_bytes();
    // ── payload STREAM ──
    let nonce = rand_bytes(16);
    let pkey = a32(&hkdf_sha256(&nonce, &file_key, b"payload", 32));
    out.extend_from_slice(&nonce);
    let chunks: Vec<&[u8]> = if plaintext.is_empty() { vec![&[][..]] } else { plaintext.chunks(65536).collect() };
    for (i, chunk) in chunks.iter().enumerate() {
        let (ct, t) = chacha20poly1305_encrypt(&pkey, &stream_nonce(i as u64, i == chunks.len() - 1), chunk, b"");
        out.extend_from_slice(&ct); out.extend_from_slice(&t);
    }
    out
}

/// Decrypt an age v1 file with an X25519 identity secret. `None` on any MAC/tag failure or wrong key.
pub fn age_decrypt(identity_sk: &[u8; 32], file: &[u8]) -> Option<Vec<u8>> {
    // ── split the text header from the binary payload at the "--- <mac>\n" line ──
    let mut pos = 0usize; let mut lines: Vec<(usize, usize)> = Vec::new(); // (start,end) of each header line
    let (mut mac_input_end, mut payload_start, mut mac_b64) = (0usize, 0usize, String::new());
    while pos < file.len() {
        let nl = file[pos..].iter().position(|&b| b == b'\n')? + pos;
        let line = &file[pos..nl];
        if line.starts_with(b"---") {
            mac_input_end = pos + 3;
            mac_b64 = String::from_utf8(line[4.min(line.len())..].to_vec()).ok()?;
            payload_start = nl + 1;
            break;
        }
        lines.push((pos, nl)); pos = nl + 1;
    }
    if payload_start == 0 { return None; }
    // ── find + unwrap the X25519 stanza ──
    let mut file_key: Option<Vec<u8>> = None;
    for w in lines.windows(2) {
        let l0 = std::str::from_utf8(&file[w[0].0..w[0].1]).ok()?;
        if let Some(share_b64) = l0.strip_prefix("-> X25519 ") {
            let eph_share = a32(&b64d(share_b64)?);
            let body = b64d(std::str::from_utf8(&file[w[1].0..w[1].1]).ok()?)?;
            if body.len() != 32 { continue; }
            let my_pk = x25519(identity_sk, &basepoint());
            let shared = x25519(identity_sk, &eph_share);
            let mut salt = eph_share.to_vec(); salt.extend_from_slice(&my_pk);
            let wrap_key = hkdf_sha256(&salt, &shared, b"age-encryption.org/v1/X25519", 32);
            let mut tag = [0u8; 16]; tag.copy_from_slice(&body[16..]);
            if let Some(fk) = chacha20poly1305_decrypt(&a32(&wrap_key), &[0u8; 12], &body[..16], &tag, b"") { file_key = Some(fk); break; }
        }
    }
    let file_key = file_key?;
    // ── verify the header MAC ──
    let hmac_key = hkdf_sha256(b"", &file_key, b"header", 32);
    let mac = hmac_sha256(&hmac_key, &file[..mac_input_end]);
    if b64e(&mac) != mac_b64 { return None; }
    // ── decrypt the payload STREAM ──
    let payload = &file[payload_start..];
    if payload.len() < 16 { return None; }
    let nonce = &payload[..16];
    let pkey = a32(&hkdf_sha256(nonce, &file_key, b"payload", 32));
    let body = &payload[16..];
    let chunks: Vec<&[u8]> = body.chunks(65536 + 16).collect();
    let mut out = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.len() < 16 { return None; }
        let (ct, tag) = chunk.split_at(chunk.len() - 16);
        let mut t = [0u8; 16]; t.copy_from_slice(tag);
        let pt = chacha20poly1305_decrypt(&pkey, &stream_nonce(i as u64, i == chunks.len() - 1), ct, &t, b"")?;
        out.extend_from_slice(&pt);
    }
    Some(out)
}

// ── bech32 (BIP-173) — age's key display encoding, so raw keys bridge to the `age` tool ─────────────
fn bech32_polymod(v: &[u8]) -> u32 {
    let gen = [0x3b6a57b2u32, 0x26508e6d, 0x1ea119fa, 0x3d4233dd, 0x2a1462b3];
    let mut chk = 1u32;
    for &x in v { let b = chk >> 25; chk = ((chk & 0x1ffffff) << 5) ^ x as u32; for i in 0..5 { if (b >> i) & 1 == 1 { chk ^= gen[i]; } } }
    chk
}
fn hrp_expand(hrp: &str) -> Vec<u8> {
    let mut v: Vec<u8> = hrp.bytes().map(|c| c >> 5).collect();
    v.push(0); v.extend(hrp.bytes().map(|c| c & 31)); v
}
fn convertbits(data: &[u8]) -> Vec<u8> {
    let (mut acc, mut bits) = (0u32, 0u32); let mut out = Vec::new();
    for &b in data { acc = (acc << 8) | b as u32; bits += 8; while bits >= 5 { bits -= 5; out.push(((acc >> bits) & 31) as u8); } }
    if bits > 0 { out.push(((acc << (5 - bits)) & 31) as u8); }
    out
}
fn bech32_encode(hrp: &str, data: &[u8]) -> String {
    let five = convertbits(data);
    let mut values = hrp_expand(hrp); values.extend_from_slice(&five); values.extend_from_slice(&[0; 6]);
    let poly = bech32_polymod(&values) ^ 1;
    let chk: Vec<u8> = (0..6).map(|i| ((poly >> (5 * (5 - i))) & 31) as u8).collect();
    let cs = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";
    let mut s = String::from(hrp); s.push('1');
    for v in five.iter().chain(chk.iter()) { s.push(cs[*v as usize] as char); }
    s
}
/// The `age1…` recipient string for a raw X25519 public key.
pub fn age_pubkey_string(pk: &[u8; 32]) -> String { bech32_encode("age", pk) }
/// The `AGE-SECRET-KEY-1…` identity string for a raw X25519 secret.
pub fn age_secret_string(sk: &[u8; 32]) -> String { bech32_encode("age-secret-key-", sk).to_uppercase() }
