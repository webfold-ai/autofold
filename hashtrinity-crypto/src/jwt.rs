//! JWT / JWS (RFC 7519 / 7515) + EdDSA (RFC 8037) — a **format is PARSE + our signature fold.** The
//! token is `base64url(header).base64url(payload).base64url(sig)`; parsing is the universal decode,
//! the signature is HMAC-SHA256 (HS256, our nested fold) or Ed25519 (EdDSA, our group-merge). This is
//! the same shape as x509 (DER-parse + verify + a chain-**fold**) and OIDC (a JWT + a JWKS lookup):
//! nothing new below — the crate's existing primitives, plus a parse.
use crate::{ct_eq, ed25519_sign, ed25519_verify, hmac_sha256};

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn b64url_encode(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 4 / 3 + 1);
    let (mut acc, mut nbits) = (0u32, 0u32);
    for &byte in b {
        acc = (acc << 8) | byte as u32; nbits += 8;
        while nbits >= 6 { nbits -= 6; s.push(B64[((acc >> nbits) & 63) as usize] as char); }
    }
    if nbits > 0 { s.push(B64[((acc << (6 - nbits)) & 63) as usize] as char); }
    s
}
fn b64url_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32), b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32), b'-' => Some(62), b'_' => Some(63), _ => None,
        }
    };
    let (mut acc, mut nbits) = (0u32, 0u32);
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for c in s.bytes() {
        acc = (acc << 6) | val(c)?; nbits += 6;
        if nbits >= 8 { nbits -= 8; out.push((acc >> nbits) as u8); }
    }
    Some(out)
}

/// The verification key. HS256/EdDSA plus the SPIFFE JWT-SVID / WIMSE-WIT algorithms: **ES256** (raw
/// P-256 pubkey `x‖y`) and **RS256** (RSA modulus `n` + exponent `e`). JWT signatures are raw (ES256 =
/// `r‖s`, not DER), which is exactly what our verifiers take.
pub enum JwtKey<'a> {
    Hs256(&'a [u8]),
    EdDSA(&'a [u8; 32]),
    Es256(&'a [u8; 64]),
    Rs256 { n: &'a [u8], e: u64 },
}

/// Verify a JWS compact token. Returns the decoded payload bytes iff the signature is valid. The
/// signing input is the token's own `header.payload` bytes (never re-encoded).
pub fn jwt_verify(token: &str, key: &JwtKey) -> Option<Vec<u8>> {
    use crate::{ecdsa_p256_verify, rsa_pkcs1_sha256_verify, sha256};
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 { return None; }
    let signing_input = format!("{}.{}", parts[0], parts[1]);
    let sig = b64url_decode(parts[2])?;
    let ok = match key {
        JwtKey::Hs256(k) => ct_eq(&hmac_sha256(k, signing_input.as_bytes()), &sig),
        JwtKey::EdDSA(pk) => {
            if sig.len() != 64 { return None; }
            let mut s = [0u8; 64]; s.copy_from_slice(&sig);
            ed25519_verify(pk, signing_input.as_bytes(), &s)
        }
        JwtKey::Es256(pk) => {
            if sig.len() != 64 { return None; } // JWT ES256 sig is the raw r‖s
            let mut s = [0u8; 64]; s.copy_from_slice(&sig);
            ecdsa_p256_verify(pk, &sha256(signing_input.as_bytes()), &s)
        }
        JwtKey::Rs256 { n, e } => rsa_pkcs1_sha256_verify(n, *e, &sig, &sha256(signing_input.as_bytes())),
    };
    if ok { b64url_decode(parts[1]) } else { None }
}

/// Mint an EdDSA (RFC 8037) JWS from a raw header + payload JSON.
pub fn jwt_sign_eddsa(sk: &[u8; 32], header_json: &str, payload_json: &str) -> String {
    let si = format!("{}.{}", b64url_encode(header_json.as_bytes()), b64url_encode(payload_json.as_bytes()));
    let sig = ed25519_sign(sk, si.as_bytes());
    format!("{}.{}", si, b64url_encode(&sig))
}

/// Mint an HS256 JWS from a raw header + payload JSON — the mirror of `jwt_verify`'s
/// `JwtKey::Hs256` path.
pub fn jwt_sign_hs256(key: &[u8], header_json: &str, payload_json: &str) -> String {
    let si = format!("{}.{}", b64url_encode(header_json.as_bytes()), b64url_encode(payload_json.as_bytes()));
    let sig = hmac_sha256(key, si.as_bytes());
    format!("{}.{}", si, b64url_encode(&sig))
}

/// Mint an ES256 JWS (SPIFFE JWT-SVID / WIMSE WIT) — ECDSA P-256 over the signing input, raw r‖s.
pub fn jwt_sign_es256(private_key: &[u8; 32], header_json: &str, payload_json: &str) -> String {
    let si = format!("{}.{}", b64url_encode(header_json.as_bytes()), b64url_encode(payload_json.as_bytes()));
    let sig = crate::ecdsa_p256_sign(private_key, &crate::sha256(si.as_bytes()));
    format!("{}.{}", si, b64url_encode(&sig))
}
