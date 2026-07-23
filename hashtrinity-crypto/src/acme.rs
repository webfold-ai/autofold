//! ACME (RFC 8555) crypto — the sovereign pieces of automated certificate issuance. ACME requests are
//! JWS signed by the account key (our ed25519/ES256/RS256 signers); the challenge **key authorization**
//! is `token ‖ "." ‖ base64url(JWK thumbprint)`; the **JWK thumbprint** is RFC 7638 (SHA-256 of the
//! canonical JWK). This module is the thumbprint + key-authorization + CSR; the HTTP flow is a client.
use crate::sha256;

/// base64url, no padding (JWK member encoding + the thumbprint/key-auth encoding).
pub fn b64url(d: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut s = String::with_capacity(d.len() * 4 / 3 + 1);
    let (mut acc, mut nb) = (0u32, 0u32);
    for &x in d { acc = (acc << 8) | x as u32; nb += 8; while nb >= 6 { nb -= 6; s.push(A[((acc >> nb) & 63) as usize] as char); } }
    if nb > 0 { s.push(A[((acc << (6 - nb)) & 63) as usize] as char); }
    s
}

/// RFC 7638 JWK thumbprint for an RSA key: `SHA-256({"e":..,"kty":"RSA","n":..})` (members lexically
/// ordered, no whitespace — the required members only).
pub fn jwk_thumbprint_rsa(n_be: &[u8], e_be: &[u8]) -> [u8; 32] {
    sha256(format!(r#"{{"e":"{}","kty":"RSA","n":"{}"}}"#, b64url(e_be), b64url(n_be)).as_bytes())
}
/// RFC 7638 thumbprint for an EC P-256 key: `SHA-256({"crv":"P-256","kty":"EC","x":..,"y":..})`.
pub fn jwk_thumbprint_ec_p256(x: &[u8; 32], y: &[u8; 32]) -> [u8; 32] {
    sha256(format!(r#"{{"crv":"P-256","kty":"EC","x":"{}","y":"{}"}}"#, b64url(x), b64url(y)).as_bytes())
}
/// RFC 7638 thumbprint for an ed25519 (OKP) key: `SHA-256({"crv":"Ed25519","kty":"OKP","x":..})`.
pub fn jwk_thumbprint_ed25519(pk: &[u8; 32]) -> [u8; 32] {
    sha256(format!(r#"{{"crv":"Ed25519","kty":"OKP","x":"{}"}}"#, b64url(pk)).as_bytes())
}

/// The ACME challenge **key authorization** (RFC 8555 §8.1): `token ‖ "." ‖ base64url(thumbprint)`.
/// HTTP-01 serves this at `/.well-known/acme-challenge/<token>`; DNS-01 publishes `SHA-256` of it.
pub fn acme_key_authorization(token: &str, account_thumbprint: &[u8; 32]) -> String {
    format!("{}.{}", token, b64url(account_thumbprint))
}
/// The DNS-01 TXT record value: `base64url(SHA-256(key_authorization))`.
pub fn acme_dns01_txt(token: &str, account_thumbprint: &[u8; 32]) -> String {
    b64url(&sha256(acme_key_authorization(token, account_thumbprint).as_bytes()))
}
