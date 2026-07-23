//! x509 certificate ISSUANCE — the DER *encoder* (inverse of `x509::der_tlv`) + a self-signed ed25519
//! certificate: the `rcgen` role for iroh's QUIC handshake. Zero-dep outside `hashtrinity`. Gated:
//! openssl parses it and verifies the ed25519 self-signature.
use crate::{ed25519_pubkey, ed25519_sign};

// ── DER encoder (also reused by `ed25519.rs`'s PKCS8/RFC 8410 masquerade — one encoder, one place) ──
pub(crate) fn der_len(n: usize) -> Vec<u8> {
    if n < 0x80 { vec![n as u8] } else {
        let mut b = Vec::new(); let mut m = n;
        while m > 0 { b.insert(0, (m & 0xff) as u8); m >>= 8; }
        let mut o = vec![0x80 | b.len() as u8]; o.extend(b); o
    }
}
pub(crate) fn tlv(tag: u8, c: &[u8]) -> Vec<u8> { let mut o = vec![tag]; o.extend(der_len(c.len())); o.extend_from_slice(c); o }
pub(crate) fn seq(items: &[Vec<u8>]) -> Vec<u8> { let mut c = Vec::new(); for i in items { c.extend_from_slice(i); } tlv(0x30, &c) }
fn set(inner: &[u8]) -> Vec<u8> { tlv(0x31, inner) }
/// INTEGER from big-endian magnitude bytes, forced non-negative (prepend 0x00 if the top bit is set).
pub(crate) fn der_int(mag: &[u8]) -> Vec<u8> {
    let mut v = mag.to_vec();
    if v.is_empty() { v = vec![0]; }
    if v[0] & 0x80 != 0 { v.insert(0, 0); }
    tlv(0x02, &v)
}
pub(crate) fn oid(bytes: &[u8]) -> Vec<u8> { tlv(0x06, bytes) }
fn bitstr(data: &[u8]) -> Vec<u8> { let mut c = vec![0u8]; c.extend_from_slice(data); tlv(0x03, &c) } // 0 unused bits
fn ctx_explicit(n: u8, inner: &[u8]) -> Vec<u8> { tlv(0xA0 | n, inner) } // [n] EXPLICIT

pub(crate) const ED25519_OID: [u8; 3] = [0x2B, 0x65, 0x70]; // 1.3.101.112
const CN_OID: [u8; 3] = [0x55, 0x04, 0x03];       // 2.5.4.3 (commonName)

pub(crate) fn algid_ed25519() -> Vec<u8> { seq(&[oid(&ED25519_OID)]) } // no parameters for ed25519
fn name_cn(cn: &str) -> Vec<u8> {
    let attr = seq(&[oid(&CN_OID), tlv(0x0c, cn.as_bytes())]); // UTF8String
    seq(&[set(&attr)])
}
fn validity() -> Vec<u8> {
    // fixed window 2020..2040, UTCTime "YYMMDDHHMMSSZ"
    seq(&[tlv(0x17, b"200101000000Z"), tlv(0x17, b"400101000000Z")])
}
fn spki(pubkey: &[u8; 32]) -> Vec<u8> { seq(&[algid_ed25519(), bitstr(pubkey)]) }

/// Issue a self-signed ed25519 x509 certificate (DER) for `sk`, subject/issuer CN = `cn`.
pub fn issue_ed25519_cert(sk: &[u8; 32], cn: &str, serial: &[u8]) -> Vec<u8> {
    let pk = ed25519_pubkey(sk);
    let tbs = seq(&[
        ctx_explicit(0, &der_int(&[2])), // version v3
        der_int(serial),                 // serialNumber
        algid_ed25519(),                 // signature algorithm
        name_cn(cn),                     // issuer
        validity(),
        name_cn(cn),                     // subject (self-signed ⇒ == issuer)
        spki(&pk),                       // subjectPublicKeyInfo
    ]);
    let sig = ed25519_sign(sk, &tbs);
    seq(&[tbs, algid_ed25519(), bitstr(&sig)]) // Certificate
}

const SAN_OID: [u8; 3] = [0x55, 0x1d, 0x11]; // 2.5.29.17 subjectAltName
/// One SubjectAltName extension carrying a URI GeneralName (the SPIFFE ID).
fn san_uri_ext(uri: &str) -> Vec<u8> {
    let general_names = seq(&[tlv(0x86, uri.as_bytes())]); // [6] uniformResourceIdentifier
    seq(&[oid(&SAN_OID), tlv(0x04, &general_names)])       // Extension { extnID, extnValue OCTET STRING }
}
/// Issue a self-signed ed25519 **X.509-SVID** — the SPIFFE ID in a URI SAN (SPIFFE X509-SVID §3).
pub fn issue_ed25519_svid(sk: &[u8; 32], spiffe_id: &str, serial: &[u8]) -> Vec<u8> {
    let pk = ed25519_pubkey(sk);
    let tbs = seq(&[
        ctx_explicit(0, &der_int(&[2])), der_int(serial), algid_ed25519(),
        name_cn("SPIFFE"), validity(), name_cn("SPIFFE"), spki(&pk),
        ctx_explicit(3, &seq(&[san_uri_ext(spiffe_id)])), // [3] EXPLICIT extensions
    ]);
    let sig = ed25519_sign(sk, &tbs);
    seq(&[tbs, algid_ed25519(), bitstr(&sig)])
}

/// Issue a **CA-signed** ed25519 X.509-SVID: `workload_pk` in the SPKI, the SPIFFE ID in a URI SAN,
/// signed by the trust-domain CA key. (The self-signed `issue_ed25519_svid` is the CA-root case.)
pub fn issue_ed25519_svid_ca(ca_sk: &[u8; 32], workload_pk: &[u8; 32], spiffe_id: &str, serial: &[u8]) -> Vec<u8> {
    let tbs = seq(&[
        ctx_explicit(0, &der_int(&[2])), der_int(serial), algid_ed25519(),
        name_cn("SPIFFE CA"), validity(), name_cn("SPIFFE"), spki(workload_pk),
        ctx_explicit(3, &seq(&[san_uri_ext(spiffe_id)])),
    ]);
    let sig = ed25519_sign(ca_sk, &tbs);
    seq(&[tbs, algid_ed25519(), bitstr(&sig)])
}

const EXT_REQ_OID: [u8; 9] = [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x09, 0x0e]; // 1.2.840.113549.1.9.14
fn san_dns_ext(domains: &[&str]) -> Vec<u8> {
    let names: Vec<Vec<u8>> = domains.iter().map(|d| tlv(0x82, d.as_bytes())).collect(); // [2] dNSName
    seq(&[oid(&SAN_OID), tlv(0x04, &seq(&names))])
}
/// A PKCS#10 CSR (ed25519) with the domains in a SubjectAltName — the ACME `finalize` request body.
pub fn csr_ed25519(sk: &[u8; 32], domains: &[&str]) -> Vec<u8> {
    let pk = ed25519_pubkey(sk);
    let ext_req = seq(&[oid(&EXT_REQ_OID), tlv(0x31, &seq(&[san_dns_ext(domains)]))]); // extensionRequest attr
    let cri = seq(&[
        der_int(&[0]),        // version 0
        seq(&[]),             // subject: empty (ACME uses the SAN)
        spki(&pk),            // subjectPKInfo
        tlv(0xA0, &ext_req),  // [0] attributes
    ]);
    let sig = ed25519_sign(sk, &cri);
    seq(&[cri, algid_ed25519(), bitstr(&sig)])
}
