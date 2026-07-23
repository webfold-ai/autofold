//! x509 chain verification — a certificate chain is **frictionless up the chain** (`ThreatModel`):
//! each cert's signature is verified against its **issuer's** public key, decided at each cell
//! (`secure_decided_at_one_cell`); a broken/forged link is **friction** and the chain is rejected.
//! `verify_chain` IS the threat-model fold (`frictionless` ⟺ every link intertwines). The DER parse
//! is the α (`UniversalEncoding` — the universal decode) that produces the abstract `Cert`; a minimal
//! TLV walker is here so "parse is a fold, verify is the fold" is concrete. Signatures via our own
//! `ed25519_verify` / `ecdsa_p256_verify` + `sha256` — zero-dep outside `hashtrinity`.
use crate::{ecdsa_p256_verify, ed25519_verify, sha256};

// ── Minimal DER TLV walker (the α: DER is one recursive tag-length-value fold) ─────────────────────
/// One DER element at `off`: returns `(tag, content_start, content_end, next_off)`.
pub fn der_tlv(d: &[u8], off: usize) -> Option<(u8, usize, usize, usize)> {
    if off >= d.len() { return None; }
    let tag = d[off];
    let l0 = *d.get(off + 1)?;
    let (len, hdr) = if l0 < 0x80 { (l0 as usize, 2) } else {
        let nb = (l0 & 0x7f) as usize;
        if nb == 0 || nb > 4 || off + 2 + nb > d.len() { return None; }
        let mut v = 0usize; for i in 0..nb { v = (v << 8) | d[off + 2 + i] as usize; }
        (v, 2 + nb)
    };
    let cs = off + hdr; let ce = cs + len;
    if ce > d.len() { return None; }
    Some((tag, cs, ce, ce))
}
/// Walk the immediate children of the SEQUENCE/SET whose content is `[cs, ce)`.
pub fn der_children(d: &[u8], cs: usize, ce: usize) -> Vec<(u8, usize, usize)> {
    let mut out = Vec::new(); let mut o = cs;
    while o < ce { match der_tlv(d, o) { Some((t, s, e, n)) => { out.push((t, s, e)); o = n; } None => break } }
    out
}

// ── The abstract certificate (what the DER parse yields; what the fold consumes) ──────────────────
#[derive(Clone, Copy, PartialEq)]
pub enum SigAlg { Ed25519, EcdsaP256 }
#[derive(Clone)]
pub struct Cert {
    pub issuer: String,
    pub subject: String,
    pub subject_pubkey: Vec<u8>, // SPKI: 32B (ed25519) or 64B (P-256, x‖y)
    pub tbs: Vec<u8>,            // the TBSCertificate bytes (what the signature covers)
    pub sig: Vec<u8>,           // the signature (64B for both here)
    pub alg: SigAlg,
}

/// One link's friction check: `cert.sig` over `cert.tbs`, under the **issuer's** key. The one-cell probe.
fn verify_link(cert: &Cert, issuer_pubkey: &[u8]) -> bool {
    match cert.alg {
        SigAlg::Ed25519 => {
            if issuer_pubkey.len() != 32 || cert.sig.len() != 64 { return false; }
            let mut pk = [0u8; 32]; pk.copy_from_slice(issuer_pubkey);
            let mut s = [0u8; 64]; s.copy_from_slice(&cert.sig);
            ed25519_verify(&pk, &cert.tbs, &s)
        }
        SigAlg::EcdsaP256 => {
            if issuer_pubkey.len() != 64 || cert.sig.len() != 64 { return false; }
            let mut pk = [0u8; 64]; pk.copy_from_slice(issuer_pubkey);
            let mut s = [0u8; 64]; s.copy_from_slice(&cert.sig);
            ecdsa_p256_verify(&pk, &sha256(&cert.tbs), &s) // ECDSA signs the hash
        }
    }
}

/// **THE CHAIN-FOLD.** `chain = [leaf, …, root]`. Each cert is verified against the next cert's
/// (issuer's) public key; the root is verified against the `trust_anchor` key, and the issuer↔subject
/// names must link. Returns true (frictionless) iff **every** link intertwines — a single forged or
/// broken link is friction and the whole chain is rejected. This is `ThreatModel`: security is the
/// standing of every cell's equation, up the chain, decided one cell at a time. -/
pub fn verify_chain(chain: &[Cert], trust_anchor_pubkey: &[u8], trust_anchor_name: &str) -> bool {
    if chain.is_empty() { return false; }
    for i in 0..chain.len() {
        let (issuer_pk, issuer_name): (&[u8], &str) = if i + 1 < chain.len() {
            (&chain[i + 1].subject_pubkey, chain[i + 1].subject.as_str())
        } else {
            (trust_anchor_pubkey, trust_anchor_name)
        };
        if chain[i].issuer != issuer_name { return false; }        // the name linkage
        if !verify_link(&chain[i], issuer_pk) { return false; }    // friction at this cell → reject
    }
    true
}

/// Extract the first URI SubjectAltName (the SPIFFE ID) from an X.509-SVID DER.
pub fn extract_uri_san(cert: &[u8]) -> Option<String> {
    let needle = [0x06, 0x03, 0x55, 0x1d, 0x11]; // OID 2.5.29.17
    let pos = cert.windows(5).position(|w| w == needle)?;
    let mut o = pos + 5;
    if cert.get(o) == Some(&0x01) { o += 3; }         // skip optional critical BOOLEAN
    let (t, s, _e, _) = der_tlv(cert, o)?;
    if t != 0x04 { return None; }                     // extnValue OCTET STRING
    let (t2, s2, e2, _) = der_tlv(cert, s)?;
    if t2 != 0x30 { return None; }                    // GeneralNames SEQUENCE
    for (gt, gs, ge) in der_children(cert, s2, e2) {
        if gt == 0x86 { return String::from_utf8(cert[gs..ge].to_vec()).ok(); } // [6] URI
    }
    None
}

/// Validate an ed25519 X.509-SVID against a CA public key + a trust domain. Returns the SPIFFE ID iff
/// the CA signature verifies AND the ID is in `trust_domain`. The full SVID check, on our crypto.
pub fn verify_x509_svid(cert: &[u8], ca_pk: &[u8; 32], trust_domain: &str) -> Option<String> {
    let (_, cs, _ce, _) = der_tlv(cert, 0)?;          // Certificate SEQUENCE
    let (_, _tcs, tce, tnext) = der_tlv(cert, cs)?;   // tbsCertificate (first child)
    let tbs = &cert[cs..tce];                         // the exact bytes the CA signed
    let (_, _acs, _ace, anext) = der_tlv(cert, tnext)?; // signatureAlgorithm
    let (_, scs, sce, _) = der_tlv(cert, anext)?;     // signatureValue BIT STRING
    let sig_bytes = &cert[scs + 1..sce];              // skip the unused-bits byte
    if sig_bytes.len() != 64 { return None; }
    let mut sig = [0u8; 64]; sig.copy_from_slice(sig_bytes);
    if !crate::ed25519_verify(ca_pk, tbs, &sig) { return None; } // CA signature
    let id = extract_uri_san(cert)?;
    let td = id.strip_prefix("spiffe://")?.split('/').next()?;
    if td == trust_domain { Some(id) } else { None }
}
