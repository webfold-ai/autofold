//! AES-256-CTR (raw, no AEAD) — the bare counter-mode stream cipher: a 128-bit big-endian counter
//! block that STARTS AT THE IV and increments as one 128-bit integer across all 16 bytes (the
//! `ctr::Ctr128BE<Aes256>` convention Ansible Vault and the Python `cryptography` library's
//! `modes.CTR(iv)` both use). This is NOT GCM's internal counter (`aes_gcm::inc32`, which fixes a
//! 96-bit IV and rolls only the last 4 bytes) — different construction, same AES-256 block core.
//! Symmetric: the same call encrypts or decrypts (XOR with the keystream).

use crate::aes_gcm::{encrypt_block, expand256};

fn inc128(ctr: &mut [u8; 16]) {
    for byte in ctr.iter_mut().rev() {
        *byte = byte.wrapping_add(1);
        if *byte != 0 {
            break;
        }
    }
}

/// XOR `data` with the AES-256-CTR keystream, counter starting at `iv`. Same operation encrypts
/// or decrypts.
pub fn aes256_ctr(key: &[u8; 32], iv: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let w = expand256(key);
    let mut ctr = *iv;
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(16) {
        let ks = encrypt_block(&w, &ctr);
        out.extend(chunk.iter().zip(ks.iter()).map(|(b, k)| b ^ k));
        inc128(&mut ctr);
    }
    out
}
