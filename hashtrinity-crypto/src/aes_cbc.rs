//! AES-CBC + PKCS#7 (still in TLS 1.2, disk encryption, PBES2, lots of legacy). Reuses the block
//! cipher from `aes_gcm` (forward for encrypt, the inverse cipher for decrypt). Gated vs openssl.
use crate::aes_gcm::{decrypt_block, encrypt_block, expand128_w, expand256_w};

fn cbc_encrypt(w: &[u32], iv: &[u8; 16], pt: &[u8]) -> Vec<u8> {
    let pad = 16 - (pt.len() % 16);
    let mut data = pt.to_vec();
    data.extend(core::iter::repeat(pad as u8).take(pad)); // PKCS#7
    let mut prev = *iv;
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(16) {
        let mut blk = [0u8; 16]; blk.copy_from_slice(chunk);
        for i in 0..16 { blk[i] ^= prev[i]; }
        let ct = encrypt_block(w, &blk);
        out.extend_from_slice(&ct);
        prev = ct;
    }
    out
}
fn cbc_decrypt(w: &[u32], iv: &[u8; 16], ct: &[u8]) -> Option<Vec<u8>> {
    if ct.is_empty() || ct.len() % 16 != 0 { return None; }
    let mut prev = *iv;
    let mut out = Vec::with_capacity(ct.len());
    for chunk in ct.chunks(16) {
        let mut blk = [0u8; 16]; blk.copy_from_slice(chunk);
        let mut pt = decrypt_block(w, &blk);
        for i in 0..16 { pt[i] ^= prev[i]; }
        out.extend_from_slice(&pt);
        prev = blk;
    }
    let pad = *out.last()? as usize; // strip PKCS#7
    if pad == 0 || pad > 16 || pad > out.len() { return None; }
    if out[out.len() - pad..].iter().any(|&b| b as usize != pad) { return None; }
    out.truncate(out.len() - pad);
    Some(out)
}

/// AES-128-CBC encrypt with PKCS#7 padding.
pub fn aes128_cbc_encrypt(key: &[u8; 16], iv: &[u8; 16], pt: &[u8]) -> Vec<u8> { cbc_encrypt(&expand128_w(key), iv, pt) }
/// AES-128-CBC decrypt + PKCS#7 unpad (None on bad padding).
pub fn aes128_cbc_decrypt(key: &[u8; 16], iv: &[u8; 16], ct: &[u8]) -> Option<Vec<u8>> { cbc_decrypt(&expand128_w(key), iv, ct) }
/// AES-256-CBC encrypt with PKCS#7 padding.
pub fn aes256_cbc_encrypt(key: &[u8; 32], iv: &[u8; 16], pt: &[u8]) -> Vec<u8> { cbc_encrypt(&expand256_w(key), iv, pt) }
/// AES-256-CBC decrypt + PKCS#7 unpad.
pub fn aes256_cbc_decrypt(key: &[u8; 32], iv: &[u8; 16], ct: &[u8]) -> Option<Vec<u8>> { cbc_decrypt(&expand256_w(key), iv, ct) }
