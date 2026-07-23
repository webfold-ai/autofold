//! AES-128/256-GCM (FIPS 197 + SP 800-38D) — the TLS record cipher, and (128-bit) the HPKE
//! ciphersuite ODoH (RFC 9230) needs. AES block (the S-box = GF(2⁸) inverse + affine, computed
//! not transcribed), CTR keystream (the XOR-fold), GHASH (GF(2¹²⁸)) — one block core, one GCM
//! core, parameterized only by the key-schedule length (`encrypt_block`/`gcm_core`/`gcm_tag` take
//! `&[u32]` and read the round count off it, so 128 and 256 share every line past key expansion).
//! Encrypt-then-authenticate; decrypt verifies the tag BEFORE returning (integrity at the cell).
//! Gated on NIST GCM test vectors. Zero-dep outside `hashtrinity`.
#![allow(clippy::needless_range_loop)]
use std::sync::OnceLock;

// ── GF(2⁸) for AES ────────────────────────────────────────────────────────────────────────────────
fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 { if b & 1 != 0 { p ^= a; } let hi = a & 0x80; a <<= 1; if hi != 0 { a ^= 0x1b; } b >>= 1; }
    p
}
fn sbox() -> &'static [u8; 256] {
    static S: OnceLock<[u8; 256]> = OnceLock::new();
    S.get_or_init(|| {
        let mut inv = [0u8; 256];
        for a in 1..256u16 { for b in 1..256u16 { if gmul(a as u8, b as u8) == 1 { inv[a as usize] = b as u8; break; } } }
        let mut s = [0u8; 256];
        for i in 0..256 { let x = inv[i]; s[i] = x ^ x.rotate_left(1) ^ x.rotate_left(2) ^ x.rotate_left(3) ^ x.rotate_left(4) ^ 0x63; }
        s
    })
}

// ── AES-256 key schedule + block encrypt ──────────────────────────────────────────────────────────
// `pub(crate)`: the raw block cipher is the shared primitive `aes_ctr` (plain CTR, no AEAD) reuses
// rather than re-deriving its own S-box/key-schedule copy — one AES-256 core, two modes on top.
pub(crate) fn expand256(key: &[u8; 32]) -> [u32; 60] {
    let s = sbox();
    let subword = |w: u32| { let b = w.to_be_bytes(); u32::from_be_bytes([s[b[0] as usize], s[b[1] as usize], s[b[2] as usize], s[b[3] as usize]]) };
    let rcon = [0x01000000u32, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000];
    let mut w = [0u32; 60];
    for i in 0..8 { w[i] = u32::from_be_bytes([key[4*i], key[4*i+1], key[4*i+2], key[4*i+3]]); }
    for i in 8..60 {
        let mut t = w[i - 1];
        if i % 8 == 0 { t = subword(t.rotate_left(8)) ^ rcon[i / 8 - 1]; }
        else if i % 8 == 4 { t = subword(t); }
        w[i] = w[i - 8] ^ t;
    }
    w
}
/// AES-128 key schedule (Nk=4, Nr=10, 44 round-key words) — the ODoH/HPKE ciphersuite. Same
/// S-box/rotword/subword machinery as `expand256`, only the trigger period (every 4 words, not
/// every 8) and the rcon table (10 rounds' worth) differ.
pub(crate) fn expand128(key: &[u8; 16]) -> [u32; 44] {
    let s = sbox();
    let subword = |w: u32| { let b = w.to_be_bytes(); u32::from_be_bytes([s[b[0] as usize], s[b[1] as usize], s[b[2] as usize], s[b[3] as usize]]) };
    let rcon = [0x01000000u32, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000, 0x80000000, 0x1b000000, 0x36000000];
    let mut w = [0u32; 44];
    for i in 0..4 { w[i] = u32::from_be_bytes([key[4*i], key[4*i+1], key[4*i+2], key[4*i+3]]); }
    for i in 4..44 {
        let mut t = w[i - 1];
        if i % 4 == 0 { t = subword(t.rotate_left(8)) ^ rcon[i / 4 - 1]; }
        w[i] = w[i - 4] ^ t;
    }
    w
}
fn add_rk(st: &mut [u8; 16], w: &[u32]) { for c in 0..4 { let b = w[c].to_be_bytes(); for r in 0..4 { st[4*c+r] ^= b[r]; } } }
fn sub_bytes(st: &mut [u8; 16]) { let s = sbox(); for x in st.iter_mut() { *x = s[*x as usize]; } }
fn shift_rows(st: &mut [u8; 16]) { let o = *st; for c in 0..4 { for r in 0..4 { st[4*c + r] = o[4*((c + r) % 4) + r]; } } }
fn mix_cols(st: &mut [u8; 16]) {
    for c in 0..4 {
        let (a0, a1, a2, a3) = (st[4*c], st[4*c+1], st[4*c+2], st[4*c+3]);
        st[4*c]   = gmul(a0, 2) ^ gmul(a1, 3) ^ a2 ^ a3;
        st[4*c+1] = a0 ^ gmul(a1, 2) ^ gmul(a2, 3) ^ a3;
        st[4*c+2] = a0 ^ a1 ^ gmul(a2, 2) ^ gmul(a3, 3);
        st[4*c+3] = gmul(a0, 3) ^ a1 ^ a2 ^ gmul(a3, 2);
    }
}
/// AES block encrypt — Nr (10 for AES-128, 14 for AES-256) read off the schedule length
/// (`w.len() = 4*(Nr+1)`), so this one loop serves both `expand128` and `expand256`.
pub(crate) fn encrypt_block(w: &[u32], inp: &[u8; 16]) -> [u8; 16] {
    let nr = w.len() / 4 - 1;
    let mut st = *inp;
    add_rk(&mut st, &w[0..4]);
    for round in 1..nr { sub_bytes(&mut st); shift_rows(&mut st); mix_cols(&mut st); add_rk(&mut st, &w[round*4..round*4+4]); }
    sub_bytes(&mut st); shift_rows(&mut st); add_rk(&mut st, &w[nr*4..nr*4+4]);
    st
}

fn inv_sbox() -> &'static [u8; 256] { static IS: OnceLock<[u8; 256]> = OnceLock::new(); IS.get_or_init(|| { let s = sbox(); let mut is = [0u8; 256]; for i in 0..256 { is[s[i] as usize] = i as u8; } is }) }
fn inv_sub_bytes(st: &mut [u8; 16]) { let s = inv_sbox(); for x in st.iter_mut() { *x = s[*x as usize]; } }
fn inv_shift_rows(st: &mut [u8; 16]) { let o = *st; for c in 0..4 { for r in 0..4 { st[4 * c + r] = o[4 * ((c + 4 - r) % 4) + r]; } } }
fn inv_mix_cols(st: &mut [u8; 16]) {
    for c in 0..4 {
        let (a0, a1, a2, a3) = (st[4 * c], st[4 * c + 1], st[4 * c + 2], st[4 * c + 3]);
        st[4 * c] = gmul(a0, 0x0e) ^ gmul(a1, 0x0b) ^ gmul(a2, 0x0d) ^ gmul(a3, 0x09);
        st[4 * c + 1] = gmul(a0, 0x09) ^ gmul(a1, 0x0e) ^ gmul(a2, 0x0b) ^ gmul(a3, 0x0d);
        st[4 * c + 2] = gmul(a0, 0x0d) ^ gmul(a1, 0x09) ^ gmul(a2, 0x0e) ^ gmul(a3, 0x0b);
        st[4 * c + 3] = gmul(a0, 0x0b) ^ gmul(a1, 0x0d) ^ gmul(a2, 0x09) ^ gmul(a3, 0x0e);
    }
}
/// AES block decrypt — the inverse cipher (used by CBC). Nr read off the schedule length.
pub(crate) fn decrypt_block(w: &[u32], inp: &[u8; 16]) -> [u8; 16] {
    let nr = w.len() / 4 - 1;
    let mut st = *inp;
    add_rk(&mut st, &w[nr * 4..nr * 4 + 4]);
    inv_shift_rows(&mut st); inv_sub_bytes(&mut st);
    for round in (1..nr).rev() { add_rk(&mut st, &w[round * 4..round * 4 + 4]); inv_mix_cols(&mut st); inv_shift_rows(&mut st); inv_sub_bytes(&mut st); }
    add_rk(&mut st, &w[0..4]);
    st
}
pub(crate) fn expand128_w(key: &[u8; 16]) -> [u32; 44] { expand128(key) }
pub(crate) fn expand256_w(key: &[u8; 32]) -> [u32; 60] { expand256(key) }

// ── GHASH (GF(2¹²⁸)) + GCM ────────────────────────────────────────────────────────────────────────
fn gcm_mul(x: &[u8; 16], y: &[u8; 16]) -> [u8; 16] {
    let mut z = [0u8; 16]; let mut v = *y;
    for i in 0..128 {
        if (x[i / 8] >> (7 - (i % 8))) & 1 == 1 { for j in 0..16 { z[j] ^= v[j]; } }
        let lsb = v[15] & 1;
        for j in (1..16).rev() { v[j] = (v[j] >> 1) | (v[j - 1] << 7); }
        v[0] >>= 1;
        if lsb == 1 { v[0] ^= 0xe1; }
    }
    z
}
fn ghash(h: &[u8; 16], data: &[u8]) -> [u8; 16] {
    let mut y = [0u8; 16];
    for chunk in data.chunks(16) {
        let mut blk = [0u8; 16]; blk[..chunk.len()].copy_from_slice(chunk);
        for j in 0..16 { y[j] ^= blk[j]; }
        y = gcm_mul(&y, h);
    }
    y
}
fn inc32(ctr: &mut [u8; 16]) { for i in (12..16).rev() { ctr[i] = ctr[i].wrapping_add(1); if ctr[i] != 0 { break; } } }

fn gcm_core(w: &[u32], iv: &[u8; 12], input: &[u8]) -> (Vec<u8>, [u8; 16]) {
    let h = encrypt_block(w, &[0u8; 16]);
    let mut j0 = [0u8; 16]; j0[..12].copy_from_slice(iv); j0[15] = 1;
    let mut out = Vec::with_capacity(input.len());
    let mut ctr = j0;
    for chunk in input.chunks(16) { inc32(&mut ctr); let ks = encrypt_block(w, &ctr); for (i, &b) in chunk.iter().enumerate() { out.push(b ^ ks[i]); } }
    (out, h) // caller GHASHes over the ciphertext (enc) or the input ciphertext (dec)
    // note: for GCM, GHASH is always over the CIPHERTEXT
}
/// AES-256-GCM encrypt: `(ciphertext, 16-byte tag)`.
pub fn aes256_gcm_encrypt(key: &[u8; 32], iv: &[u8; 12], pt: &[u8], aad: &[u8]) -> (Vec<u8>, [u8; 16]) {
    let w = expand256(key);
    let (ct, h) = gcm_core(&w, iv, pt);
    let tag = gcm_tag(&w, iv, &h, &ct, aad);
    (ct, tag)
}
/// AES-256-GCM decrypt: verifies the tag first, returns `None` on tamper (integrity at the cell).
pub fn aes256_gcm_decrypt(key: &[u8; 32], iv: &[u8; 12], ct: &[u8], tag: &[u8; 16], aad: &[u8]) -> Option<Vec<u8>> {
    let w = expand256(key);
    let h = encrypt_block(&w, &[0u8; 16]);
    let expect = gcm_tag(&w, iv, &h, ct, aad);
    let mut d = 0u8; for i in 0..16 { d |= expect[i] ^ tag[i]; }
    if d != 0 { return None; } // tamper → refuse
    let (pt, _) = gcm_core(&w, iv, ct);
    Some(pt)
}
/// AES-128-GCM encrypt: `(ciphertext, 16-byte tag)` — the ODoH/HPKE ciphersuite.
pub fn aes128_gcm_encrypt(key: &[u8; 16], iv: &[u8; 12], pt: &[u8], aad: &[u8]) -> (Vec<u8>, [u8; 16]) {
    let w = expand128(key);
    let (ct, h) = gcm_core(&w, iv, pt);
    let tag = gcm_tag(&w, iv, &h, &ct, aad);
    (ct, tag)
}
/// AES-128-GCM decrypt: verifies the tag first, returns `None` on tamper (integrity at the cell).
pub fn aes128_gcm_decrypt(key: &[u8; 16], iv: &[u8; 12], ct: &[u8], tag: &[u8; 16], aad: &[u8]) -> Option<Vec<u8>> {
    let w = expand128(key);
    let h = encrypt_block(&w, &[0u8; 16]);
    let expect = gcm_tag(&w, iv, &h, ct, aad);
    let mut d = 0u8; for i in 0..16 { d |= expect[i] ^ tag[i]; }
    if d != 0 { return None; }
    let (pt, _) = gcm_core(&w, iv, ct);
    Some(pt)
}
fn gcm_tag(w: &[u32], iv: &[u8; 12], h: &[u8; 16], ct: &[u8], aad: &[u8]) -> [u8; 16] {
    let mut g = Vec::new();
    g.extend_from_slice(aad); while g.len() % 16 != 0 { g.push(0); }
    g.extend_from_slice(ct); while g.len() % 16 != 0 { g.push(0); }
    g.extend_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
    g.extend_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
    let s = ghash(h, &g);
    let mut j0 = [0u8; 16]; j0[..12].copy_from_slice(iv); j0[15] = 1;
    let ej0 = encrypt_block(w, &j0);
    let mut tag = [0u8; 16]; for i in 0..16 { tag[i] = s[i] ^ ej0[i]; }
    tag
}

#[doc(hidden)]
pub fn _block256(key: &[u8; 32], blk: &[u8; 16]) -> [u8; 16] { encrypt_block(&expand256(key), blk) }

/// AES-128 single-block ECB encrypt — the QUIC AES header-protection cipher (RFC 9001 §5.4.3).
pub fn aes128_ecb_block(key: &[u8; 16], block: &[u8; 16]) -> [u8; 16] { encrypt_block(&expand128(key), block) }
/// AES-256 single-block ECB encrypt — QUIC AES-256 header protection.
pub fn aes256_ecb_block(key: &[u8; 32], block: &[u8; 16]) -> [u8; 16] { encrypt_block(&expand256(key), block) }
