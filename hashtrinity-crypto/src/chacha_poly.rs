//! ChaCha20-Poly1305 (RFC 8439) — the framework-native AEAD. ChaCha20 is the ARX keystream fold;
//! **Poly1305 is the B/U accumulator** (`HashTrinity.fuse` in information form: `h = (h+block)·r mod
//! 2¹³⁰−5`, the Horner fold), and its tag check is `integrity_decided_at_the_cell` — the same object
//! as SangSec's one-time MAC. Encrypt-then-MAC; decrypt verifies before returning. Gated on RFC 8439.
#![allow(clippy::needless_range_loop)]

// ── ChaCha20 (RFC 8439 §2.3): the ARX quarter-round fold ───────────────────────────────────────────
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(7);
}
fn chacha_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut s = [0u32; 16];
    s[0] = 0x61707865; s[1] = 0x3320646e; s[2] = 0x79622d32; s[3] = 0x6b206574;
    for i in 0..8 { s[4 + i] = u32::from_le_bytes(key[4*i..4*i+4].try_into().unwrap()); }
    s[12] = counter;
    for i in 0..3 { s[13 + i] = u32::from_le_bytes(nonce[4*i..4*i+4].try_into().unwrap()); }
    let init = s;
    for _ in 0..10 {
        qr(&mut s, 0, 4, 8, 12); qr(&mut s, 1, 5, 9, 13); qr(&mut s, 2, 6, 10, 14); qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15); qr(&mut s, 1, 6, 11, 12); qr(&mut s, 2, 7, 8, 13); qr(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 { out[4*i..4*i+4].copy_from_slice(&s[i].wrapping_add(init[i]).to_le_bytes()); }
    out
}
fn chacha20(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for (blk, chunk) in data.chunks(64).enumerate() {
        let ks = chacha_block(key, counter + blk as u32, nonce);
        for (i, &b) in chunk.iter().enumerate() { out.push(b ^ ks[i]); }
    }
    out
}

// ── Poly1305 (RFC 8439 §2.5): the B/U ACCUMULATOR — `h = (h+block)·r mod 2¹³⁰−5`, Horner ────────────
fn poly1305(key: &[u8; 32], m: &[u8]) -> [u8; 16] {
    let ld = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let (t0, t1, t2, t3) = (ld(&key[0..]), ld(&key[4..]), ld(&key[8..]), ld(&key[12..]));
    // r, clamped, in 5×26-bit limbs
    let r0 = (t0) & 0x3ffffff;
    let r1 = ((t0 >> 26) | (t1 << 6)) & 0x3ffff03;
    let r2 = ((t1 >> 20) | (t2 << 12)) & 0x3ffc0ff;
    let r3 = ((t2 >> 14) | (t3 << 18)) & 0x3f03fff;
    let r4 = (t3 >> 8) & 0x00fffff;
    let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);
    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u32, 0u32, 0u32, 0u32, 0u32);
    let mut i = 0;
    while i < m.len() {
        let n = (m.len() - i).min(16);
        let mut blk = [0u8; 17];
        blk[..n].copy_from_slice(&m[i..i + n]);
        blk[n] = 1; // the terminating 1 bit (full block ⇒ bit 2¹²⁸; partial ⇒ after byte n)
        let (b0, b1, b2, b3) = (ld(&blk[0..]), ld(&blk[4..]), ld(&blk[8..]), ld(&blk[12..]));
        h0 += b0 & 0x3ffffff;
        h1 += ((b0 >> 26) | (b1 << 6)) & 0x3ffffff;
        h2 += ((b1 >> 20) | (b2 << 12)) & 0x3ffffff;
        h3 += ((b2 >> 14) | (b3 << 18)) & 0x3ffffff;
        h4 += (b3 >> 8) | ((blk[16] as u32) << 24);
        // h = (h * r) mod 2¹³⁰−5 — the accumulator merge
        let d0 = h0 as u64 * r0 as u64 + h1 as u64 * s4 as u64 + h2 as u64 * s3 as u64 + h3 as u64 * s2 as u64 + h4 as u64 * s1 as u64;
        let d1 = h0 as u64 * r1 as u64 + h1 as u64 * r0 as u64 + h2 as u64 * s4 as u64 + h3 as u64 * s3 as u64 + h4 as u64 * s2 as u64;
        let d2 = h0 as u64 * r2 as u64 + h1 as u64 * r1 as u64 + h2 as u64 * r0 as u64 + h3 as u64 * s4 as u64 + h4 as u64 * s3 as u64;
        let d3 = h0 as u64 * r3 as u64 + h1 as u64 * r2 as u64 + h2 as u64 * r1 as u64 + h3 as u64 * r0 as u64 + h4 as u64 * s4 as u64;
        let d4 = h0 as u64 * r4 as u64 + h1 as u64 * r3 as u64 + h2 as u64 * r2 as u64 + h3 as u64 * r1 as u64 + h4 as u64 * r0 as u64;
        let mut c = d0 >> 26; h0 = (d0 as u32) & 0x3ffffff;
        let d1 = d1 + c; c = d1 >> 26; h1 = (d1 as u32) & 0x3ffffff;
        let d2 = d2 + c; c = d2 >> 26; h2 = (d2 as u32) & 0x3ffffff;
        let d3 = d3 + c; c = d3 >> 26; h3 = (d3 as u32) & 0x3ffffff;
        let d4 = d4 + c; c = d4 >> 26; h4 = (d4 as u32) & 0x3ffffff;
        h0 += (c as u32) * 5; c = (h0 >> 26) as u64; h0 &= 0x3ffffff; h1 += c as u32;
        i += n;
    }
    // final carry
    let mut c = h1 >> 26; h1 &= 0x3ffffff; h2 += c;
    c = h2 >> 26; h2 &= 0x3ffffff; h3 += c;
    c = h3 >> 26; h3 &= 0x3ffffff; h4 += c;
    c = h4 >> 26; h4 &= 0x3ffffff; h0 += c * 5;
    c = h0 >> 26; h0 &= 0x3ffffff; h1 += c;
    // compute h - p (p = 2¹³⁰-5): g = h + 5, if g ≥ 2¹³⁰ then h = g mod 2¹³⁰
    let mut g0 = h0.wrapping_add(5); c = g0 >> 26; g0 &= 0x3ffffff;
    let mut g1 = h1 + c; c = g1 >> 26; g1 &= 0x3ffffff;
    let mut g2 = h2 + c; c = g2 >> 26; g2 &= 0x3ffffff;
    let mut g3 = h3 + c; c = g3 >> 26; g3 &= 0x3ffffff;
    let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);
    let mask = (g4 >> 31).wrapping_sub(1); // if g4 didn't borrow, use g
    let nmask = !mask;
    h0 = (h0 & nmask) | (g0 & mask);
    h1 = (h1 & nmask) | (g1 & mask);
    h2 = (h2 & nmask) | (g2 & mask);
    h3 = (h3 & nmask) | (g3 & mask);
    h4 = (h4 & nmask) | (g4 & mask);
    // serialize h (mod 2¹²⁸) + s
    let f0 = (h0 | (h1 << 26)) as u64;
    let f1 = ((h1 >> 6) | (h2 << 20)) as u64;
    let f2 = ((h2 >> 12) | (h3 << 14)) as u64;
    let f3 = ((h3 >> 18) | (h4 << 8)) as u64;
    let s0 = u32::from_le_bytes(key[16..20].try_into().unwrap()) as u64;
    let s1v = u32::from_le_bytes(key[20..24].try_into().unwrap()) as u64;
    let s2v = u32::from_le_bytes(key[24..28].try_into().unwrap()) as u64;
    let s3v = u32::from_le_bytes(key[28..32].try_into().unwrap()) as u64;
    let mut t = [0u32; 4];
    let mut acc = f0 + s0; t[0] = acc as u32; acc >>= 32;
    acc += f1 + s1v; t[1] = acc as u32; acc >>= 32;
    acc += f2 + s2v; t[2] = acc as u32; acc >>= 32;
    acc += f3 + s3v; t[3] = acc as u32;
    let mut tag = [0u8; 16];
    for i in 0..4 { tag[4*i..4*i+4].copy_from_slice(&t[i].to_le_bytes()); }
    tag
}

fn poly_key(key: &[u8; 32], nonce: &[u8; 12]) -> [u8; 32] {
    let b = chacha_block(key, 0, nonce); let mut k = [0u8; 32]; k.copy_from_slice(&b[..32]); k
}
fn aead_mac(otk: &[u8; 32], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut m = Vec::new();
    m.extend_from_slice(aad); while m.len() % 16 != 0 { m.push(0); }
    m.extend_from_slice(ct); while m.len() % 16 != 0 { m.push(0); }
    m.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    m.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    poly1305(otk, &m)
}
/// ChaCha20-Poly1305 encrypt → `(ciphertext, 16-byte tag)`.
pub fn chacha20poly1305_encrypt(key: &[u8; 32], nonce: &[u8; 12], pt: &[u8], aad: &[u8]) -> (Vec<u8>, [u8; 16]) {
    let ct = chacha20(key, 1, nonce, pt);
    let tag = aead_mac(&poly_key(key, nonce), aad, &ct);
    (ct, tag)
}
/// ChaCha20-Poly1305 decrypt — verifies the tag first (None on tamper).
pub fn chacha20poly1305_decrypt(key: &[u8; 32], nonce: &[u8; 12], ct: &[u8], tag: &[u8; 16], aad: &[u8]) -> Option<Vec<u8>> {
    let expect = aead_mac(&poly_key(key, nonce), aad, ct);
    let mut d = 0u8; for i in 0..16 { d |= expect[i] ^ tag[i]; }
    if d != 0 { return None; }
    Some(chacha20(key, 1, nonce, ct))
}

/// The bare ChaCha20 block (RFC 8439 §2.3) — one keystream sample at a coordinate (`Table.get` on the
/// keystream). QUIC header protection reads exactly this: no AEAD, no Poly1305, just the block.
pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    chacha_block(key, counter, nonce)
}
