//! BLAKE2b (RFC 7693) — the ARX hash used by WireGuard, argon2, libsodium. The compression `G` fold,
//! 12 rounds, 128-byte blocks. Same "fold the merge over blocks" shape as the SHA family, different
//! round. Gated on RFC 7693 known-answers. Zero-dep.
#![allow(clippy::needless_range_loop)]

const IV: [u64; 8] = [
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
    0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
];
const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x); v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]); v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y); v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]); v[b] = (v[b] ^ v[c]).rotate_right(63);
}
fn compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0u64; 16];
    for i in 0..16 { m[i] = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap()); }
    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= t as u64; v[13] ^= (t >> 64) as u64;
    if last { v[14] = !v[14]; }
    for r in 0..12 {
        let s = SIGMA[r];
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for i in 0..8 { h[i] ^= v[i] ^ v[i + 8]; }
}

/// BLAKE2b with a configurable output length (1..=64), no key. RFC 7693.
pub fn blake2b(msg: &[u8], out_len: usize) -> Vec<u8> {
    let mut h = IV;
    h[0] ^= 0x0101_0000 | out_len as u64; // param block: no key, out_len bytes
    let mut t: u128 = 0;
    let full = if msg.is_empty() { 0 } else { (msg.len() - 1) / 128 };
    for i in 0..full {
        t += 128;
        compress(&mut h, msg[i * 128..i * 128 + 128].try_into().unwrap(), t, false);
    }
    let mut last = [0u8; 128];
    let rem = &msg[full * 128..];
    last[..rem.len()].copy_from_slice(rem);
    t += rem.len() as u128;
    compress(&mut h, &last, t, true);
    let mut out = Vec::with_capacity(out_len);
    for w in &h { out.extend_from_slice(&w.to_le_bytes()); }
    out.truncate(out_len);
    out
}
/// BLAKE2b-512 (the default full-length digest).
pub fn blake2b512(msg: &[u8]) -> [u8; 64] { let mut o = [0u8; 64]; o.copy_from_slice(&blake2b(msg, 64)); o }
