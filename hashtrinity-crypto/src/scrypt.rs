//! scrypt (RFC 7914) — the memory-hard password KDF (age passphrase mode, Ethereum keystores, Tarsnap).
//! Salsa20/8 core → BlockMix → ROMix, wrapped in PBKDF2-HMAC-SHA256. Gated on the RFC 7914 known-answer.
#![allow(clippy::needless_range_loop, clippy::manual_memcpy)]
use crate::pbkdf2_sha256;

fn salsa20_8(b: &mut [u8; 64]) {
    let mut x = [0u32; 16];
    for i in 0..16 { x[i] = u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()); }
    let orig = x;
    let r = |a: u32, n: u32| a.rotate_left(n);
    for _ in 0..4 {
        // columns
        x[4] ^= r(x[0].wrapping_add(x[12]), 7); x[8] ^= r(x[4].wrapping_add(x[0]), 9);
        x[12] ^= r(x[8].wrapping_add(x[4]), 13); x[0] ^= r(x[12].wrapping_add(x[8]), 18);
        x[9] ^= r(x[5].wrapping_add(x[1]), 7); x[13] ^= r(x[9].wrapping_add(x[5]), 9);
        x[1] ^= r(x[13].wrapping_add(x[9]), 13); x[5] ^= r(x[1].wrapping_add(x[13]), 18);
        x[14] ^= r(x[10].wrapping_add(x[6]), 7); x[2] ^= r(x[14].wrapping_add(x[10]), 9);
        x[6] ^= r(x[2].wrapping_add(x[14]), 13); x[10] ^= r(x[6].wrapping_add(x[2]), 18);
        x[3] ^= r(x[15].wrapping_add(x[11]), 7); x[7] ^= r(x[3].wrapping_add(x[15]), 9);
        x[11] ^= r(x[7].wrapping_add(x[3]), 13); x[15] ^= r(x[11].wrapping_add(x[7]), 18);
        // rows
        x[1] ^= r(x[0].wrapping_add(x[3]), 7); x[2] ^= r(x[1].wrapping_add(x[0]), 9);
        x[3] ^= r(x[2].wrapping_add(x[1]), 13); x[0] ^= r(x[3].wrapping_add(x[2]), 18);
        x[6] ^= r(x[5].wrapping_add(x[4]), 7); x[7] ^= r(x[6].wrapping_add(x[5]), 9);
        x[4] ^= r(x[7].wrapping_add(x[6]), 13); x[5] ^= r(x[4].wrapping_add(x[7]), 18);
        x[11] ^= r(x[10].wrapping_add(x[9]), 7); x[8] ^= r(x[11].wrapping_add(x[10]), 9);
        x[9] ^= r(x[8].wrapping_add(x[11]), 13); x[10] ^= r(x[9].wrapping_add(x[8]), 18);
        x[12] ^= r(x[15].wrapping_add(x[14]), 7); x[13] ^= r(x[12].wrapping_add(x[15]), 9);
        x[14] ^= r(x[13].wrapping_add(x[12]), 13); x[15] ^= r(x[14].wrapping_add(x[13]), 18);
    }
    for i in 0..16 { b[i * 4..i * 4 + 4].copy_from_slice(&x[i].wrapping_add(orig[i]).to_le_bytes()); }
}

fn block_mix(b: &[u8], r: usize) -> Vec<u8> {
    let mut x = [0u8; 64]; x.copy_from_slice(&b[(2 * r - 1) * 64..]);
    let mut out = vec![0u8; 128 * r];
    for i in 0..2 * r {
        for k in 0..64 { x[k] ^= b[i * 64 + k]; }
        salsa20_8(&mut x);
        // even i -> first half, odd i -> second half
        let dst = if i % 2 == 0 { (i / 2) * 64 } else { (r + i / 2) * 64 };
        out[dst..dst + 64].copy_from_slice(&x);
    }
    out
}

fn ro_mix(b: &mut [u8], r: usize, n: usize) {
    let mut v = vec![0u8; 128 * r * n];
    let mut x = b.to_vec();
    for i in 0..n { v[i * 128 * r..(i + 1) * 128 * r].copy_from_slice(&x); x = block_mix(&x, r); }
    for _ in 0..n {
        // integerify: last 64-byte block, first u32 (LE) mod N
        let j = u32::from_le_bytes(x[(2 * r - 1) * 64..(2 * r - 1) * 64 + 4].try_into().unwrap()) as usize % n;
        for k in 0..128 * r { x[k] ^= v[j * 128 * r + k]; }
        x = block_mix(&x, r);
    }
    b.copy_from_slice(&x);
}

/// scrypt (RFC 7914). `n` = CPU/memory cost (power of two), `r` = block size, `p` = parallelism.
pub fn scrypt(password: &[u8], salt: &[u8], n: usize, r: usize, p: usize, dk_len: usize) -> Vec<u8> {
    let mut b = pbkdf2_sha256(password, salt, 1, p * 128 * r);
    for i in 0..p { ro_mix(&mut b[i * 128 * r..(i + 1) * 128 * r], r, n); }
    pbkdf2_sha256(password, &b, 1, dk_len)
}
