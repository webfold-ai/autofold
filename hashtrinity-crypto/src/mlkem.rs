//! ML-KEM-768 (FIPS 203) — the post-quantum KEM now shipping in TLS 1.3's `X25519MLKEM768` hybrid.
//! Genuinely new machinery vs the rest of the crate: lattice arithmetic in R_q = Z₃₃₂₉[X]/(X²⁵⁶+1),
//! the NTT, CBD sampling, and the Fujisaki–Okamoto transform. Hashing is SHA3/SHAKE (this crate's
//! keccak). Gated against openssl's ML-KEM-768 (interop, both directions). Zero-dep.
#![allow(clippy::needless_range_loop)]
use crate::keccak::{sha3_256, sha3_512, shake128, shake256};
use std::sync::OnceLock;

const N: usize = 256;
const Q: i32 = 3329;
const K: usize = 3; // ML-KEM-768
const ETA1: usize = 2;
const ETA2: usize = 2;
const DU: usize = 10;
const DV: usize = 4;
type Poly = [i32; N];

fn modq(x: i32) -> i32 { let r = x % Q; if r < 0 { r + Q } else { r } }
fn pow_mod(b: i64, mut e: u32) -> i32 { let mut r = 1i64; let mut base = b % Q as i64; while e > 0 { if e & 1 == 1 { r = r * base % Q as i64; } base = base * base % Q as i64; e >>= 1; } r as i32 }
fn bitrev7(x: usize) -> usize { let mut r = 0; for i in 0..7 { r |= ((x >> i) & 1) << (6 - i); } r }
fn tables() -> &'static ([i32; 128], [i32; 128]) {
    static T: OnceLock<([i32; 128], [i32; 128])> = OnceLock::new();
    T.get_or_init(|| { let mut z = [0i32; 128]; let mut g = [0i32; 128]; for i in 0..128 { let br = bitrev7(i) as u32; z[i] = pow_mod(17, br); g[i] = pow_mod(17, 2 * br + 1); } (z, g) })
}

fn ntt(f: &mut Poly) {
    let (z, _) = tables();
    let mut i = 1; let mut len = 128;
    while len >= 2 {
        let mut start = 0;
        while start < N {
            let zeta = z[i]; i += 1;
            for j in start..start + len { let t = modq(zeta * f[j + len]); f[j + len] = modq(f[j] - t); f[j] = modq(f[j] + t); }
            start += 2 * len;
        }
        len >>= 1;
    }
}
fn intt(f: &mut Poly) {
    let (z, _) = tables();
    let mut i = 127; let mut len = 2;
    while len <= 128 {
        let mut start = 0;
        while start < N {
            let zeta = z[i]; i -= 1;
            for j in start..start + len { let t = f[j]; f[j] = modq(t + f[j + len]); f[j + len] = modq(zeta * (f[j + len] - t)); }
            start += 2 * len;
        }
        len <<= 1;
    }
    for x in f.iter_mut() { *x = modq(*x * 3303); } // 128⁻¹ mod q
}
fn mul_ntts(f: &Poly, g: &Poly) -> Poly {
    let (_, gam) = tables();
    let mut h = [0i32; N];
    for i in 0..128 {
        let (a0, a1, b0, b1) = (f[2 * i], f[2 * i + 1], g[2 * i], g[2 * i + 1]);
        h[2 * i] = modq(modq(a0 * b0) + modq(modq(a1 * b1) * gam[i]));
        h[2 * i + 1] = modq(a0 * b1 + a1 * b0);
    }
    h
}
fn padd(a: &Poly, b: &Poly) -> Poly { let mut r = [0i32; N]; for i in 0..N { r[i] = modq(a[i] + b[i]); } r }

fn cbd(bytes: &[u8], eta: usize) -> Poly {
    let bit = |i: usize| ((bytes[i / 8] >> (i % 8)) & 1) as i32;
    let mut f = [0i32; N];
    for i in 0..N {
        let mut x = 0; let mut y = 0;
        for j in 0..eta { x += bit(2 * i * eta + j); }
        for j in 0..eta { y += bit(2 * i * eta + eta + j); }
        f[i] = modq(x - y);
    }
    f
}
fn compress(x: i32, d: usize) -> i32 { let num = (modq(x) as i64) << d; (((num + Q as i64 / 2) / Q as i64) as i32) & ((1 << d) - 1) }
fn decompress(y: i32, d: usize) -> i32 { (((y as i64 * Q as i64) + (1 << (d - 1))) >> d) as i32 }
fn compress_poly(f: &Poly, d: usize) -> Poly { let mut r = [0i32; N]; for i in 0..N { r[i] = compress(f[i], d); } r }
fn decompress_poly(f: &Poly, d: usize) -> Poly { let mut r = [0i32; N]; for i in 0..N { r[i] = decompress(f[i], d); } r }

fn byte_encode(f: &Poly, d: usize) -> Vec<u8> {
    let mut out = vec![0u8; 32 * d]; let mut bp = 0;
    for i in 0..N { let v = f[i] as u32; for b in 0..d { if (v >> b) & 1 == 1 { out[bp / 8] |= 1 << (bp % 8); } bp += 1; } }
    out
}
fn byte_decode(bytes: &[u8], d: usize) -> Poly {
    let mut f = [0i32; N]; let mut bp = 0;
    for i in 0..N { let mut v = 0u32; for b in 0..d { v |= (((bytes[bp / 8] >> (bp % 8)) & 1) as u32) << b; bp += 1; } f[i] = if d == 12 { (v % Q as u32) as i32 } else { v as i32 }; }
    f
}
fn sample_ntt(seed: &[u8]) -> Poly {
    let mut a = [0i32; N]; let mut i = 0; let mut want = 504;
    let mut buf = shake128(seed, want); let mut pos = 0;
    while i < N {
        if pos + 3 > buf.len() { want *= 2; buf = shake128(seed, want); }
        let (b0, b1, b2) = (buf[pos] as i32, buf[pos + 1] as i32, buf[pos + 2] as i32); pos += 3;
        let d1 = b0 + 256 * (b1 & 0xF);
        let d2 = (b1 >> 4) + 16 * b2;
        if d1 < Q { a[i] = d1; i += 1; }
        if d2 < Q && i < N { a[i] = d2; i += 1; }
    }
    a
}
fn gen_matrix(rho: &[u8]) -> Vec<Vec<Poly>> {
    let mut a = vec![vec![[0i32; N]; K]; K];
    for i in 0..K { for j in 0..K { let mut s = rho.to_vec(); s.push(j as u8); s.push(i as u8); a[i][j] = sample_ntt(&s); } }
    a
}
fn prf(eta: usize, s: &[u8], b: u8) -> Vec<u8> { let mut inp = s.to_vec(); inp.push(b); shake256(&inp, 64 * eta) }

fn kpke_keygen(d: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let mut gin = d.to_vec(); gin.push(K as u8);
    let g = sha3_512(&gin);
    let (rho, sigma) = (&g[..32], &g[32..]);
    let a = gen_matrix(rho);
    let (mut s, mut e) = ([[0i32; N]; K], [[0i32; N]; K]);
    let mut n = 0u8;
    for i in 0..K { s[i] = cbd(&prf(ETA1, sigma, n), ETA1); n += 1; }
    for i in 0..K { e[i] = cbd(&prf(ETA1, sigma, n), ETA1); n += 1; }
    for i in 0..K { ntt(&mut s[i]); ntt(&mut e[i]); }
    let mut ek = Vec::new();
    for i in 0..K {
        let mut acc = [0i32; N];
        for j in 0..K { acc = padd(&acc, &mul_ntts(&a[i][j], &s[j])); }
        ek.extend(byte_encode(&padd(&acc, &e[i]), 12));
    }
    ek.extend_from_slice(rho);
    let mut dk = Vec::new();
    for i in 0..K { dk.extend(byte_encode(&s[i], 12)); }
    (ek, dk)
}
fn kpke_encrypt(ek: &[u8], m: &[u8; 32], r: &[u8; 32]) -> Vec<u8> {
    let mut t = [[0i32; N]; K];
    for i in 0..K { t[i] = byte_decode(&ek[384 * i..384 * (i + 1)], 12); }
    let a = gen_matrix(&ek[384 * K..384 * K + 32]);
    let (mut y, mut e1) = ([[0i32; N]; K], [[0i32; N]; K]);
    let mut n = 0u8;
    for i in 0..K { y[i] = cbd(&prf(ETA1, r, n), ETA1); n += 1; }
    for i in 0..K { e1[i] = cbd(&prf(ETA2, r, n), ETA2); n += 1; }
    let e2 = cbd(&prf(ETA2, r, n), ETA2);
    for i in 0..K { ntt(&mut y[i]); }
    let mut c = Vec::new();
    for i in 0..K {
        let mut acc = [0i32; N];
        for j in 0..K { acc = padd(&acc, &mul_ntts(&a[j][i], &y[j])); } // Aᵀ
        intt(&mut acc);
        c.extend(byte_encode(&compress_poly(&padd(&acc, &e1[i]), DU), DU));
    }
    let mut acc = [0i32; N];
    for j in 0..K { acc = padd(&acc, &mul_ntts(&t[j], &y[j])); }
    intt(&mut acc);
    let mut mu = [0i32; N];
    for i in 0..N { mu[i] = decompress(((m[i / 8] >> (i % 8)) & 1) as i32, 1); }
    let v = padd(&padd(&acc, &e2), &mu);
    c.extend(byte_encode(&compress_poly(&v, DV), DV));
    c
}
fn kpke_decrypt(dk: &[u8], c: &[u8]) -> [u8; 32] {
    let mut u = [[0i32; N]; K];
    for i in 0..K { u[i] = decompress_poly(&byte_decode(&c[32 * DU * i..32 * DU * (i + 1)], DU), DU); }
    let v = decompress_poly(&byte_decode(&c[32 * DU * K..], DV), DV);
    let mut s = [[0i32; N]; K];
    for i in 0..K { s[i] = byte_decode(&dk[384 * i..384 * (i + 1)], 12); }
    for i in 0..K { ntt(&mut u[i]); }
    let mut acc = [0i32; N];
    for j in 0..K { acc = padd(&acc, &mul_ntts(&s[j], &u[j])); }
    intt(&mut acc);
    let mut m = [0u8; 32];
    for i in 0..N { if compress(modq(v[i] - acc[i]), 1) & 1 == 1 { m[i / 8] |= 1 << (i % 8); } }
    m
}

/// ML-KEM-768 deterministic key generation from seeds `d`, `z` (FIPS 203 §7.1). Returns `(ek, dk)`
/// (1184 / 2400 bytes).
pub fn keygen(d: &[u8; 32], z: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let (ek, dk_pke) = kpke_keygen(d);
    let mut dk = dk_pke; dk.extend_from_slice(&ek); dk.extend_from_slice(&sha3_256(&ek)); dk.extend_from_slice(z);
    (ek, dk)
}
/// ML-KEM-768 encapsulation, deterministic in the 32-byte message `m`. Returns `(shared_key, ciphertext)`.
pub fn encaps(ek: &[u8], m: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let mut gin = m.to_vec(); gin.extend_from_slice(&sha3_256(ek));
    let g = sha3_512(&gin);
    let mut r = [0u8; 32]; r.copy_from_slice(&g[32..]);
    (g[..32].to_vec(), kpke_encrypt(ek, m, &r))
}
/// ML-KEM-768 decapsulation with the FO implicit-reject (returns `J(z‖c)` on a bad ciphertext).
pub fn decaps(dk: &[u8], c: &[u8]) -> Vec<u8> {
    let dk_pke = &dk[..384 * K];
    let ek = &dk[384 * K..768 * K + 32];
    let h = &dk[768 * K + 32..768 * K + 64];
    let z = &dk[768 * K + 64..768 * K + 96];
    let m = kpke_decrypt(dk_pke, c);
    let mut gin = m.to_vec(); gin.extend_from_slice(h);
    let g = sha3_512(&gin);
    let mut r = [0u8; 32]; r.copy_from_slice(&g[32..]);
    let mut jin = z.to_vec(); jin.extend_from_slice(c);
    let kbar = shake256(&jin, 32);
    if c == kpke_encrypt(ek, &m, &r) { g[..32].to_vec() } else { kbar }
}
