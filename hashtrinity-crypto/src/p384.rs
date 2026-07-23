//! ECDSA / NIST P-384 (FIPS 186-4) — the same group-merge as P-256, one field wider (`[u64;6]`, the
//! `a=-3` Jacobian unchanged). Verify is the one-cell friction check. Gated on RFC 6979's P-384/SHA-384
//! vector. Zero-dep outside `hashtrinity`. (Structure mirrors `ecdsa.rs`; only the width + constants change.)
#![allow(clippy::needless_range_loop)]

type U = [u64; 6]; // 384-bit, little-endian limbs

// P-384 domain (FIPS 186-4 / SEC 2) → LE limbs.
const P: U = [0x00000000ffffffff, 0xffffffff00000000, 0xfffffffffffffffe, 0xffffffffffffffff, 0xffffffffffffffff, 0xffffffffffffffff];
const N: U = [0xecec196accc52973, 0x581a0db248b0a77a, 0xc7634d81f4372ddf, 0xffffffffffffffff, 0xffffffffffffffff, 0xffffffffffffffff];
const GX: U = [0x3a545e3872760ab7, 0x5502f25dbf55296c, 0x59f741e082542a38, 0x6e1d3b628ba79b98, 0x8eb1c71ef320ad74, 0xaa87ca22be8b0537];
const GY: U = [0x7a431d7c90ea0e5f, 0x0a60b1ce1d7e819d, 0xe9da3113b5f0b8c0, 0xf8f41dbd289a147c, 0x5d9e98bf9292dc29, 0x3617de4a96262c6f];

fn from_be(b: &[u8]) -> U { let mut r = [0u64; 6]; for i in 0..6 { r[i] = u64::from_be_bytes(b[40 - i * 8..48 - i * 8].try_into().unwrap()); } r }
fn is_zero(a: &U) -> bool { a == &[0u64; 6] }
fn ge7(a: &[u64; 7], m: &[u64; 7]) -> bool { for i in (0..7).rev() { if a[i] != m[i] { return a[i] > m[i]; } } true }
fn sub7(a: &mut [u64; 7], m: &[u64; 7]) { let mut br = 0i128; for i in 0..7 { let v = a[i] as i128 - m[i] as i128 - br; if v < 0 { a[i] = (v + (1i128 << 64)) as u64; br = 1; } else { a[i] = v as u64; br = 0; } } }
fn ge6(a: &U, m: &U) -> bool { for i in (0..6).rev() { if a[i] != m[i] { return a[i] > m[i]; } } true }

fn mul(a: &U, b: &U) -> [u64; 12] {
    let mut p = [0u64; 12];
    for i in 0..6 { let mut cr = 0u128; for j in 0..6 { let t = a[i] as u128 * b[j] as u128 + p[i + j] as u128 + cr; p[i + j] = t as u64; cr = t >> 64; } let mut k = i + 6; while cr != 0 && k < 12 { let t = p[k] as u128 + cr; p[k] = t as u64; cr = t >> 64; k += 1; } }
    p
}
fn mod_gen(x: &[u64; 12], m: &U) -> U {
    let m7 = [m[0], m[1], m[2], m[3], m[4], m[5], 0];
    let mut rem = [0u64; 7];
    for i in (0..768).rev() {
        let bit = (x[i / 64] >> (i % 64)) & 1;
        let mut c = bit; for l in rem.iter_mut() { let nc = *l >> 63; *l = (*l << 1) | c; c = nc; }
        if ge7(&rem, &m7) { sub7(&mut rem, &m7); }
    }
    [rem[0], rem[1], rem[2], rem[3], rem[4], rem[5]]
}
fn mulmod(a: &U, b: &U, m: &U) -> U { mod_gen(&mul(a, b), m) }
fn addmod(a: &U, b: &U, m: &U) -> U {
    let mut s = [0u64; 7]; let mut c = 0u128;
    for i in 0..6 { let t = a[i] as u128 + b[i] as u128 + c; s[i] = t as u64; c = t >> 64; } s[6] = c as u64;
    let m7 = [m[0], m[1], m[2], m[3], m[4], m[5], 0]; if ge7(&s, &m7) { sub7(&mut s, &m7); } [s[0], s[1], s[2], s[3], s[4], s[5]]
}
fn submod(a: &U, b: &U, m: &U) -> U { if ge6(a, b) { let mut r = *a; let mut br = 0i128; for i in 0..6 { let v = r[i] as i128 - b[i] as i128 - br; if v < 0 { r[i] = (v + (1i128 << 64)) as u64; br = 1; } else { r[i] = v as u64; br = 0; } } r } else { addmod(a, &submod(m, b, m), m) } }
fn sub_small(a: &U, k: u64) -> U { let mut r = *a; let mut br = k as i128; for i in 0..6 { let v = r[i] as i128 - br; if v < 0 { r[i] = (v + (1i128 << 64)) as u64; br = 1; } else { r[i] = v as u64; br = 0; } } r }
fn powmod(a: &U, e: &U, m: &U) -> U {
    let mut r = [1u64, 0, 0, 0, 0, 0]; let mut base = *a;
    for i in 0..384 { if (e[i / 64] >> (i % 64)) & 1 == 1 { r = mulmod(&r, &base, m); } base = mulmod(&base, &base, m); }
    r
}
fn invmod(a: &U, m: &U) -> U { powmod(a, &sub_small(m, 2), m) }

#[derive(Clone, Copy)]
struct Jac { x: U, y: U, z: U }
fn jinf() -> Jac { Jac { x: [1, 0, 0, 0, 0, 0], y: [1, 0, 0, 0, 0, 0], z: [0; 6] } }
fn fmul(a: &U, b: &U) -> U { mulmod(a, b, &P) }
fn fsq(a: &U) -> U { mulmod(a, a, &P) }
fn fadd(a: &U, b: &U) -> U { addmod(a, b, &P) }
fn fsub(a: &U, b: &U) -> U { submod(a, b, &P) }

fn jdouble(p: &Jac) -> Jac {
    if is_zero(&p.z) { return *p; }
    let delta = fsq(&p.z);
    let gamma = fsq(&p.y);
    let beta = fmul(&p.x, &gamma);
    let t = fmul(&fsub(&p.x, &delta), &fadd(&p.x, &delta));
    let alpha = fadd(&fadd(&t, &t), &t);
    let x3 = fsub(&fsq(&alpha), &{ let b2 = fadd(&beta, &beta); let b4 = fadd(&b2, &b2); fadd(&b4, &b4) });
    let z3 = fsub(&fsub(&fsq(&fadd(&p.y, &p.z)), &gamma), &delta);
    let g2 = fsq(&gamma); let g8 = { let a = fadd(&g2, &g2); let b = fadd(&a, &a); fadd(&b, &b) };
    let b4 = { let a = fadd(&beta, &beta); fadd(&a, &a) };
    let y3 = fsub(&fmul(&alpha, &fsub(&b4, &x3)), &g8);
    Jac { x: x3, y: y3, z: z3 }
}
fn jadd(p: &Jac, q: &Jac) -> Jac {
    if is_zero(&p.z) { return *q; }
    if is_zero(&q.z) { return *p; }
    let z1z1 = fsq(&p.z); let z2z2 = fsq(&q.z);
    let u1 = fmul(&p.x, &z2z2); let u2 = fmul(&q.x, &z1z1);
    let s1 = fmul(&fmul(&p.y, &q.z), &z2z2); let s2 = fmul(&fmul(&q.y, &p.z), &z1z1);
    if u1 == u2 { if s1 == s2 { return jdouble(p); } else { return jinf(); } }
    let h = fsub(&u2, &u1);
    let i = fsq(&fadd(&h, &h));
    let j = fmul(&h, &i);
    let rr = fadd(&fsub(&s2, &s1), &fsub(&s2, &s1));
    let v = fmul(&u1, &i);
    let x3 = fsub(&fsub(&fsq(&rr), &j), &fadd(&v, &v));
    let y3 = fsub(&fmul(&rr, &fsub(&v, &x3)), &fmul(&fadd(&s1, &s1), &j));
    let z3 = fmul(&fsub(&fsub(&fsq(&fadd(&p.z, &q.z)), &z1z1), &z2z2), &h);
    Jac { x: x3, y: y3, z: z3 }
}
fn jscalar(k: &U, p: &Jac) -> Jac {
    let mut r = jinf();
    for i in (0..384).rev() { r = jdouble(&r); if (k[i / 64] >> (i % 64)) & 1 == 1 { r = jadd(&r, p); } }
    r
}
fn affine_x(p: &Jac) -> Option<U> {
    if is_zero(&p.z) { return None; }
    let zi = invmod(&p.z, &P); Some(fmul(&p.x, &fsq(&zi)))
}

/// Verify an ECDSA/P-384 signature: `pubkey` = `Qx‖Qy` (96B), `hash` = SHA-384 digest (48B), `sig` =
/// `r‖s` (96B). Returns true iff valid — the one-cell friction check at the wider curve.
pub fn ecdsa_p384_verify(pubkey: &[u8; 96], hash: &[u8; 48], sig: &[u8; 96]) -> bool {
    let qx = from_be(&pubkey[..48]); let qy = from_be(&pubkey[48..]);
    let r = from_be(&sig[..48]); let s = from_be(&sig[48..]);
    if is_zero(&r) || ge6(&r, &N) || is_zero(&s) || ge6(&s, &N) { return false; }
    let e = from_be(hash);
    let w = invmod(&s, &N);
    let u1 = mulmod(&e, &w, &N);
    let u2 = mulmod(&r, &w, &N);
    let g = Jac { x: GX, y: GY, z: [1, 0, 0, 0, 0, 0] };
    let q = Jac { x: qx, y: qy, z: [1, 0, 0, 0, 0, 0] };
    let pt = jadd(&jscalar(&u1, &g), &jscalar(&u2, &q));
    match affine_x(&pt) {
        None => false,
        Some(x1) => { let mut xr = [0u64; 12]; xr[..6].copy_from_slice(&x1); mod_gen(&xr, &N) == r }
    }
}

fn to_be48(u: &U) -> [u8; 48] { let mut b = [0u8; 48]; for i in 0..6 { b[40 - i * 8..48 - i * 8].copy_from_slice(&u[i].to_be_bytes()); } b }
fn hmac384(k: &[u8], d: &[u8]) -> [u8; 48] { crate::hmac_sha384(k, d) }
/// RFC 6979 deterministic nonce for P-384/SHA-384 (HMAC-SHA384 DRBG).
fn rfc6979_k(xo: &[u8; 48], ho: &[u8; 48]) -> U {
    let mut v = [1u8; 48]; let mut k = [0u8; 48];
    let seed = |flag: u8, k: &[u8; 48], v: &[u8; 48]| { let mut b = v.to_vec(); b.push(flag); b.extend_from_slice(xo); b.extend_from_slice(ho); hmac384(k, &b) };
    k = seed(0, &k, &v); v = hmac384(&k, &v);
    k = seed(1, &k, &v); v = hmac384(&k, &v);
    loop { v = hmac384(&k, &v); let c = from_be(&v); if !is_zero(&c) && !ge6(&c, &N) { return c; } let mut b = v.to_vec(); b.push(0); k = hmac384(&k, &b); v = hmac384(&k, &v); }
}
/// ECDSA/P-384 sign (RFC 6979 deterministic). Returns `r‖s` (96B).
pub fn ecdsa_p384_sign(private_key: &[u8; 48], hash: &[u8; 48]) -> [u8; 96] {
    let d = from_be(private_key);
    let mut he = [0u64; 12]; he[..6].copy_from_slice(&from_be(hash)); let e = mod_gen(&he, &N);
    let k = rfc6979_k(private_key, &to_be48(&e));
    let g = Jac { x: GX, y: GY, z: [1, 0, 0, 0, 0, 0] };
    let mut rx = [0u64; 12]; rx[..6].copy_from_slice(&affine_x(&jscalar(&k, &g)).unwrap()); let r = mod_gen(&rx, &N);
    let s = mulmod(&invmod(&k, &N), &addmod(&e, &mulmod(&r, &d, &N), &N), &N);
    let mut sig = [0u8; 96]; sig[..48].copy_from_slice(&to_be48(&r)); sig[48..].copy_from_slice(&to_be48(&s)); sig
}
