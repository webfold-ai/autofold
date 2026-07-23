//! ECDSA / NIST P-256 (FIPS 186-4) — the **group law is the merge** at the NIST curve; verify is the
//! same one-cell friction check as ed25519 (`ThreatModel.secure_decided_at_one_cell`): a bad
//! signature convicts. This is the FIPS-approved signature the real x509/TLS world signs with.
//! Gated on RFC 6979's P-256 test vector. Zero-dep outside `hashtrinity` (arithmetic here, hash ours).
#![allow(clippy::needless_range_loop)]

type U = [u64; 4]; // 256-bit, little-endian limbs

// P-256 domain (big-endian) → LE limbs, transcribed from FIPS 186-4 / SEC 2.
const P: U = [0xffffffffffffffff, 0x00000000ffffffff, 0x0000000000000000, 0xffffffff00000001];
const N: U = [0xf3b9cac2fc632551, 0xbce6faada7179e84, 0xffffffffffffffff, 0xffffffff00000000];
const GX: U = [0xf4a13945d898c296, 0x77037d812deb33a0, 0xf8bce6e563a440f2, 0x6b17d1f2e12c4247];
const GY: U = [0xcbb6406837bf51f5, 0x2bce33576b315ece, 0x8ee7eb4a7c0f9e16, 0x4fe342e2fe1a7f9b];

fn from_be(b: &[u8]) -> U { let mut r = [0u64; 4]; for i in 0..4 { r[i] = u64::from_be_bytes(b[24 - i * 8..32 - i * 8].try_into().unwrap()); } r }
fn is_zero(a: &U) -> bool { a == &[0, 0, 0, 0] }
fn ge5(a: &[u64; 5], m: &[u64; 5]) -> bool { for i in (0..5).rev() { if a[i] != m[i] { return a[i] > m[i]; } } true }
fn sub5(a: &mut [u64; 5], m: &[u64; 5]) { let mut br = 0i128; for i in 0..5 { let v = a[i] as i128 - m[i] as i128 - br; if v < 0 { a[i] = (v + (1i128 << 64)) as u64; br = 1; } else { a[i] = v as u64; br = 0; } } }
fn ge4(a: &U, m: &U) -> bool { for i in (0..4).rev() { if a[i] != m[i] { return a[i] > m[i]; } } true }

/// 256×256 → 512-bit product.
fn mul512(a: &U, b: &U) -> [u64; 8] {
    let mut p = [0u64; 8];
    for i in 0..4 { let mut cr = 0u128; for j in 0..4 { let t = a[i] as u128 * b[j] as u128 + p[i + j] as u128 + cr; p[i + j] = t as u64; cr = t >> 64; } let mut k = i + 4; while cr != 0 && k < 8 { let t = p[k] as u128 + cr; p[k] = t as u64; cr = t >> 64; k += 1; } }
    p
}
/// Reduce a 512-bit value mod `m` (binary long division — correct, modulus-generic).
fn mod_gen(x: &[u64; 8], m: &U) -> U {
    let m5 = [m[0], m[1], m[2], m[3], 0];
    let mut rem = [0u64; 5];
    for i in (0..512).rev() {
        let bit = (x[i / 64] >> (i % 64)) & 1;
        let mut c = bit; for l in rem.iter_mut() { let nc = *l >> 63; *l = (*l << 1) | c; c = nc; }
        if ge5(&rem, &m5) { sub5(&mut rem, &m5); }
    }
    [rem[0], rem[1], rem[2], rem[3]]
}
fn mulmod(a: &U, b: &U, m: &U) -> U { mod_gen(&mul512(a, b), m) }
fn addmod(a: &U, b: &U, m: &U) -> U {
    let mut s = [0u64; 5]; let mut c = 0u128;
    for i in 0..4 { let t = a[i] as u128 + b[i] as u128 + c; s[i] = t as u64; c = t >> 64; } s[4] = c as u64;
    let m5 = [m[0], m[1], m[2], m[3], 0]; if ge5(&s, &m5) { sub5(&mut s, &m5); } [s[0], s[1], s[2], s[3]]
}
fn submod(a: &U, b: &U, m: &U) -> U { if ge4(a, b) { let mut r = *a; let mut br = 0i128; for i in 0..4 { let v = r[i] as i128 - b[i] as i128 - br; if v < 0 { r[i] = (v + (1i128 << 64)) as u64; br = 1; } else { r[i] = v as u64; br = 0; } } r } else { addmod(a, &submod(m, b, m), m) } }
fn sub_small(a: &U, k: u64) -> U {
    let mut r = *a; let mut br = k as i128;
    for i in 0..4 { let v = r[i] as i128 - br; if v < 0 { r[i] = (v + (1i128 << 64)) as u64; br = 1; } else { r[i] = v as u64; br = 0; } }
    r
}
fn powmod(a: &U, e: &U, m: &U) -> U {
    let mut r = [1u64, 0, 0, 0]; let mut base = *a;
    for i in 0..256 { if (e[i / 64] >> (i % 64)) & 1 == 1 { r = mulmod(&r, &base, m); } base = mulmod(&base, &base, m); }
    r
}
fn invmod(a: &U, m: &U) -> U { powmod(a, &sub_small(m, 2), m) } // a^(m-2)

// Jacobian point (X:Y:Z); affine (X/Z², Y/Z³). a = -3.
#[derive(Clone, Copy)]
struct Jac { x: U, y: U, z: U }
fn jinf() -> Jac { Jac { x: [1, 0, 0, 0], y: [1, 0, 0, 0], z: [0, 0, 0, 0] } }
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
    let alpha = fadd(&fadd(&t, &t), &t); // 3(X-δ)(X+δ)
    let x3 = fsub(&fsq(&alpha), &{ let b2 = fadd(&beta, &beta); let b4 = fadd(&b2, &b2); fadd(&b4, &b4) }); // 8·beta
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
    for i in (0..256).rev() { r = jdouble(&r); if (k[i / 64] >> (i % 64)) & 1 == 1 { r = jadd(&r, p); } }
    r
}
/// The affine x-coordinate of a Jacobian point (None at infinity).
fn affine_x(p: &Jac) -> Option<U> {
    if is_zero(&p.z) { return None; }
    let zi = invmod(&p.z, &P); Some(fmul(&p.x, &fsq(&zi)))
}

/// Verify an ECDSA/P-256 signature: `pubkey` = `Qx‖Qy` (64B), `hash` = the message digest (32B, e.g.
/// our SHA-256), `sig` = `r‖s` (64B). Returns true iff valid — the one-cell friction check.
pub fn ecdsa_p256_verify(pubkey: &[u8; 64], hash: &[u8; 32], sig: &[u8; 64]) -> bool {
    let qx = from_be(&pubkey[..32]); let qy = from_be(&pubkey[32..]);
    let r = from_be(&sig[..32]); let s = from_be(&sig[32..]);
    if is_zero(&r) || ge4(&r, &N) || is_zero(&s) || ge4(&s, &N) { return false; }
    let e = from_be(hash);
    let w = invmod(&s, &N);
    let u1 = mulmod(&e, &w, &N);
    let u2 = mulmod(&r, &w, &N);
    let g = Jac { x: GX, y: GY, z: [1, 0, 0, 0] };
    let q = Jac { x: qx, y: qy, z: [1, 0, 0, 0] };
    let pt = jadd(&jscalar(&u1, &g), &jscalar(&u2, &q));
    match affine_x(&pt) {
        None => false,
        Some(x1) => { let mut xr = [0u64; 8]; xr[..4].copy_from_slice(&x1); mod_gen(&xr, &N) == r } // x1 mod n == r
    }
}

fn to_be32(u: &U) -> [u8; 32] { let mut b = [0u8; 32]; for i in 0..4 { b[24 - i * 8..32 - i * 8].copy_from_slice(&u[i].to_be_bytes()); } b }
fn hmac(k: &[u8], d: &[u8]) -> [u8; 32] { crate::hmac_sha256(k, d) }

/// RFC 6979 §3.2 deterministic nonce for P-256/SHA-256 (HMAC-DRBG). No RNG — reproducible + safe.
fn rfc6979_k(xo: &[u8; 32], ho: &[u8; 32]) -> U {
    let mut v = [1u8; 32];
    let mut k = [0u8; 32];
    let seed = |flag: u8, k: &[u8; 32], v: &[u8; 32]| {
        let mut b = v.to_vec(); b.push(flag); b.extend_from_slice(xo); b.extend_from_slice(ho);
        hmac(k, &b)
    };
    k = seed(0x00, &k, &v); v = hmac(&k, &v);
    k = seed(0x01, &k, &v); v = hmac(&k, &v);
    loop {
        v = hmac(&k, &v);
        let cand = from_be(&v);
        if !is_zero(&cand) && !ge4(&cand, &N) { return cand; }
        let mut b = v.to_vec(); b.push(0x00);
        k = hmac(&k, &b); v = hmac(&k, &v);
    }
}

/// ECDSA/P-256 sign (RFC 6979 deterministic). Returns `r‖s` (64B, the raw JWT/SVID form).
pub fn ecdsa_p256_sign(private_key: &[u8; 32], hash: &[u8; 32]) -> [u8; 64] {
    let d = from_be(private_key);
    let mut he = [0u64; 8]; he[..4].copy_from_slice(&from_be(hash));
    let e = mod_gen(&he, &N); // e mod n
    let k = rfc6979_k(private_key, &to_be32(&e));
    let g = Jac { x: GX, y: GY, z: [1, 0, 0, 0] };
    let mut rx8 = [0u64; 8]; rx8[..4].copy_from_slice(&affine_x(&jscalar(&k, &g)).unwrap());
    let r = mod_gen(&rx8, &N); // r = (k·G).x mod n
    let kinv = invmod(&k, &N);
    let s = mulmod(&kinv, &addmod(&e, &mulmod(&r, &d, &N), &N), &N); // s = k⁻¹(e + r·d) mod n
    let mut sig = [0u8; 64]; sig[..32].copy_from_slice(&to_be32(&r)); sig[32..].copy_from_slice(&to_be32(&s)); sig
}

fn affine(p: &Jac) -> Option<(U, U)> {
    if is_zero(&p.z) { return None; }
    let zi = invmod(&p.z, &P); let zi2 = fsq(&zi);
    Some((fmul(&p.x, &zi2), fmul(&fmul(&p.y, &zi2), &zi)))
}
/// P-256 public key (`x‖y`, 64B) from a 32-byte secret.
pub fn p256_pubkey(secret: &[u8; 32]) -> [u8; 64] {
    let (x, y) = affine(&jscalar(&from_be(secret), &Jac { x: GX, y: GY, z: [1, 0, 0, 0] })).unwrap();
    let mut o = [0u8; 64]; o[..32].copy_from_slice(&to_be32(&x)); o[32..].copy_from_slice(&to_be32(&y)); o
}
/// ECDH on P-256: shared secret = x-coordinate of `secret · peer_pubkey` (the TLS ECDHE agreement).
pub fn ecdh_p256(secret: &[u8; 32], peer_pubkey: &[u8; 64]) -> Option<[u8; 32]> {
    let q = Jac { x: from_be(&peer_pubkey[..32]), y: from_be(&peer_pubkey[32..]), z: [1, 0, 0, 0] };
    Some(to_be32(&affine_x(&jscalar(&from_be(secret), &q))?))
}
