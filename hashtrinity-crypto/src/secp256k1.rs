//! secp256k1 (SEC 2) — the Bitcoin/Ethereum curve. ECDSA sign (RFC 6979) + verify + **public-key
//! recovery** (`ecrecover`). Same group-merge as the NIST curves, but `y² = x³ + 7` (a=0), so the
//! Jacobian doubling drops the `a·Z⁴` term. Gated on a python-generated known-answer.
#![allow(clippy::needless_range_loop)]

type U = [u64; 4];
const P: U = [0xfffffffefffffc2f, 0xffffffffffffffff, 0xffffffffffffffff, 0xffffffffffffffff];
const N: U = [0xbfd25e8cd0364141, 0xbaaedce6af48a03b, 0xfffffffffffffffe, 0xffffffffffffffff];
const GX: U = [0x59f2815b16f81798, 0x029bfcdb2dce28d9, 0x55a06295ce870b07, 0x79be667ef9dcbbac];
const GY: U = [0x9c47d08ffb10d4b8, 0xfd17b448a6855419, 0x5da4fbfc0e1108a8, 0x483ada7726a3c465];

fn from_be(b: &[u8]) -> U { let mut r = [0u64; 4]; for i in 0..4 { r[i] = u64::from_be_bytes(b[24 - i * 8..32 - i * 8].try_into().unwrap()); } r }
fn to_be(u: &U) -> [u8; 32] { let mut b = [0u8; 32]; for i in 0..4 { b[24 - i * 8..32 - i * 8].copy_from_slice(&u[i].to_be_bytes()); } b }
fn is_zero(a: &U) -> bool { a == &[0, 0, 0, 0] }
fn ge5(a: &[u64; 5], m: &[u64; 5]) -> bool { for i in (0..5).rev() { if a[i] != m[i] { return a[i] > m[i]; } } true }
fn sub5(a: &mut [u64; 5], m: &[u64; 5]) { let mut br = 0i128; for i in 0..5 { let v = a[i] as i128 - m[i] as i128 - br; if v < 0 { a[i] = (v + (1i128 << 64)) as u64; br = 1; } else { a[i] = v as u64; br = 0; } } }
fn ge4(a: &U, m: &U) -> bool { for i in (0..4).rev() { if a[i] != m[i] { return a[i] > m[i]; } } true }
fn mul512(a: &U, b: &U) -> [u64; 8] { let mut p = [0u64; 8]; for i in 0..4 { let mut cr = 0u128; for j in 0..4 { let t = a[i] as u128 * b[j] as u128 + p[i + j] as u128 + cr; p[i + j] = t as u64; cr = t >> 64; } let mut k = i + 4; while cr != 0 && k < 8 { let t = p[k] as u128 + cr; p[k] = t as u64; cr = t >> 64; k += 1; } } p }
fn mod_gen(x: &[u64; 8], m: &U) -> U { let m5 = [m[0], m[1], m[2], m[3], 0]; let mut rem = [0u64; 5]; for i in (0..512).rev() { let bit = (x[i / 64] >> (i % 64)) & 1; let mut c = bit; for l in rem.iter_mut() { let nc = *l >> 63; *l = (*l << 1) | c; c = nc; } if ge5(&rem, &m5) { sub5(&mut rem, &m5); } } [rem[0], rem[1], rem[2], rem[3]] }
fn mulmod(a: &U, b: &U, m: &U) -> U { mod_gen(&mul512(a, b), m) }
fn addmod(a: &U, b: &U, m: &U) -> U { let mut s = [0u64; 5]; let mut c = 0u128; for i in 0..4 { let t = a[i] as u128 + b[i] as u128 + c; s[i] = t as u64; c = t >> 64; } s[4] = c as u64; let m5 = [m[0], m[1], m[2], m[3], 0]; if ge5(&s, &m5) { sub5(&mut s, &m5); } [s[0], s[1], s[2], s[3]] }
fn submod(a: &U, b: &U, m: &U) -> U { if ge4(a, b) { let mut r = *a; let mut br = 0i128; for i in 0..4 { let v = r[i] as i128 - b[i] as i128 - br; if v < 0 { r[i] = (v + (1i128 << 64)) as u64; br = 1; } else { r[i] = v as u64; br = 0; } } r } else { addmod(a, &submod(m, b, m), m) } }
fn sub_small(a: &U, k: u64) -> U { let mut r = *a; let mut br = k as i128; for i in 0..4 { let v = r[i] as i128 - br; if v < 0 { r[i] = (v + (1i128 << 64)) as u64; br = 1; } else { r[i] = v as u64; br = 0; } } r }
fn powmod(a: &U, e: &U, m: &U) -> U { let mut r = [1u64, 0, 0, 0]; let mut base = *a; for i in 0..256 { if (e[i / 64] >> (i % 64)) & 1 == 1 { r = mulmod(&r, &base, m); } base = mulmod(&base, &base, m); } r }
fn invmod(a: &U, m: &U) -> U { powmod(a, &sub_small(m, 2), m) }
/// Right-shift by 1 (carry flows high→low limb).
fn shr1(a: &U) -> U { let mut r = *a; let mut c = 0u64; for i in (0..4).rev() { let nv = (r[i] >> 1) | (c << 63); c = r[i] & 1; r[i] = nv; } r }

#[derive(Clone, Copy)]
struct Jac { x: U, y: U, z: U }
fn jinf() -> Jac { Jac { x: [1, 0, 0, 0], y: [1, 0, 0, 0], z: [0, 0, 0, 0] } }
fn fmul(a: &U, b: &U) -> U { mulmod(a, b, &P) }
fn fsq(a: &U) -> U { mulmod(a, a, &P) }
fn fadd(a: &U, b: &U) -> U { addmod(a, b, &P) }
fn fsub(a: &U, b: &U) -> U { submod(a, b, &P) }

fn jdouble(p: &Jac) -> Jac {
    if is_zero(&p.z) { return *p; }
    let a = fsq(&p.x);              // X²
    let b = fsq(&p.y);              // Y²
    let c = fsq(&b);               // Y⁴
    let d = { let t = fsub(&fsq(&fadd(&p.x, &b)), &fadd(&a, &c)); fadd(&t, &t) }; // 2((X+B)²-A-C)
    let e = fadd(&fadd(&a, &a), &a); // 3X²  (a=0)
    let x3 = fsub(&fsq(&e), &fadd(&d, &d));
    let c8 = { let t = fadd(&c, &c); let t = fadd(&t, &t); fadd(&t, &t) };
    let y3 = fsub(&fmul(&e, &fsub(&d, &x3)), &c8);
    let z3 = { let yz = fmul(&p.y, &p.z); fadd(&yz, &yz) };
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
fn jscalar(k: &U, p: &Jac) -> Jac { let mut r = jinf(); for i in (0..256).rev() { r = jdouble(&r); if (k[i / 64] >> (i % 64)) & 1 == 1 { r = jadd(&r, p); } } r }
fn affine(p: &Jac) -> Option<(U, U)> { if is_zero(&p.z) { return None; } let zi = invmod(&p.z, &P); let zi2 = fsq(&zi); Some((fmul(&p.x, &zi2), fmul(&fmul(&p.y, &zi2), &zi))) }

fn hmac(k: &[u8], d: &[u8]) -> [u8; 32] { crate::hmac_sha256(k, d) }
fn rfc6979_k(xo: &[u8; 32], ho: &[u8; 32]) -> U {
    let mut v = [1u8; 32]; let mut k = [0u8; 32];
    let seed = |flag: u8, k: &[u8; 32], v: &[u8; 32]| { let mut b = v.to_vec(); b.push(flag); b.extend_from_slice(xo); b.extend_from_slice(ho); hmac(k, &b) };
    k = seed(0, &k, &v); v = hmac(&k, &v);
    k = seed(1, &k, &v); v = hmac(&k, &v);
    loop { v = hmac(&k, &v); let c = from_be(&v); if !is_zero(&c) && !ge4(&c, &N) { return c; } let mut b = v.to_vec(); b.push(0); k = hmac(&k, &b); v = hmac(&k, &v); }
}

fn e_mod(hash: &[u8; 32]) -> U { let mut he = [0u64; 8]; he[..4].copy_from_slice(&from_be(hash)); mod_gen(&he, &N) }

/// secp256k1 pubkey (uncompressed `x‖y`, 64B) from a 32-byte secret.
pub fn pubkey(secret: &[u8; 32]) -> [u8; 64] {
    let (x, y) = affine(&jscalar(&from_be(secret), &Jac { x: GX, y: GY, z: [1, 0, 0, 0] })).unwrap();
    let mut o = [0u8; 64]; o[..32].copy_from_slice(&to_be(&x)); o[32..].copy_from_slice(&to_be(&y)); o
}

/// secp256k1 ECDSA sign (RFC 6979). Returns `(r‖s, recovery_id)` — `s` low-normalized (BIP-62).
pub fn sign(secret: &[u8; 32], hash: &[u8; 32]) -> ([u8; 64], u8) {
    let d = from_be(secret);
    let e = e_mod(hash);
    let k = rfc6979_k(secret, &to_be(&e));
    let (rx, ry) = affine(&jscalar(&k, &Jac { x: GX, y: GY, z: [1, 0, 0, 0] })).unwrap();
    let mut rx8 = [0u64; 8]; rx8[..4].copy_from_slice(&rx); let r = mod_gen(&rx8, &N);
    let s = mulmod(&invmod(&k, &N), &addmod(&e, &mulmod(&r, &d, &N), &N), &N);
    // low-s normalization: if s > n/2, s = n - s and flip the parity bit
    let (s, odd_flip) = if ge4(&s, &shr1(&N)) { (submod(&[0, 0, 0, 0], &s, &N), 1) } else { (s, 0) };
    let recid = ((ry[0] & 1) as u8) ^ odd_flip;
    let mut sig = [0u8; 64]; sig[..32].copy_from_slice(&to_be(&r)); sig[32..].copy_from_slice(&to_be(&s));
    (sig, recid)
}

/// secp256k1 ECDSA verify: `pubkey` = `x‖y` (64B), `sig` = `r‖s` (64B).
pub fn verify(pubkey: &[u8; 64], hash: &[u8; 32], sig: &[u8; 64]) -> bool {
    let (qx, qy) = (from_be(&pubkey[..32]), from_be(&pubkey[32..]));
    let (r, s) = (from_be(&sig[..32]), from_be(&sig[32..]));
    if is_zero(&r) || ge4(&r, &N) || is_zero(&s) || ge4(&s, &N) { return false; }
    let e = e_mod(hash);
    let w = invmod(&s, &N);
    let g = Jac { x: GX, y: GY, z: [1, 0, 0, 0] };
    let q = Jac { x: qx, y: qy, z: [1, 0, 0, 0] };
    let pt = jadd(&jscalar(&mulmod(&e, &w, &N), &g), &jscalar(&mulmod(&r, &w, &N), &q));
    match affine(&pt) { None => false, Some((x1, _)) => { let mut x8 = [0u64; 8]; x8[..4].copy_from_slice(&x1); mod_gen(&x8, &N) == r } }
}

/// `ecrecover`: recover the public key (`x‖y`, 64B) from `(sig, recovery_id, hash)`.
pub fn recover(sig: &[u8; 64], recid: u8, hash: &[u8; 32]) -> Option<[u8; 64]> {
    let r = from_be(&sig[..32]); let s = from_be(&sig[32..]);
    if is_zero(&r) || ge4(&r, &N) || is_zero(&s) || ge4(&s, &N) { return None; }
    // R = (x = r, y with parity recid&1). x = r (assume r < p; recid>=2 would add n, rare)
    let x = r;
    let y2 = fadd(&fmul(&fmul(&x, &x), &x), &[7, 0, 0, 0]); // x³ + 7
    let p1 = { let mut e = P; let mut c = 1u64; for i in 0..4 { let t = e[i] as u128 + c as u128; e[i] = t as u64; c = (t >> 64) as u64; } e }; // p+1
    let y = powmod(&y2, &shr1(&shr1(&p1)), &P); // y = y2^((p+1)/4)  (p ≡ 3 mod 4)
    let y = if (y[0] & 1) as u8 == (recid & 1) { y } else { fsub(&P, &y) };
    let rr = Jac { x, y, z: [1, 0, 0, 0] };
    let e = e_mod(hash);
    let rinv = invmod(&r, &N);
    // Q = r^-1 (s·R - e·G)
    let sr = jscalar(&s, &rr);
    let eg = jscalar(&e, &Jac { x: GX, y: GY, z: [1, 0, 0, 0] });
    let neg_eg = Jac { x: eg.x, y: fsub(&P, &eg.y), z: eg.z };
    let q = jscalar(&rinv, &jadd(&sr, &neg_eg));
    let (qx, qy) = affine(&q)?;
    let mut o = [0u8; 64]; o[..32].copy_from_slice(&to_be(&qx)); o[32..].copy_from_slice(&to_be(&qy)); Some(o)
}
