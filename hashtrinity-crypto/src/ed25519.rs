//! Ed25519 (RFC 8032) — the **group law is the merge**, scalar-mul is the **fold**, sign/verify are
//! our SHA-512 fold + the group ops. Gated on the RFC 8032 test vectors. Zero-dep (field + curve
//! implemented here; hashing via this crate's `sha512`). This is what supplies iroh's `EndpointId`
//! (an ed25519 raw public key, RFC 7250/8410) — same keys, same signatures, verified against the standard.
#![allow(clippy::needless_range_loop)]

use crate::sha512;

// ── Field GF(2^255 - 19), radix 2^51 (Fe = [u64;5]) ───────────────────────────────────────────────
type Fe = [u64; 5];
const M51: u64 = (1u64 << 51) - 1;
const TWO_P: Fe = [0xFFFFFFFFFFFDA, 0xFFFFFFFFFFFFE, 0xFFFFFFFFFFFFE, 0xFFFFFFFFFFFFE, 0xFFFFFFFFFFFFE];

fn fe0() -> Fe { [0; 5] }
fn fe1() -> Fe { [1, 0, 0, 0, 0] }
fn fe_small(n: u64) -> Fe { [n, 0, 0, 0, 0] }

fn carry(mut a: Fe) -> Fe {
    a[1] += a[0] >> 51; a[0] &= M51;
    a[2] += a[1] >> 51; a[1] &= M51;
    a[3] += a[2] >> 51; a[2] &= M51;
    a[4] += a[3] >> 51; a[3] &= M51;
    a[0] += 19 * (a[4] >> 51); a[4] &= M51;
    a
}
fn fe_add(a: &Fe, b: &Fe) -> Fe { carry([a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3], a[4]+b[4]]) }
fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    carry([a[0]+TWO_P[0]-b[0], a[1]+TWO_P[1]-b[1], a[2]+TWO_P[2]-b[2], a[3]+TWO_P[3]-b[3], a[4]+TWO_P[4]-b[4]])
}
fn fe_reduce128(h: [u128; 5]) -> Fe {
    let mut c: u128;
    let l0; let l1; let l2; let l3; let l4;
    c = h[0] >> 51; l0 = (h[0] as u64) & M51;
    let h1 = h[1] + c; c = h1 >> 51; l1 = (h1 as u64) & M51;
    let h2 = h[2] + c; c = h2 >> 51; l2 = (h2 as u64) & M51;
    let h3 = h[3] + c; c = h3 >> 51; l3 = (h3 as u64) & M51;
    let h4 = h[4] + c; c = h4 >> 51; l4 = (h4 as u64) & M51;
    let mut r = [l0 + 19 * (c as u64), l1, l2, l3, l4];
    r[1] += r[0] >> 51; r[0] &= M51;
    r
}
fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let m = |x: u64, y: u64| -> u128 { (x as u128) * (y as u128) };
    fe_reduce128([
        m(a[0],b[0]) + 19*(m(a[1],b[4])+m(a[2],b[3])+m(a[3],b[2])+m(a[4],b[1])),
        m(a[0],b[1])+m(a[1],b[0]) + 19*(m(a[2],b[4])+m(a[3],b[3])+m(a[4],b[2])),
        m(a[0],b[2])+m(a[1],b[1])+m(a[2],b[0]) + 19*(m(a[3],b[4])+m(a[4],b[3])),
        m(a[0],b[3])+m(a[1],b[2])+m(a[2],b[1])+m(a[3],b[0]) + 19*m(a[4],b[4]),
        m(a[0],b[4])+m(a[1],b[3])+m(a[2],b[2])+m(a[3],b[1])+m(a[4],b[0]),
    ])
}
fn fe_sq(a: &Fe) -> Fe { fe_mul(a, a) }
fn fe_neg(a: &Fe) -> Fe { fe_sub(&fe0(), a) }
fn fe_pow(base: &Fe, exp: &[u8; 32]) -> Fe {
    let mut r = fe1();
    for i in (0..256).rev() {
        r = fe_sq(&r);
        if (exp[i / 8] >> (i % 8)) & 1 == 1 { r = fe_mul(&r, base); }
    }
    r
}
const P_MINUS_2: [u8; 32] = { let mut a = [0xFFu8; 32]; a[0] = 0xEB; a[31] = 0x7F; a };
const P_MINUS_5_8: [u8; 32] = { let mut a = [0xFFu8; 32]; a[0] = 0xFD; a[31] = 0x0F; a }; // (p-5)/8
const P_MINUS_1_4: [u8; 32] = { let mut a = [0xFFu8; 32]; a[0] = 0xFB; a[31] = 0x1F; a }; // (p-1)/4
fn fe_inv(a: &Fe) -> Fe { fe_pow(a, &P_MINUS_2) }

fn fe_frombytes(s: &[u8; 32]) -> Fe {
    let l = |i: usize| -> u64 { u64::from_le_bytes([s[i],s[i+1],s[i+2],s[i+3],s[i+4],s[i+5],s[i+6],s[i+7]]) };
    [ l(0) & M51, (l(6) >> 3) & M51, (l(12) >> 6) & M51, (l(19) >> 1) & M51, (l(24) >> 12) & M51 ]
}
fn fe_tobytes(h: &Fe) -> [u8; 32] {
    let mut t = carry(carry(*h));
    let mut q = (t[0] + 19) >> 51;
    q = (t[1] + q) >> 51; q = (t[2] + q) >> 51; q = (t[3] + q) >> 51; q = (t[4] + q) >> 51;
    t[0] += 19 * q;
    t[1] += t[0] >> 51; t[0] &= M51;
    t[2] += t[1] >> 51; t[1] &= M51;
    t[3] += t[2] >> 51; t[2] &= M51;
    t[4] += t[3] >> 51; t[3] &= M51;
    t[4] &= M51;
    let mut s = [0u8; 32];
    s[0]=t[0] as u8; s[1]=(t[0]>>8) as u8; s[2]=(t[0]>>16) as u8; s[3]=(t[0]>>24) as u8;
    s[4]=(t[0]>>32) as u8; s[5]=(t[0]>>40) as u8; s[6]=((t[0]>>48)|(t[1]<<3)) as u8;
    s[7]=(t[1]>>5) as u8; s[8]=(t[1]>>13) as u8; s[9]=(t[1]>>21) as u8; s[10]=(t[1]>>29) as u8;
    s[11]=(t[1]>>37) as u8; s[12]=((t[1]>>45)|(t[2]<<6)) as u8; s[13]=(t[2]>>2) as u8;
    s[14]=(t[2]>>10) as u8; s[15]=(t[2]>>18) as u8; s[16]=(t[2]>>26) as u8; s[17]=(t[2]>>34) as u8;
    s[18]=(t[2]>>42) as u8; s[19]=((t[2]>>50)|(t[3]<<1)) as u8; s[20]=(t[3]>>7) as u8;
    s[21]=(t[3]>>15) as u8; s[22]=(t[3]>>23) as u8; s[23]=(t[3]>>31) as u8; s[24]=(t[3]>>39) as u8;
    s[25]=((t[3]>>47)|(t[4]<<4)) as u8; s[26]=(t[4]>>4) as u8; s[27]=(t[4]>>12) as u8;
    s[28]=(t[4]>>20) as u8; s[29]=(t[4]>>28) as u8; s[30]=(t[4]>>36) as u8; s[31]=(t[4]>>44) as u8;
    s
}
fn fe_eq(a: &Fe, b: &Fe) -> bool { fe_tobytes(a) == fe_tobytes(b) }
fn fe_is_odd(a: &Fe) -> bool { fe_tobytes(a)[0] & 1 == 1 }

// ── The curve constant d = -121665/121666, and 2d ────────────────────────────────────────────────
fn d_const() -> Fe { fe_mul(&fe_neg(&fe_small(121665)), &fe_inv(&fe_small(121666))) }
fn d2_const() -> Fe { let d = d_const(); fe_add(&d, &d) }
fn sqrtm1() -> Fe { fe_pow(&fe_small(2), &P_MINUS_1_4) } // sqrt(-1)

// ── Edwards point (extended coords X,Y,Z,T), the GROUP — merge = addition ─────────────────────────
#[derive(Clone, Copy)]
struct Ge { x: Fe, y: Fe, z: Fe, t: Fe }
fn ge_identity() -> Ge { Ge { x: fe0(), y: fe1(), z: fe1(), t: fe0() } }

/// THE GROUP MERGE — complete twisted-Edwards (a=-1) addition. `⊕` is commutative & associative.
fn ge_add(p: &Ge, q: &Ge) -> Ge {
    let a = fe_mul(&fe_sub(&p.y, &p.x), &fe_sub(&q.y, &q.x));
    let b = fe_mul(&fe_add(&p.y, &p.x), &fe_add(&q.y, &q.x));
    let c = fe_mul(&fe_mul(&p.t, &d2_const()), &q.t);
    let dd = fe_add(&fe_mul(&p.z, &q.z), &fe_mul(&p.z, &q.z)); // 2 * Z1 * Z2
    let e = fe_sub(&b, &a);
    let f = fe_sub(&dd, &c);
    let g = fe_add(&dd, &c);
    let h = fe_add(&b, &a);
    Ge { x: fe_mul(&e, &f), y: fe_mul(&g, &h), t: fe_mul(&e, &h), z: fe_mul(&f, &g) }
}
fn ge_neg(p: &Ge) -> Ge { Ge { x: fe_neg(&p.x), y: p.y, z: p.z, t: fe_neg(&p.t) } }

/// SCALAR MUL — the FOLD: n·P = repeated ⊕ (double-and-add over the 256-bit scalar).
fn ge_scalarmul(scalar: &[u8; 32], p: &Ge) -> Ge {
    let mut r = ge_identity();
    for i in (0..256).rev() {
        r = ge_add(&r, &r);
        if (scalar[i / 8] >> (i % 8)) & 1 == 1 { r = ge_add(&r, p); }
    }
    r
}
// ── THE O(1) CLOSURE for fixed-base mul: the doubling recurrence `Pᵢ₊₁=2Pᵢ` closed-formed to `2ⁱB`,
//    precomputed ONCE (the streaming law — certify the rest state once). Then `r·B` = a CONSTANT
//    64-add fold over the comb table, NO doublings, scalar-value-independent. `T[k][d] = d·16ᵏ·B`. ──
fn build_base_table() -> Vec<[Ge; 16]> {
    let mut table: Vec<[Ge; 16]> = Vec::with_capacity(64);
    let mut cur = base(); // 16^k · B
    for _ in 0..64 {
        let mut row = [ge_identity(); 16];
        row[1] = cur;
        for d in 2..16 { row[d] = ge_add(&row[d - 1], &cur); }
        table.push(row);
        for _ in 0..4 { cur = ge_add(&cur, &cur); } // ×16 for the next window
    }
    table
}
fn base_table() -> &'static Vec<[Ge; 16]> {
    static T: std::sync::OnceLock<Vec<[Ge; 16]>> = std::sync::OnceLock::new();
    T.get_or_init(build_base_table)
}
/// Constant-time nibble equality → all-ones mask iff equal (no branch on the secret).
#[inline]
fn ct_eq(a: u64, b: u64) -> u64 { let x = a ^ b; (((x | x.wrapping_neg()) >> 63) & 1).wrapping_sub(1) }
/// Constant-time conditional move of one field element (mask = 0 or all-ones).
#[inline]
fn fe_cmov(dst: &mut Fe, src: &Fe, mask: u64) { for i in 0..5 { dst[i] ^= mask & (dst[i] ^ src[i]); } }
#[inline]
fn ge_cmov(dst: &mut Ge, src: &Ge, mask: u64) {
    fe_cmov(&mut dst.x, &src.x, mask); fe_cmov(&mut dst.y, &src.y, mask);
    fe_cmov(&mut dst.z, &src.z, mask); fe_cmov(&mut dst.t, &src.t, mask);
}
/// Fixed-base scalar mul via the comb table — 64 adds, no doublings, constant work. CONSTANT-TIME:
/// the secret nibble selects its table entry by scanning ALL 16 and masking (no secret-indexed load),
/// so the memory-access pattern is scalar-independent — the signing-secret timing leak is closed.
fn ge_scalarmul_base(scalar: &[u8; 32]) -> Ge {
    let table = base_table();
    let mut r = ge_identity();
    for k in 0..64 {
        let byte = scalar[k / 2];
        let nib = (if k % 2 == 0 { byte & 0xf } else { byte >> 4 }) as u64; // secret
        let mut sel = ge_identity();
        for d in 0..16u64 { ge_cmov(&mut sel, &table[k][d as usize], ct_eq(d, nib)); } // scan all, mask-select
        r = ge_add(&r, &sel);
    }
    r
}
fn ge_tobytes(p: &Ge) -> [u8; 32] {
    let zi = fe_inv(&p.z);
    let x = fe_mul(&p.x, &zi);
    let y = fe_mul(&p.y, &zi);
    let mut s = fe_tobytes(&y);
    s[31] |= (fe_is_odd(&x) as u8) << 7;
    s
}
/// Decompress a 32-byte point (recover x from y via the curve equation + sqrt). None if not on curve.
fn ge_frombytes(s: &[u8; 32]) -> Option<Ge> {
    let y = fe_frombytes(s);
    let y2 = fe_sq(&y);
    let u = fe_sub(&y2, &fe1());                    // y^2 - 1
    let v = fe_add(&fe_mul(&d_const(), &y2), &fe1()); // d*y^2 + 1
    // x = u*v^3 * (u*v^7)^((p-5)/8)
    let v3 = fe_mul(&fe_sq(&v), &v);
    let v7 = fe_mul(&fe_sq(&v3), &v);
    let mut x = fe_mul(&fe_mul(&u, &v3), &fe_pow(&fe_mul(&u, &v7), &P_MINUS_5_8));
    let vx2 = fe_mul(&v, &fe_sq(&x));
    if !fe_eq(&vx2, &u) {
        if fe_eq(&vx2, &fe_neg(&u)) { x = fe_mul(&x, &sqrtm1()); } else { return None; }
    }
    if fe_is_odd(&x) != ((s[31] >> 7) & 1 == 1) { x = fe_neg(&x); }
    Some(Ge { t: fe_mul(&x, &y), x, y, z: fe1() })
}
/// The base point B (decoded from its compressed encoding).
fn base() -> Ge {
    let mut b = [0x66u8; 32]; b[0] = 0x58;
    ge_frombytes(&b).unwrap()
}

// ── Scalar arithmetic mod L (group order) — long division, correct-by-construction ────────────────
const L: [u64; 4] = [0x5812631a5cf5d3ed, 0x14def9dea2f79cd6, 0x0000000000000000, 0x1000000000000000];
fn ge_u256(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() { if a[i] != b[i] { return a[i] > b[i]; } } true
}
fn sub_u256(a: &mut [u64; 4], b: &[u64; 4]) {
    let mut borrow = 0i128;
    for i in 0..4 { let v = a[i] as i128 - b[i] as i128 - borrow; if v < 0 { a[i] = (v + (1i128<<64)) as u64; borrow = 1; } else { a[i] = v as u64; borrow = 0; } }
}
/// Reduce a little-endian byte string (≤64 bytes) mod L → 32 LE bytes.
fn sc_reduce(bytes: &[u8]) -> [u8; 32] {
    let mut rem = [0u64; 4];
    for i in (0..bytes.len() * 8).rev() {
        let bit = (bytes[i / 8] >> (i % 8)) & 1;
        let mut c = bit as u64;
        for limb in rem.iter_mut() { let nc = *limb >> 63; *limb = (*limb << 1) | c; c = nc; }
        if ge_u256(&rem, &L) { sub_u256(&mut rem, &L); }
    }
    let mut o = [0u8; 32];
    for i in 0..4 { o[i * 8..i * 8 + 8].copy_from_slice(&rem[i].to_le_bytes()); }
    o
}
/// (a*b + c) mod L.
fn sc_muladd(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let ld = |s: &[u8; 32]| -> [u64; 4] { let mut r = [0u64; 4]; for i in 0..4 { r[i] = u64::from_le_bytes(s[i*8..i*8+8].try_into().unwrap()); } r };
    let (al, bl) = (ld(a), ld(b));
    let mut p = [0u64; 8];
    for i in 0..4 {
        let mut cr: u128 = 0;
        for j in 0..4 { let t = (al[i] as u128) * (bl[j] as u128) + p[i+j] as u128 + cr; p[i+j] = t as u64; cr = t >> 64; }
        let mut k = i + 4; while cr != 0 && k < 8 { let t = p[k] as u128 + cr; p[k] = t as u64; cr = t >> 64; k += 1; }
    }
    let mut buf = [0u8; 64];
    for k in 0..8 { buf[k*8..k*8+8].copy_from_slice(&p[k].to_le_bytes()); }
    let mut cr = 0u16;
    for k in 0..32 { let v = buf[k] as u16 + c[k] as u16 + cr; buf[k] = v as u8; cr = v >> 8; }
    for k in 32..64 { if cr == 0 { break; } let v = buf[k] as u16 + cr; buf[k] = v as u8; cr = v >> 8; }
    sc_reduce(&buf)
}

// ── RFC 8032 keygen / sign / verify ───────────────────────────────────────────────────────────────
fn clamp(h: &[u8]) -> [u8; 32] {
    let mut a = [0u8; 32]; a.copy_from_slice(&h[0..32]);
    a[0] &= 248; a[31] &= 127; a[31] |= 64; a
}
/// Public key from a 32-byte secret: `A = a·B` — a fold over the base point.
pub fn ed25519_pubkey(sk: &[u8; 32]) -> [u8; 32] {
    let h = sha512(sk);
    ge_tobytes(&ge_scalarmul_base(&clamp(&h)))
}
/// Sign `msg` (RFC 8032). Returns the 64-byte signature `R‖S`.
pub fn ed25519_sign(sk: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let h = sha512(sk);
    let a = clamp(&h);
    let pk = ge_tobytes(&ge_scalarmul_base(&a));
    let mut pre = Vec::from(&h[32..64]); pre.extend_from_slice(msg);
    let r = sc_reduce(&sha512(&pre));
    let rp = ge_tobytes(&ge_scalarmul_base(&r));
    let mut km = Vec::from(&rp[..]); km.extend_from_slice(&pk); km.extend_from_slice(msg);
    let k = sc_reduce(&sha512(&km));
    let s = sc_muladd(&k, &a, &r); // (k*a + r) mod L
    let mut sig = [0u8; 64]; sig[..32].copy_from_slice(&rp); sig[32..].copy_from_slice(&s); sig
}
/// Verify a 64-byte signature over `msg` for public key `pk` (RFC 8032). This is iroh's peer-signature check.
pub fn ed25519_verify(pk: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let a = match ge_frombytes(pk) { Some(a) => a, None => return false };
    let mut rp = [0u8; 32]; rp.copy_from_slice(&sig[..32]);
    let mut s = [0u8; 32]; s.copy_from_slice(&sig[32..]);
    let mut km = Vec::from(&rp[..]); km.extend_from_slice(pk); km.extend_from_slice(msg);
    let k = sc_reduce(&sha512(&km));
    // check [S]B == R + [k]A   ⟺   [S]B + [k](-A) == R
    let check = ge_add(&ge_scalarmul_base(&s), &ge_scalarmul(&k, &ge_neg(&a)));
    ge_tobytes(&check) == rp
}

/// Baseline for the benchmark: signing with plain double-and-add (`r·B` the O(n) fold, no comb).
#[doc(hidden)]
pub fn ed25519_sign_daa(sk: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let h = sha512(sk);
    let a = clamp(&h);
    let pk = ge_tobytes(&ge_scalarmul(&a, &base()));
    let mut pre = Vec::from(&h[32..64]); pre.extend_from_slice(msg);
    let r = sc_reduce(&sha512(&pre));
    let rp = ge_tobytes(&ge_scalarmul(&r, &base()));
    let mut km = Vec::from(&rp[..]); km.extend_from_slice(&pk); km.extend_from_slice(msg);
    let k = sc_reduce(&sha512(&km));
    let s = sc_muladd(&k, &a, &r);
    let mut sig = [0u8; 64]; sig[..32].copy_from_slice(&rp); sig[32..].copy_from_slice(&s); sig
}

/// X25519 (RFC 7748) — the Montgomery ladder on Curve25519, the TLS 1.3 key exchange. Reuses the
/// same field GF(2²⁵⁵−19). x-only differential add-and-double; scalar clamped per the RFC.
pub fn x25519(scalar: &[u8; 32], u: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar; k[0] &= 248; k[31] &= 127; k[31] |= 64;
    let x1 = fe_frombytes(u);
    let (mut x2, mut z2, mut x3, mut z3) = (fe1(), fe0(), x1, fe1());
    let mut swap = 0u8;
    for t in (0..255).rev() {
        let kt = (k[t / 8] >> (t % 8)) & 1;
        swap ^= kt;
        if swap == 1 { core::mem::swap(&mut x2, &mut x3); core::mem::swap(&mut z2, &mut z3); }
        swap = kt;
        let a = fe_add(&x2, &z2); let aa = fe_sq(&a);
        let b = fe_sub(&x2, &z2); let bb = fe_sq(&b);
        let e = fe_sub(&aa, &bb);
        let c = fe_add(&x3, &z3); let d = fe_sub(&x3, &z3);
        let da = fe_mul(&d, &a); let cb = fe_mul(&c, &b);
        x3 = fe_sq(&fe_add(&da, &cb));
        z3 = fe_mul(&x1, &fe_sq(&fe_sub(&da, &cb)));
        x2 = fe_mul(&aa, &bb);
        z2 = fe_mul(&e, &fe_add(&aa, &fe_mul(&fe_small(121665), &e)));
    }
    if swap == 1 { core::mem::swap(&mut x2, &mut x3); core::mem::swap(&mut z2, &mut z3); }
    fe_tobytes(&fe_mul(&x2, &fe_inv(&z2)))
}

/// A masquerade of the `ed25519-compact` crate's object API (`KeyPair`/`PublicKey`/`SecretKey`/
/// `Signature`/`Noise`/`Error`) over the plain functions above. Private keys round-trip through the
/// real RFC 8410 `OneAsymmetricKey` PKCS8 DER shape (reusing `certgen`'s encoder + `x509`'s TLV
/// walker — the same DER tools that already issue/parse real x509 certs), so it's genuinely
/// interoperable, not just self-consistent. `Noise` (an optional extra-randomness countermeasure in
/// the real crate, not required by RFC 8032) is accepted for API-shape compatibility and ignored —
/// deterministic Ed25519 signing is exactly what RFC 8032 specifies.
pub mod ed25519_compact {
    use crate::certgen::{algid_ed25519, der_int, seq, tlv};
    use crate::rand_bytes;
    use crate::x509::{der_children, der_tlv};

    #[derive(Debug)]
    pub struct Error(pub(crate) &'static str);
    impl core::fmt::Display for Error {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { write!(f, "ed25519_compact::Error: {}", self.0) }
    }
    impl std::error::Error for Error {}

    #[derive(Clone, Copy)]
    pub struct PublicKey([u8; 32]);
    impl PublicKey {
        pub fn as_slice(&self) -> &[u8] { &self.0 }
        pub fn from_slice(b: &[u8]) -> Result<Self, Error> {
            if b.len() != 32 { return Err(Error("public key must be 32 bytes")); }
            let mut a = [0u8; 32]; a.copy_from_slice(b); Ok(Self(a))
        }
        pub fn verify(&self, msg: impl AsRef<[u8]>, sig: &Signature) -> Result<(), Error> {
            if super::ed25519_verify(&self.0, msg.as_ref(), &sig.0) { Ok(()) } else { Err(Error("signature verification failed")) }
        }
    }

    #[derive(Clone, Copy)]
    pub struct SecretKey([u8; 32]);
    impl SecretKey {
        /// RFC 8410 `OneAsymmetricKey`: `SEQUENCE { INTEGER 0, AlgorithmIdentifier{ed25519}, OCTET STRING(OCTET STRING(seed)) }`.
        pub fn to_der(&self) -> Vec<u8> {
            let curve_private_key = tlv(0x04, &self.0); // inner OCTET STRING wraps the raw seed
            seq(&[der_int(&[0]), algid_ed25519(), tlv(0x04, &curve_private_key)])
        }
        pub fn from_der(d: &[u8]) -> Result<Self, Error> {
            let (outer_tag, ocs, oce, _) = der_tlv(d, 0).ok_or(Error("malformed PKCS8 DER"))?;
            if outer_tag != 0x30 { return Err(Error("expected SEQUENCE")); }
            let children = der_children(d, ocs, oce);
            let (tag, cs, ce) = *children.get(2).ok_or(Error("missing privateKey field"))?;
            if tag != 0x04 { return Err(Error("expected OCTET STRING")); }
            let (inner_tag, ics, ice, _) = der_tlv(d, cs).ok_or(Error("malformed CurvePrivateKey"))?;
            if inner_tag != 0x04 || ice - ics != 32 || ice > ce { return Err(Error("expected 32-byte seed")); }
            let mut seed = [0u8; 32]; seed.copy_from_slice(&d[ics..ice]);
            Ok(Self(seed))
        }
        pub fn public_key(&self) -> PublicKey { PublicKey(super::ed25519_pubkey(&self.0)) }
        pub fn sign(&self, msg: impl AsRef<[u8]>, _noise: Option<Noise>) -> Signature { Signature(super::ed25519_sign(&self.0, msg.as_ref())) }
    }

    pub struct Noise;
    impl Noise { pub fn generate() -> Self { Noise } }

    pub struct Signature([u8; 64]);
    impl Signature {
        pub fn from_slice(b: &[u8]) -> Result<Self, Error> {
            if b.len() != 64 { return Err(Error("signature must be 64 bytes")); }
            let mut a = [0u8; 64]; a.copy_from_slice(b); Ok(Self(a))
        }
        pub fn to_vec(&self) -> Vec<u8> { self.0.to_vec() }
    }
    impl AsRef<[u8]> for Signature {
        fn as_ref(&self) -> &[u8] { &self.0 }
    }

    pub struct KeyPair { pub pk: PublicKey, pub sk: SecretKey }
    impl KeyPair {
        pub fn generate() -> Self {
            let mut seed = [0u8; 32];
            seed.copy_from_slice(&rand_bytes(32));
            let sk = SecretKey(seed);
            let pk = sk.public_key();
            Self { pk, sk }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn keypair_sign_verify_round_trips() {
            let kp = KeyPair::generate();
            let msg = b"sanguine";
            let sig = kp.sk.sign(msg, Some(Noise::generate()));
            assert!(kp.pk.verify(msg, &sig).is_ok());
        }

        #[test]
        fn secret_key_der_round_trips() {
            let kp = KeyPair::generate();
            let der = kp.sk.to_der();
            let restored = SecretKey::from_der(&der).unwrap();
            assert_eq!(restored.public_key().as_slice(), kp.pk.as_slice());
        }

        #[test]
        fn public_key_and_signature_slice_round_trip() {
            let kp = KeyPair::generate();
            let pk2 = PublicKey::from_slice(kp.pk.as_slice()).unwrap();
            let sig = kp.sk.sign(b"msg", None);
            let sig2 = Signature::from_slice(&sig.to_vec()).unwrap();
            assert!(pk2.verify(b"msg", &sig2).is_ok());
        }

        #[test]
        fn tampered_signature_rejected() {
            let kp = KeyPair::generate();
            let sig = kp.sk.sign(b"msg", None);
            let mut bytes = sig.to_vec();
            bytes[0] ^= 1;
            let bad = Signature::from_slice(&bytes).unwrap();
            assert!(kp.pk.verify(b"msg", &bad).is_err());
        }
    }
}
