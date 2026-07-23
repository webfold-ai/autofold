//! RSA signature verification — PKCS#1 v1.5 + SHA-256, at 2048 and 4096 bits. Verify is `s^e mod n`
//! (public exponent 65537 = 17 squarings, the effectively-O(1) closure — the honest party never runs
//! the private exponent) followed by the padding/DigestInfo check: the one-cell friction verdict, a
//! forged signature convicts. Variable-width bignum (`Vec<u64>`), zero-dep outside `hashtrinity`.
//! Unlocks real-world RSA x509 chains (most CA roots are RSA). Also holds RSA key GENERATION
//! (Miller-Rabin primality + extended-Euclidean modular inverse) and a masquerade of the `rsa`
//! crate's object API, at the bottom of the file.
use core::cmp::Ordering;

type Bn = Vec<u64>; // little-endian limbs

fn bn_from_be(b: &[u8]) -> Bn {
    let mut bytes = b.to_vec();
    while bytes.len() % 8 != 0 { bytes.insert(0, 0); }
    let n = bytes.len() / 8;
    let mut r = vec![0u64; n];
    for i in 0..n { r[i] = u64::from_be_bytes(bytes[(n - 1 - i) * 8..(n - i) * 8].try_into().unwrap()); }
    r
}
fn bn_trim(a: &mut Bn) { while a.len() > 1 && *a.last().unwrap() == 0 { a.pop(); } }
fn bn_cmp(a: &Bn, b: &Bn) -> Ordering {
    let m = a.len().max(b.len());
    for i in (0..m).rev() {
        let (av, bv) = (*a.get(i).unwrap_or(&0), *b.get(i).unwrap_or(&0));
        if av != bv { return av.cmp(&bv); }
    }
    Ordering::Equal
}
fn bn_ge(a: &Bn, b: &Bn) -> bool { bn_cmp(a, b) != Ordering::Less }
fn bn_mul(a: &Bn, b: &Bn) -> Bn {
    let mut r = vec![0u64; a.len() + b.len()];
    for i in 0..a.len() {
        let mut cr = 0u128;
        for j in 0..b.len() { let t = a[i] as u128 * b[j] as u128 + r[i + j] as u128 + cr; r[i + j] = t as u64; cr = t >> 64; }
        let mut k = i + b.len();
        while cr != 0 { let t = r[k] as u128 + cr; r[k] = t as u64; cr = t >> 64; k += 1; }
    }
    bn_trim(&mut r); r
}
fn bn_sub(a: &mut [u64], b: &Bn) {
    let mut br = 0i128;
    for i in 0..a.len() {
        let bv = *b.get(i).unwrap_or(&0) as i128;
        let v = a[i] as i128 - bv - br;
        if v < 0 { a[i] = (v + (1i128 << 64)) as u64; br = 1; } else { a[i] = v as u64; br = 0; }
    }
}
/// Reduce `x mod m` by binary long division (correct, width-generic).
fn bn_mod(x: &Bn, m: &Bn) -> Bn {
    let mut rem = vec![0u64; m.len() + 1];
    let nbits = x.len() * 64;
    for i in (0..nbits).rev() {
        let bit = (x[i / 64] >> (i % 64)) & 1;
        let mut c = bit; for l in rem.iter_mut() { let nc = *l >> 63; *l = (*l << 1) | c; c = nc; } // <<1 | bit
        if bn_ge(&rem, m) { bn_sub(&mut rem, m); }
    }
    bn_trim(&mut rem); rem
}
/// `base^e mod m` — square-and-multiply (17 modmuls for e=65537).
fn bn_modexp(base: &Bn, e: u64, m: &Bn) -> Bn {
    let mut r: Bn = vec![1u64];
    let mut b = bn_mod(base, m);
    let mut ee = e;
    while ee > 0 {
        if ee & 1 == 1 { r = bn_mod(&bn_mul(&r, &b), m); }
        ee >>= 1;
        if ee > 0 { b = bn_mod(&bn_mul(&b, &b), m); }
    }
    r
}
fn bn_to_be(a: &Bn, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for i in 0..a.len() {
        let bytes = a[i].to_le_bytes();
        for (j, &by) in bytes.iter().enumerate() {
            let pos = i * 8 + j;
            if pos < len { out[len - 1 - pos] = by; }
        }
    }
    out
}

/// The SHA-256/384/512 DigestInfo DER prefixes (RFC 8017 §9.2) — same 15-byte AlgorithmIdentifier
/// shape, differing only in the OID's last byte (01/02/03) and the trailing hash-length byte.
const SHA256_DI: [u8; 19] = [0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05, 0x00, 0x04, 0x20];
const SHA384_DI: [u8; 19] = [0x30, 0x41, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02, 0x05, 0x00, 0x04, 0x30];
const SHA512_DI: [u8; 19] = [0x30, 0x51, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03, 0x05, 0x00, 0x04, 0x40];

/// General RSASSA-PKCS1-v1.5 verify, parameterized by the DigestInfo prefix — SHA-256/384/512 share
/// this one implementation. Returns true iff `s^e mod n` decodes to `00 01 FF..FF 00 ‖ di ‖ hash`.
fn rsa_pkcs1_verify_generic(n_be: &[u8], e: u64, sig_be: &[u8], di: &[u8], hash: &[u8]) -> bool {
    let n = bn_from_be(n_be);
    let s = bn_from_be(sig_be);
    if bn_ge(&s, &n) { return false; } // s must be in [0, n)
    let k = n_be.len();
    let em = bn_to_be(&bn_modexp(&s, e, &n), k);
    // PKCS#1 v1.5: 0x00 0x01 PS(≥8×0xFF) 0x00 T
    if em.len() < 11 || em[0] != 0x00 || em[1] != 0x01 { return false; }
    let mut i = 2;
    while i < k && em[i] == 0xff { i += 1; }
    if i < 10 || i >= k || em[i] != 0x00 { return false; } // ≥8 padding bytes, then a 00
    i += 1;
    let t = &em[i..];
    t.len() == di.len() + hash.len() && t[..di.len()] == *di && &t[di.len()..] == hash
}
/// Verify an RSASSA-PKCS1-v1.5 / SHA-256 signature. `n_be` = the modulus (big-endian, 256 B for 2048,
/// 512 B for 4096), `e` = the public exponent (65537), `sig_be` = the signature, `msg_hash` = SHA-256
/// of the message.
pub fn rsa_pkcs1_sha256_verify(n_be: &[u8], e: u64, sig_be: &[u8], msg_hash: &[u8; 32]) -> bool {
    rsa_pkcs1_verify_generic(n_be, e, sig_be, &SHA256_DI, msg_hash)
}
pub fn rsa_pkcs1_sha384_verify(n_be: &[u8], e: u64, sig_be: &[u8], msg_hash: &[u8; 48]) -> bool {
    rsa_pkcs1_verify_generic(n_be, e, sig_be, &SHA384_DI, msg_hash)
}
pub fn rsa_pkcs1_sha512_verify(n_be: &[u8], e: u64, sig_be: &[u8], msg_hash: &[u8; 64]) -> bool {
    rsa_pkcs1_verify_generic(n_be, e, sig_be, &SHA512_DI, msg_hash)
}

/// `base^e mod m` with a full bignum exponent (RSA private `d`) — square-multiply over every bit of `e`.
fn bn_modexp_big(base: &Bn, e: &Bn, m: &Bn) -> Bn {
    let mut r: Bn = vec![1u64];
    let mut b = bn_mod(base, m);
    for i in 0..e.len() * 64 {
        if (e[i / 64] >> (i % 64)) & 1 == 1 { r = bn_mod(&bn_mul(&r, &b), m); }
        b = bn_mod(&bn_mul(&b, &b), m);
    }
    r
}

/// General RSASSA-PKCS1-v1.5 sign: `sig = EM^d mod n`, `EM = 00 01 FF..FF 00 ‖ di ‖ hash` — the
/// inverse of `rsa_pkcs1_verify_generic`, shared by SHA-256/384/512.
fn rsa_pkcs1_sign_generic(n_be: &[u8], d_be: &[u8], di: &[u8], hash: &[u8]) -> Vec<u8> {
    let k = n_be.len();
    let t_len = di.len() + hash.len();
    let mut em = vec![0x00, 0x01];
    em.extend(core::iter::repeat(0xff).take(k - t_len - 3)); // PS
    em.push(0x00);
    em.extend_from_slice(di);
    em.extend_from_slice(hash);
    let sig = bn_modexp_big(&bn_from_be(&em), &bn_from_be(d_be), &bn_from_be(n_be));
    bn_to_be(&sig, k)
}
/// RSASSA-PKCS1-v1.5 / SHA-256 **sign**. `n_be`/`d_be` are the modulus and private exponent
/// (big-endian). Output is the `k`-byte signature.
pub fn rsa_pkcs1_sha256_sign(n_be: &[u8], d_be: &[u8], msg_hash: &[u8; 32]) -> Vec<u8> {
    rsa_pkcs1_sign_generic(n_be, d_be, &SHA256_DI, msg_hash)
}
pub fn rsa_pkcs1_sha384_sign(n_be: &[u8], d_be: &[u8], msg_hash: &[u8; 48]) -> Vec<u8> {
    rsa_pkcs1_sign_generic(n_be, d_be, &SHA384_DI, msg_hash)
}
pub fn rsa_pkcs1_sha512_sign(n_be: &[u8], d_be: &[u8], msg_hash: &[u8; 64]) -> Vec<u8> {
    rsa_pkcs1_sign_generic(n_be, d_be, &SHA512_DI, msg_hash)
}

fn bitlen(n_be: &[u8]) -> usize { for (i, &b) in n_be.iter().enumerate() { if b != 0 { return (n_be.len() - i) * 8 - b.leading_zeros() as usize; } } 0 }
fn mgf1(seed: &[u8], len: usize) -> Vec<u8> {
    let mut out = Vec::new(); let mut c = 0u32;
    while out.len() < len { let mut h = seed.to_vec(); h.extend_from_slice(&c.to_be_bytes()); out.extend_from_slice(&crate::sha256(&h)); c += 1; }
    out.truncate(len); out
}
fn emsa_pss_encode(m_hash: &[u8; 32], em_bits: usize, salt: &[u8]) -> Vec<u8> {
    let (h_len, em_len, s_len) = (32, em_bits.div_ceil(8), salt.len());
    let mut mp = vec![0u8; 8]; mp.extend_from_slice(m_hash); mp.extend_from_slice(salt);
    let h = crate::sha256(&mp);
    let ps_len = em_len - s_len - h_len - 2;
    let mut db = vec![0u8; ps_len]; db.push(0x01); db.extend_from_slice(salt);
    let mask = mgf1(&h, em_len - h_len - 1);
    let mut mdb: Vec<u8> = db.iter().zip(mask.iter()).map(|(a, b)| a ^ b).collect();
    mdb[0] &= 0xff >> (8 * em_len - em_bits);
    let mut em = mdb; em.extend_from_slice(&h); em.push(0xbc); em
}
/// RSASSA-PSS / SHA-256 / MGF1-SHA-256 **sign** (TLS 1.3 `rsa_pss_rsae_sha256`). Deterministic when
/// `salt` is empty; pass a random salt otherwise.
pub fn rsa_pss_sha256_sign(n_be: &[u8], d_be: &[u8], m_hash: &[u8; 32], salt: &[u8]) -> Vec<u8> {
    let k = n_be.len();
    let em = emsa_pss_encode(m_hash, bitlen(n_be) - 1, salt);
    bn_to_be(&bn_modexp_big(&bn_from_be(&em), &bn_from_be(d_be), &bn_from_be(n_be)), k)
}
/// RSASSA-PSS / SHA-256 verify. `s_len` = the expected salt length (0 for deterministic).
pub fn rsa_pss_sha256_verify(n_be: &[u8], e: u64, sig_be: &[u8], m_hash: &[u8; 32], s_len: usize) -> bool {
    let n = bn_from_be(n_be); let s = bn_from_be(sig_be);
    if bn_ge(&s, &n) { return false; }
    let k = n_be.len();
    let em = bn_to_be(&bn_modexp(&s, e, &n), k);
    let em_bits = bitlen(n_be) - 1;
    let (h_len, em_len) = (32, em.len());
    if em_len < h_len + s_len + 2 || em[em_len - 1] != 0xbc { return false; }
    let (mdb, h) = (&em[..em_len - h_len - 1], &em[em_len - h_len - 1..em_len - 1]);
    let zbits = 8 * em_len - em_bits;
    if zbits < 8 && mdb[0] & (0xffu8 << (8 - zbits)) != 0 { return false; }
    let mask = mgf1(h, em_len - h_len - 1);
    let mut db: Vec<u8> = mdb.iter().zip(mask.iter()).map(|(a, b)| a ^ b).collect();
    db[0] &= 0xff >> zbits;
    let ps_len = em_len - h_len - s_len - 2;
    if db[..ps_len].iter().any(|&x| x != 0) || db[ps_len] != 0x01 { return false; }
    let mut mp = vec![0u8; 8]; mp.extend_from_slice(m_hash); mp.extend_from_slice(&db[ps_len + 1..]);
    &crate::sha256(&mp)[..] == h
}

// ── RSA key GENERATION — the one piece the sign/verify math above didn't cover ─────────────────────
// Same `Bn` (little-endian u64 limbs), same core (`bn_mul`/`bn_sub`/`bn_mod`). The one new primitive
// is bignum DIVISION (`bn_divmod`, `bn_mod`'s natural generalization — it already builds a quotient
// bit by bit, just discarded before; here it's kept), plus addition and a small signed wrapper for
// the extended Euclidean algorithm's Bezout coefficients (which go negative mid-computation even
// though the final answer, reduced mod `phi`, doesn't).
fn bn_from_u64(x: u64) -> Bn { vec![x] }
fn bn_is_zero(a: &Bn) -> bool { a.iter().all(|&l| l == 0) }
fn bn_is_even(a: &Bn) -> bool { a[0] & 1 == 0 }
fn bn_add(a: &Bn, b: &Bn) -> Bn {
    let n = a.len().max(b.len());
    let mut r = vec![0u64; n + 1];
    let mut carry = 0u128;
    for i in 0..n {
        let t = *a.get(i).unwrap_or(&0) as u128 + *b.get(i).unwrap_or(&0) as u128 + carry;
        r[i] = t as u64; carry = t >> 64;
    }
    r[n] = carry as u64;
    bn_trim(&mut r); r
}
fn bn_shr1(a: &Bn) -> Bn {
    let mut r = vec![0u64; a.len()];
    let mut carry = 0u64;
    for i in (0..a.len()).rev() { r[i] = (a[i] >> 1) | (carry << 63); carry = a[i] & 1; }
    bn_trim(&mut r); r
}
fn bn_sub1(a: &Bn) -> Bn { let mut r = a.clone(); bn_sub(&mut r, &vec![1]); bn_trim(&mut r); r }
/// `(x / m, x % m)` — `bn_mod`'s bit-by-bit long division, generalized to also keep the quotient
/// (one bit per iteration, set whenever the shifted remainder is big enough to subtract `m`).
fn bn_divmod(x: &Bn, m: &Bn) -> (Bn, Bn) {
    let mut rem = vec![0u64; m.len() + 1];
    let mut quot = vec![0u64; x.len()];
    let nbits = x.len() * 64;
    for i in (0..nbits).rev() {
        let bit = (x[i / 64] >> (i % 64)) & 1;
        let mut c = bit; for l in rem.iter_mut() { let nc = *l >> 63; *l = (*l << 1) | c; c = nc; }
        if bn_ge(&rem, m) { bn_sub(&mut rem, m); quot[i / 64] |= 1 << (i % 64); }
    }
    bn_trim(&mut rem); bn_trim(&mut quot); (quot, rem)
}

/// A signed bignum — only needed internally for the extended Euclidean algorithm below.
struct SBn { neg: bool, mag: Bn }
fn sbn(mag: Bn) -> SBn { SBn { neg: false, mag } }
fn sbn_sub(a: &SBn, b: &SBn) -> SBn {
    match (a.neg, b.neg) {
        (false, false) => if bn_ge(&a.mag, &b.mag) { let mut m = a.mag.clone(); bn_sub(&mut m, &b.mag); bn_trim(&mut m); SBn { neg: false, mag: m } }
                           else { let mut m = b.mag.clone(); bn_sub(&mut m, &a.mag); bn_trim(&mut m); SBn { neg: true, mag: m } },
        (false, true) => SBn { neg: false, mag: bn_add(&a.mag, &b.mag) },
        (true, false) => SBn { neg: true, mag: bn_add(&a.mag, &b.mag) },
        (true, true) => sbn_sub(&SBn { neg: false, mag: b.mag.clone() }, &SBn { neg: false, mag: a.mag.clone() }),
    }
}
fn sbn_mul_bn(a: &SBn, b: &Bn) -> SBn { SBn { neg: a.neg, mag: bn_mul(&a.mag, b) } }

/// Extended Euclidean algorithm: `e^-1 mod phi`, or `None` if `gcd(e, phi) != 1`. `e` is always small
/// (65537) but `phi` is huge, so only the Bezout coefficient of `e` is tracked.
fn mod_inverse(e: u64, phi: &Bn) -> Option<Bn> {
    let (mut r0, mut r1) = (phi.clone(), bn_from_u64(e));
    let (mut t0, mut t1) = (sbn(vec![0]), sbn(vec![1]));
    while !bn_is_zero(&r1) {
        let (q, r) = bn_divmod(&r0, &r1);
        r0 = r1; r1 = r;
        let new_t1 = sbn_sub(&t0, &sbn_mul_bn(&t1, &q));
        t0 = t1; t1 = new_t1;
    }
    if !(r0.len() == 1 && r0[0] == 1) { return None; } // gcd(e, phi) != 1
    let reduced = bn_mod(&t0.mag, phi);
    if t0.neg && !bn_is_zero(&reduced) {
        let mut d = phi.clone(); bn_sub(&mut d, &reduced); bn_trim(&mut d); Some(d)
    } else {
        Some(reduced)
    }
}

/// Miller-Rabin primality test, `rounds` random bases. `n` must be odd.
fn is_probable_prime(n: &Bn, rounds: usize) -> bool {
    if n.len() == 1 && (n[0] == 2 || n[0] == 3) { return true; }
    if bn_is_even(n) { return false; }
    let n1 = bn_sub1(n); // n - 1 = 2^s * d, d odd
    let mut d = n1.clone();
    let mut s = 0u32;
    while bn_is_even(&d) { d = bn_shr1(&d); s += 1; }
    let n_bytes = bn_to_be(n, n.len() * 8);
    'rounds: for _ in 0..rounds {
        let a = loop { // random base in [2, n)
            let cand = bn_mod(&bn_from_be(&crate::rand_bytes(n_bytes.len())), n);
            if cand.len() > 1 || cand[0] >= 2 { break cand; }
        };
        let mut x = bn_modexp_big(&a, &d, n);
        if x.len() == 1 && x[0] == 1 { continue; }
        if bn_cmp(&x, &n1) == Ordering::Equal { continue; }
        for _ in 1..s {
            x = bn_mod(&bn_mul(&x, &x), n);
            if bn_cmp(&x, &n1) == Ordering::Equal { continue 'rounds; }
        }
        return false; // composite witness found
    }
    true
}

/// A random odd `bits`-bit candidate (top bit set for exact width, bottom bit set for oddness).
fn random_odd_candidate(bits: usize) -> Bn {
    let nbytes = bits.div_ceil(8);
    let mut b = crate::rand_bytes(nbytes);
    let excess = nbytes * 8 - bits;
    b[0] |= 0x80 >> excess; // the top bit of the `bits`-bit value
    *b.last_mut().unwrap() |= 1; // odd
    bn_from_be(&b)
}
/// Small-prime trial division — cheap rejection of most composites before Miller-Rabin runs.
const SMALL_PRIMES: [u64; 30] = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127];
fn gen_prime(bits: usize) -> Bn {
    loop {
        let cand = random_odd_candidate(bits);
        let divisible_by_small_prime = SMALL_PRIMES.iter().any(|&p| {
            !(cand.len() == 1 && cand[0] == p) && bn_is_zero(&bn_divmod(&cand, &bn_from_u64(p)).1)
        });
        if divisible_by_small_prime { continue; }
        if is_probable_prime(&cand, 40) { return cand; }
    }
}

/// Generate an RSA keypair at `bits` total modulus size (`e = 65537` fixed, standard convention).
/// Returns `(n_be, e, d_be)` — the same big-endian byte shape `rsa_pkcs1_*_sign`/`verify` take.
pub fn rsa_generate_key(bits: usize) -> (Vec<u8>, u64, Vec<u8>) {
    const E: u64 = 65537;
    loop {
        let p = gen_prime(bits / 2);
        let q = gen_prime(bits / 2);
        if p == q { continue; }
        let (p1, q1) = (bn_sub1(&p), bn_sub1(&q));
        if mod_inverse(E, &p1).is_none() || mod_inverse(E, &q1).is_none() { continue; } // gcd(e,p-1)=gcd(e,q-1)=1
        let n = bn_mul(&p, &q);
        let n_bits = n.len() * 64 - n.last().unwrap().leading_zeros() as usize;
        if n_bits != bits { continue; } // occasionally one bit short; retry for the exact width
        let phi = bn_mul(&p1, &q1);
        let d = match mod_inverse(E, &phi) { Some(d) => d, None => continue };
        let k = bits / 8;
        return (bn_to_be(&n, k), E, bn_to_be(&d, k));
    }
}

// ── PKCS8 DER for the private key ────────────────────────────────────────────────────────────────
// A SIMPLIFIED `SEQUENCE { version, n, e, d }` (no CRT params/otherPrimeInfos), wrapped in a real
// PKCS8 `PrivateKeyInfo` envelope, reusing `certgen`'s DER encoder / `x509`'s TLV walker (same tools
// the ed25519-compact masquerade uses). Nothing outside rauthy's own code ever parses these
// persisted keys (only `n`/`e` — plain integers — are ever exposed publicly, via JWKS), so the full
// RFC 8017 CRT-param structure buys no interop here; only encode/decode self-consistency and correct
// RSA math (which any standard external JWT/JWKS verifier checks independently) matter.
use crate::certgen::{der_int, oid, seq, tlv};
use crate::x509::{der_children, der_tlv};

const RSA_OID: [u8; 9] = [0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01]; // 1.2.840.113549.1.1.1 rsaEncryption
fn rsa_algid() -> Vec<u8> { seq(&[oid(&RSA_OID), tlv(0x05, &[])]) } // AlgorithmIdentifier { OID, NULL }
/// Strip the single `0x00` sign-guard byte `der_int` prepends when the top bit is set (never more
/// than one), leaving the raw magnitude.
fn trim_int(b: &[u8]) -> Vec<u8> { if b.len() > 1 && b[0] == 0 { b[1..].to_vec() } else { b.to_vec() } }

fn rsa_to_pkcs8_der(n_be: &[u8], e: u64, d_be: &[u8]) -> Vec<u8> {
    let e_be = e.to_be_bytes();
    let e_trimmed = { let mut v = e_be.as_slice(); while v.len() > 1 && v[0] == 0 { v = &v[1..]; } v };
    let inner = seq(&[der_int(&[0]), der_int(n_be), der_int(e_trimmed), der_int(d_be)]);
    seq(&[der_int(&[0]), rsa_algid(), tlv(0x04, &inner)])
}
fn rsa_from_pkcs8_der(d: &[u8]) -> Option<(Vec<u8>, u64, Vec<u8>)> {
    let (outer_tag, ocs, oce, _) = der_tlv(d, 0)?;
    if outer_tag != 0x30 { return None; }
    let children = der_children(d, ocs, oce);
    let (tag, cs, ce) = *children.get(2)?;
    if tag != 0x04 { return None; }
    let (inner_tag, ics, ice, _) = der_tlv(d, cs)?;
    if inner_tag != 0x30 || ice > ce { return None; }
    let fields = der_children(d, ics, ice);
    if fields.len() < 4 { return None; }
    let get_int = |i: usize| -> Option<Vec<u8>> { let (t, s, e) = *fields.get(i)?; if t != 0x02 { return None; } Some(trim_int(&d[s..e])) };
    let n_be = get_int(1)?;
    let e_bytes = get_int(2)?;
    let d_be = get_int(3)?;
    let mut e_val = 0u64;
    for &b in &e_bytes { e_val = (e_val << 8) | b as u64; }
    Some((n_be, e_val, d_be))
}

/// A masquerade of the `rsa` crate's object API (`RsaPrivateKey`/`RsaPublicKey`/`BigUint`/
/// `Pkcs1v15Sign`/`traits::PublicKeyParts`/`pkcs1::Error`/`pkcs8::{Error, en/decode}`) over the
/// functions above — same shape as the `ed25519_compact` masquerade in `ed25519.rs`. Key
/// GENERATION ignores the caller-supplied RNG entirely (sovereignty: we read `/dev/urandom`
/// ourselves via `crate::rand_bytes`, not an externally-supplied generator).
#[derive(Debug)]
pub struct Error(pub(crate) String);
impl core::fmt::Display for Error { fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { write!(f, "rsa::Error: {}", self.0) } }
impl std::error::Error for Error {}

pub mod pkcs1 {
    #[derive(Debug)]
    pub struct Error(pub(crate) String);
    impl core::fmt::Display for Error { fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { write!(f, "rsa::pkcs1::Error: {}", self.0) } }
    impl std::error::Error for Error {}
}
pub mod pkcs8 {
    #[derive(Debug)]
    pub struct Error(pub(crate) String);
    impl core::fmt::Display for Error { fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { write!(f, "rsa::pkcs8::Error: {}", self.0) } }
    impl std::error::Error for Error {}

    pub struct Document(pub(crate) Vec<u8>);
    impl Document { pub fn to_bytes(&self) -> Vec<u8> { self.0.clone() } }

    pub trait DecodePrivateKey: Sized { fn from_pkcs8_der(bytes: &[u8]) -> Result<Self, Error>; }
    pub trait EncodePrivateKey { fn to_pkcs8_der(&self) -> Result<Document, Error>; }
}

pub mod sha2 {
    pub struct Sha256;
    pub struct Sha384;
    pub struct Sha512;
}
pub trait DigestMarker { const DI: &'static [u8]; }
impl DigestMarker for sha2::Sha256 { const DI: &'static [u8] = &SHA256_DI; }
impl DigestMarker for sha2::Sha384 { const DI: &'static [u8] = &SHA384_DI; }
impl DigestMarker for sha2::Sha512 { const DI: &'static [u8] = &SHA512_DI; }

pub struct Pkcs1v15Sign { di: &'static [u8] }
impl Pkcs1v15Sign { pub fn new<H: DigestMarker>() -> Self { Self { di: H::DI } } }

pub mod traits {
    use super::BigUint;
    pub trait PublicKeyParts { fn n(&self) -> &BigUint; fn e(&self) -> &BigUint; }
}

/// Big-endian bytes, no leading zero byte (unless the value is zero) — everything that touches this
/// crate's RSA math already speaks big-endian bytes (`bn_from_be`/`bn_to_be`), so this is a near-
/// identity wrapper rather than a real arbitrary-precision integer type.
#[derive(Clone)]
pub struct BigUint(Vec<u8>);
impl BigUint {
    pub fn from_bytes_be(b: &[u8]) -> Self {
        let mut v = b.to_vec();
        while v.len() > 1 && v[0] == 0 { v.remove(0); }
        if v.is_empty() { v.push(0); }
        Self(v)
    }
    pub fn to_bytes_be(&self) -> Vec<u8> { self.0.clone() }
}

#[derive(Clone)]
pub struct RsaPublicKey { n: BigUint, e: BigUint }
impl RsaPublicKey {
    pub fn new(n: BigUint, e: BigUint) -> Result<Self, Error> {
        if n.0.is_empty() || e.0.is_empty() { return Err(Error("empty key component".into())); }
        Ok(Self { n, e })
    }
    fn e_u64(&self) -> u64 { let mut v = 0u64; for &b in &self.e.0 { v = (v << 8) | b as u64; } v }
    pub fn verify(&self, scheme: Pkcs1v15Sign, hash: &[u8], sig: &[u8]) -> Result<(), Error> {
        if rsa_pkcs1_verify_generic(&self.n.0, self.e_u64(), sig, scheme.di, hash) { Ok(()) } else { Err(Error("signature verification failed".into())) }
    }
}
impl traits::PublicKeyParts for RsaPublicKey {
    fn n(&self) -> &BigUint { &self.n }
    fn e(&self) -> &BigUint { &self.e }
}

pub struct RsaPrivateKey { n_be: Vec<u8>, e: u64, d_be: Vec<u8> }
impl RsaPrivateKey {
    /// Unlike the real crate, takes no RNG — we generate our own randomness (see the module doc),
    /// so callers don't need a `rand`-crate generator at all (call sites drop their `thread_rng()`).
    pub fn new(bits: usize) -> Result<Self, Error> {
        let (n_be, e, d_be) = rsa_generate_key(bits);
        Ok(Self { n_be, e, d_be })
    }
    pub fn to_public_key(&self) -> RsaPublicKey {
        RsaPublicKey { n: BigUint::from_bytes_be(&self.n_be), e: BigUint::from_bytes_be(&self.e.to_be_bytes()) }
    }
    pub fn sign(&self, scheme: Pkcs1v15Sign, hash: &[u8]) -> Result<Vec<u8>, Error> {
        Ok(rsa_pkcs1_sign_generic(&self.n_be, &self.d_be, scheme.di, hash))
    }
    /// Mirrors the real crate's `AsRef<RsaPublicKey>` at the call site (`pk.as_ref().verify(...)`);
    /// an owned return works identically there since the result is used immediately.
    pub fn as_ref(&self) -> RsaPublicKey { self.to_public_key() }
}
impl pkcs8::DecodePrivateKey for RsaPrivateKey {
    fn from_pkcs8_der(bytes: &[u8]) -> Result<Self, pkcs8::Error> {
        rsa_from_pkcs8_der(bytes)
            .map(|(n_be, e, d_be)| Self { n_be, e, d_be })
            .ok_or_else(|| pkcs8::Error("malformed RSA PKCS8 DER".into()))
    }
}
impl pkcs8::EncodePrivateKey for RsaPrivateKey {
    fn to_pkcs8_der(&self) -> Result<pkcs8::Document, pkcs8::Error> {
        Ok(pkcs8::Document(rsa_to_pkcs8_der(&self.n_be, self.e, &self.d_be)))
    }
}

#[cfg(test)]
mod keygen_tests {
    use super::*;

    /// A small (fast-to-generate) key for round-trip testing — production code always uses
    /// 2048/3072/4096, but the math is bit-width-generic so a small key exercises the same paths.
    /// 1024 bits (128 bytes) is the floor that still fits a SHA-512 PKCS#1 v1.5 signature (needs
    /// >= 19 + 64 + 11 = 94 bytes) — 512 bits (64 bytes) mathematically cannot, for any RSA impl.
    #[test]
    fn keygen_sign_verify_round_trips_all_hash_sizes() {
        let (n_be, e, d_be) = rsa_generate_key(1024);
        let hash256 = [7u8; 32];
        let sig = rsa_pkcs1_sha256_sign(&n_be, &d_be, &hash256);
        assert!(rsa_pkcs1_sha256_verify(&n_be, e, &sig, &hash256));

        let hash384 = [9u8; 48];
        let sig384 = rsa_pkcs1_sha384_sign(&n_be, &d_be, &hash384);
        assert!(rsa_pkcs1_sha384_verify(&n_be, e, &sig384, &hash384));

        let hash512 = [3u8; 64];
        let sig512 = rsa_pkcs1_sha512_sign(&n_be, &d_be, &hash512);
        assert!(rsa_pkcs1_sha512_verify(&n_be, e, &sig512, &hash512));
    }

    #[test]
    fn tampered_signature_rejected() {
        let (n_be, e, d_be) = rsa_generate_key(512);
        let hash = [1u8; 32];
        let mut sig = rsa_pkcs1_sha256_sign(&n_be, &d_be, &hash);
        *sig.last_mut().unwrap() ^= 1;
        assert!(!rsa_pkcs1_sha256_verify(&n_be, e, &sig, &hash));
    }

    #[test]
    fn pkcs8_der_round_trips() {
        let (n_be, e, d_be) = rsa_generate_key(512);
        let der = rsa_to_pkcs8_der(&n_be, e, &d_be);
        let (n2, e2, d2) = rsa_from_pkcs8_der(&der).unwrap();
        assert_eq!(n2, n_be);
        assert_eq!(e2, e);
        // sign with the decoded d, verify against the original n/e — proves d round-tripped correctly
        let hash = [5u8; 32];
        let sig = rsa_pkcs1_sha256_sign(&n2, &d2, &hash);
        assert!(rsa_pkcs1_sha256_verify(&n_be, e, &sig, &hash));
    }

    #[test]
    fn masquerade_end_to_end() {
        use pkcs8::{DecodePrivateKey, EncodePrivateKey};
        let key = RsaPrivateKey::new(512).unwrap();
        let der = key.to_pkcs8_der().unwrap().to_bytes();
        let restored = RsaPrivateKey::from_pkcs8_der(&der).unwrap();

        let hash = [2u8; 32];
        let sig = restored.sign(Pkcs1v15Sign::new::<sha2::Sha256>(), &hash).unwrap();
        assert!(restored.as_ref().verify(Pkcs1v15Sign::new::<sha2::Sha256>(), &hash, &sig).is_ok());

        let n = BigUint::from_bytes_be(&key.n_be);
        let e = BigUint::from_bytes_be(&key.e.to_be_bytes());
        let pubkey = RsaPublicKey::new(n, e).unwrap();
        assert!(pubkey.verify(Pkcs1v15Sign::new::<sha2::Sha256>(), &hash, &sig).is_ok());

        // tampered signature must be rejected
        let mut bad_sig = sig.clone();
        *bad_sig.last_mut().unwrap() ^= 1;
        assert!(pubkey.verify(Pkcs1v15Sign::new::<sha2::Sha256>(), &hash, &bad_sig).is_err());
    }
}
