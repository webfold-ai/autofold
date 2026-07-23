//! # hashtrinity-crypto — the standard hashes as the hashtrinity fold
//!
//! Every primitive is the ONE fold (`Song/HashCrypto.lean :: md`): the compression round is the
//! trinity **merge**, the hash is the **fold** of it over the padded blocks. `hmac` is the nested
//! fold, `pbkdf2` the iterated fold, `hkdf` extract-then-expand. Output is **bit-identical** to
//! FIPS 180-4 / RFC 2104 / RFC 8018 / RFC 5869, so it drops into TLS/JWT/ed25519/x509 unchanged.
//! The compression round is the only parameter — SHA-512 (next) is the same fold, wider.
//!
//! **Zero dependencies outside `hashtrinity`** (whose `hex` masquerade replaces the `hex` crate).
#![forbid(unsafe_code)]

use hashtrinity::hex::ToHex;

/// Cryptographically-secure random bytes, read directly from the kernel CSPRNG — the one place
/// this crate touches the OS for randomness (salts, nonces, key generation), shared rather than
/// duplicated per-module (`age.rs` had its own private copy before this). `pub`, not `pub(crate)`,
/// since sibling crates (`hashtrinity-webauthn`'s challenge generation) need it too — one RNG read
/// site for the whole ecosystem, not a re-duplicated `/dev/urandom` open per crate.
pub fn rand_bytes(n: usize) -> Vec<u8> {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").expect("open /dev/urandom");
    let mut b = vec![0u8; n];
    f.read_exact(&mut b).expect("read /dev/urandom");
    b
}

mod ed25519;
pub use ed25519::{ed25519_pubkey, ed25519_sign, ed25519_verify, ed25519_sign_daa, x25519};
pub use ed25519::ed25519_compact;
pub mod jwt;
mod ecdsa;
pub use ecdsa::{ecdsa_p256_verify, ecdsa_p256_sign, ecdh_p256, p256_pubkey};
pub mod x509;
pub mod certgen;
pub mod acme;
pub mod keccak;
pub mod blake2;
pub mod ripemd160;
pub mod bech32;
pub mod secp256k1;
pub mod mlkem;
pub mod aes_gcm;
pub mod aes_ctr;
pub mod aes_cbc;
pub use aes_ctr::aes256_ctr;
pub mod chacha_poly;
pub mod quic;
pub mod pwhash;
pub mod scrypt;
pub mod argon2;
pub mod p384;
pub use p384::{ecdsa_p384_verify, ecdsa_p384_sign};
pub mod rsa;
pub use rsa::{rsa_pkcs1_sha256_verify, rsa_pkcs1_sha256_sign, rsa_pss_sha256_sign, rsa_pss_sha256_verify};
pub use rsa::{rsa_pkcs1_sha384_verify, rsa_pkcs1_sha384_sign, rsa_pkcs1_sha512_verify, rsa_pkcs1_sha512_sign};
pub use rsa::rsa_generate_key;
pub mod age;
pub mod blake3;
pub use blake3::{blake3, bao_encode, bao_verify, bao_verify_chunk, Hasher as Blake3Hasher, CHUNK_LEN as BAO_CHUNK_LEN};

// ── SHA-256 (FIPS 180-4): compression `f` folded (`md`) over the padded blocks ────────────────────

const H256: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The compression round — the trinity **merge** `State × Block → State`. This is the only parameter
/// that changes between SHA-256 / SHA-512 / BLAKE3; `sha256` = folding it.
fn compress256(mut h: [u32; 8], blk: &[u8]) -> [u32; 8] {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
        (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
    }
    h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b); h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d); h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    h
}


/// **Streaming SHA-256 — the fold made incremental** (`Song.Table.put` block-by-block; the merge is
/// `compress256`, `merge_is_state_fold`). `new().update(..).finalize()`. The one-shot `sha256` is this
/// with the whole message in one `update` — byte-identical, but now a real streaming hash (no buffering
/// hack in consumers like the rustls `Context`).
#[derive(Clone)]
pub struct Sha256 { h: [u32; 8], buf: [u8; 64], n: usize, total: u64 }
impl Default for Sha256 { fn default() -> Self { Self::new() } }
impl Sha256 {
    pub fn new() -> Self { Self { h: H256, buf: [0; 64], n: 0, total: 0 } }
    /// Absorb bytes — compress every full 64-byte block, buffer the remainder (the incremental `put`).
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.n > 0 {
            let take = (64 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take; data = &data[take..];
            if self.n == 64 { self.h = compress256(self.h, &self.buf); self.n = 0; }
        }
        while data.len() >= 64 { self.h = compress256(self.h, &data[..64]); data = &data[64..]; }
        if !data.is_empty() { self.buf[..data.len()].copy_from_slice(data); self.n = data.len(); }
    }
    /// The length-padded final block(s), folded in. Bit-identical to FIPS 180-4.
    pub fn finalize(self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        let mut tail = self.buf[..self.n].to_vec();
        tail.push(0x80);
        while tail.len() % 64 != 56 { tail.push(0); }
        tail.extend_from_slice(&bits.to_be_bytes());
        let mut h = self.h;
        for b in tail.chunks_exact(64) { h = compress256(h, b); }
        let mut o = [0u8; 32];
        for i in 0..8 { o[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_be_bytes()); }
        o
    }
}

/// SHA-256 = `md`: the fold of the compression over the message. Bit-identical to FIPS 180-4.
pub fn sha256(msg: &[u8]) -> [u8; 32] { let mut s = Sha256::new(); s.update(msg); s.finalize() }

// ── HMAC-SHA256 (RFC 2104) = the NESTED fold ──────────────────────────────────────────────────────

/// HMAC-SHA256 = `H(opad_k ‖ H(ipad_k ‖ m))` — the nested fold, now *streaming* the message (no concat
/// allocation; the pad blocks are absorbed then `msg` flows through). RFC 4231-exact.
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 { k[..32].copy_from_slice(&sha256(key)); } else { k[..key.len()].copy_from_slice(key); }
    let ipad: [u8; 64] = core::array::from_fn(|i| k[i] ^ 0x36);
    let opad: [u8; 64] = core::array::from_fn(|i| k[i] ^ 0x5c);
    let mut inner = Sha256::new(); inner.update(&ipad); inner.update(msg);
    let mut outer = Sha256::new(); outer.update(&opad); outer.update(&inner.finalize());
    outer.finalize()
}

// ── PBKDF2-HMAC-SHA256 (RFC 8018) = the ITERATED fold ─────────────────────────────────────────────

/// PBKDF2 = the fold iterated: `T_i = ⊕_{1..c} U_j`, `U_1 = HMAC(P, S‖INT32BE(i))`, `U_j = HMAC(P, U_{j-1})`.
pub fn pbkdf2_sha256(pass: &[u8], salt: &[u8], iters: u32, dklen: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(dklen);
    let mut i: u32 = 1;
    while out.len() < dklen {
        let mut msg = salt.to_vec();
        msg.extend_from_slice(&i.to_be_bytes());
        let mut u = hmac_sha256(pass, &msg);
        let mut t = u;
        for _ in 1..iters {
            u = hmac_sha256(pass, &u);
            for j in 0..32 {
                t[j] ^= u[j];
            }
        }
        out.extend_from_slice(&t);
        i += 1;
    }
    out.truncate(dklen);
    out
}

// ── HKDF-SHA256 (RFC 5869) = extract + expand ─────────────────────────────────────────────────────

/// HKDF-Extract: `PRK = HMAC(salt, IKM)` (salt defaults to 32 zero bytes). One fold.
pub fn hkdf_extract_sha256(salt: &[u8], ikm: &[u8]) -> [u8; 32] {
    if salt.is_empty() {
        hmac_sha256(&[0u8; 32], ikm)
    } else {
        hmac_sha256(salt, ikm)
    }
}

/// HKDF-Expand: `T(i) = HMAC(PRK, T(i-1)‖info‖i)`, output the first `len` bytes. The iterated fold.
pub fn hkdf_expand_sha256(prk: &[u8], info: &[u8], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut t: Vec<u8> = Vec::new();
    let mut i: u8 = 1;
    while out.len() < len {
        let mut msg = t.clone();
        msg.extend_from_slice(info);
        msg.push(i);
        let block = hmac_sha256(prk, &msg);
        t = block.to_vec();
        out.extend_from_slice(&block);
        i = i.wrapping_add(1);
    }
    out.truncate(len);
    out
}

/// HKDF-SHA256 = extract then expand (RFC 5869).
pub fn hkdf_sha256(salt: &[u8], ikm: &[u8], info: &[u8], len: usize) -> Vec<u8> {
    hkdf_expand_sha256(&hkdf_extract_sha256(salt, ikm), info, len)
}

/// HKDF-SHA384 (RFC 5869) — the same fold, HMAC-SHA384. TLS 1.3 SHA-384 cipher suites.
pub fn hkdf_sha384(salt: &[u8], ikm: &[u8], info: &[u8], len: usize) -> Vec<u8> {
    let prk = hmac_sha384(if salt.is_empty() { &[0u8; 48] } else { salt }, ikm);
    let (mut out, mut t, mut i) = (Vec::with_capacity(len), Vec::new(), 1u8);
    while out.len() < len {
        let mut msg = t.clone(); msg.extend_from_slice(info); msg.push(i);
        let block = hmac_sha384(&prk, &msg); t = block.to_vec(); out.extend_from_slice(&block); i = i.wrapping_add(1);
    }
    out.truncate(len); out
}
/// HKDF-SHA512 (RFC 5869) — HMAC-SHA512 fold.
pub fn hkdf_sha512(salt: &[u8], ikm: &[u8], info: &[u8], len: usize) -> Vec<u8> {
    let prk = hmac_sha512(if salt.is_empty() { &[0u8; 64] } else { salt }, ikm);
    let (mut out, mut t, mut i) = (Vec::with_capacity(len), Vec::new(), 1u8);
    while out.len() < len {
        let mut msg = t.clone(); msg.extend_from_slice(info); msg.push(i);
        let block = hmac_sha512(&prk, &msg); t = block.to_vec(); out.extend_from_slice(&block); i = i.wrapping_add(1);
    }
    out.truncate(len); out
}

// ── SHA-512 (FIPS 180-4): the SAME fold, 64-bit round, 80 constants (ed25519/TLS-384 hash) ─────────

const H512: [u64; 8] = [
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
    0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
];
const K512: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

fn compress512(mut h: [u64; 8], blk: &[u8]) -> [u64; 8] {
    let mut w = [0u64; 80];
    for i in 0..16 {
        w[i] = u64::from_be_bytes(blk[i * 8..i * 8 + 8].try_into().unwrap());
    }
    for i in 16..80 {
        let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
        let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
        (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    for i in 0..80 {
        let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K512[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g; g = f; f = e; e = d.wrapping_add(t1); d = c; c = b; b = a; a = t1.wrapping_add(t2);
    }
    h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b); h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d); h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    h
}


const H384: [u64; 8] = [
    0xcbbb9d5dc1059ed8, 0x629a292a367cd507, 0x9159015a3070dd17, 0x152fecd8f70e5939,
    0x67332667ffc00b31, 0x8eb44a8768581511, 0xdb0c2e0d64f98fa7, 0x47b5481dbefa4fa4,
];

/// **Streaming SHA-512/384 — the same fold, 128-byte blocks, 128-bit length.** `new()` = 512,
/// `new_384()` = the 384 IV. The incremental `put`; the one-shot `sha512`/`sha384` feed one `update`.
#[derive(Clone)]
pub struct Sha512 { h: [u64; 8], buf: [u8; 128], n: usize, total: u128 }
impl Default for Sha512 { fn default() -> Self { Self::new() } }
impl Sha512 {
    pub fn new() -> Self { Self { h: H512, buf: [0; 128], n: 0, total: 0 } }
    pub fn new_384() -> Self { Self { h: H384, buf: [0; 128], n: 0, total: 0 } }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u128);
        if self.n > 0 {
            let take = (128 - self.n).min(data.len());
            self.buf[self.n..self.n + take].copy_from_slice(&data[..take]);
            self.n += take; data = &data[take..];
            if self.n == 128 { self.h = compress512(self.h, &self.buf); self.n = 0; }
        }
        while data.len() >= 128 { self.h = compress512(self.h, &data[..128]); data = &data[128..]; }
        if !data.is_empty() { self.buf[..data.len()].copy_from_slice(data); self.n = data.len(); }
    }
    fn finish(self, out: usize) -> Vec<u8> {
        let bits = self.total.wrapping_mul(8);
        let mut tail = self.buf[..self.n].to_vec();
        tail.push(0x80);
        while tail.len() % 128 != 112 { tail.push(0); }
        tail.extend_from_slice(&bits.to_be_bytes());
        let mut h = self.h;
        for b in tail.chunks_exact(128) { h = compress512(h, b); }
        let mut o = Vec::with_capacity(64);
        for w in &h { o.extend_from_slice(&w.to_be_bytes()); }
        o.truncate(out); o
    }
    pub fn finalize(self) -> [u8; 64] { let mut o = [0u8; 64]; o.copy_from_slice(&self.finish(64)); o }
    pub fn finalize_384(self) -> [u8; 48] { let mut o = [0u8; 48]; o.copy_from_slice(&self.finish(48)); o }
}

/// SHA-512 = `md` at the 64-bit round. Bit-identical to FIPS 180-4.
pub fn sha512(msg: &[u8]) -> [u8; 64] { let mut s = Sha512::new(); s.update(msg); s.finalize() }
/// SHA-384 = SHA-512's fold with the 384 IV, truncated to 48 bytes. The P-384 hash.
pub fn sha384(msg: &[u8]) -> [u8; 48] { let mut s = Sha512::new_384(); s.update(msg); s.finalize_384() }

/// HMAC-SHA512 = the nested fold at 128-byte blocks, streaming the message. RFC 4231-exact.
pub fn hmac_sha512(key: &[u8], msg: &[u8]) -> [u8; 64] {
    let mut k = [0u8; 128];
    if key.len() > 128 { k[..64].copy_from_slice(&sha512(key)); } else { k[..key.len()].copy_from_slice(key); }
    let ipad: [u8; 128] = core::array::from_fn(|i| k[i] ^ 0x36);
    let opad: [u8; 128] = core::array::from_fn(|i| k[i] ^ 0x5c);
    let mut inner = Sha512::new(); inner.update(&ipad); inner.update(msg);
    let mut outer = Sha512::new(); outer.update(&opad); outer.update(&inner.finalize());
    outer.finalize()
}

/// HMAC-SHA384 (128-byte block, SHA-384 output) — the SHA-384 HKDF for TLS 1.3's AES-256-GCM suite.
pub fn hmac_sha384(key: &[u8], msg: &[u8]) -> [u8; 48] {
    let mut k = [0u8; 128];
    if key.len() > 128 { k[..48].copy_from_slice(&sha384(key)); } else { k[..key.len()].copy_from_slice(key); }
    let ipad: [u8; 128] = core::array::from_fn(|i| k[i] ^ 0x36);
    let opad: [u8; 128] = core::array::from_fn(|i| k[i] ^ 0x5c);
    let mut inner = Sha512::new_384(); inner.update(&ipad); inner.update(msg);
    let mut outer = Sha512::new_384(); outer.update(&opad); outer.update(&inner.finalize_384());
    outer.finalize_384()
}

// ── MD5 (RFC 1321): the SAME Merkle–Damgård shape, an older/narrower round ───────────────────────
// Little-endian throughout (message words AND the length suffix) — the one real difference from
// SHA-256/512's big-endian convention above, not a different architecture. Not fit for anything
// collision-security-bearing; the one legitimate use left is exact compat with an external corpus
// already keyed by MD5 (e.g. a threat-intel hash blocklist) — matching, not securing.

const MD5_INIT: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
const MD5_K: [u32; 64] = [
    0xd76a_a478, 0xe8c7_b756, 0x2420_70db, 0xc1bd_ceee, 0xf57c_0faf, 0x4787_c62a, 0xa830_4613, 0xfd46_9501,
    0x6980_98d8, 0x8b44_f7af, 0xffff_5bb1, 0x895c_d7be, 0x6b90_1122, 0xfd98_7193, 0xa679_438e, 0x49b4_0821,
    0xf61e_2562, 0xc040_b340, 0x265e_5a51, 0xe9b6_c7aa, 0xd62f_105d, 0x0244_1453, 0xd8a1_e681, 0xe7d3_fbc8,
    0x21e1_cde6, 0xc337_07d6, 0xf4d5_0d87, 0x455a_14ed, 0xa9e3_e905, 0xfcef_a3f8, 0x676f_02d9, 0x8d2a_4c8a,
    0xfffa_3942, 0x8771_f681, 0x6d9d_6122, 0xfde5_380c, 0xa4be_ea44, 0x4bde_cfa9, 0xf6bb_4b60, 0xbebf_bc70,
    0x289b_7ec6, 0xeaa1_27fa, 0xd4ef_3085, 0x0488_1d05, 0xd9d4_d039, 0xe6db_99e5, 0x1fa2_7cf8, 0xc4ac_5665,
    0xf429_2244, 0x432a_ff97, 0xab94_23a7, 0xfc93_a039, 0x655b_59c3, 0x8f0c_cc92, 0xffef_f47d, 0x8584_5dd1,
    0x6fa8_7e4f, 0xfe2c_e6e0, 0xa301_4314, 0x4e08_11a1, 0xf753_7e82, 0xbd3a_f235, 0x2ad7_d2bb, 0xeb86_d391,
];
const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

fn compress_md5(mut h: [u32; 4], blk: &[u8]) -> [u32; 4] {
    let mut m = [0u32; 16];
    for i in 0..16 {
        m[i] = u32::from_le_bytes([blk[i * 4], blk[i * 4 + 1], blk[i * 4 + 2], blk[i * 4 + 3]]);
    }
    let (mut a, mut b, mut c, mut d) = (h[0], h[1], h[2], h[3]);
    for i in 0..64 {
        let (f, g) = match i {
            0..=15 => ((b & c) | (!b & d), i),
            16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let f = f.wrapping_add(a).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
        a = d; d = c; c = b;
        b = b.wrapping_add(f.rotate_left(MD5_S[i]));
    }
    h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b); h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
    h
}

fn pad64_le(msg: &[u8]) -> Vec<u8> {
    let mut m = msg.to_vec();
    let bitlen = (msg.len() as u64) * 8;
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&bitlen.to_le_bytes()); // little-endian length — MD5's one real divergence from SHA-256/512
    m
}

/// MD5 = the same fold, the RFC 1321 round + little-endian convention. Bit-identical to RFC 1321.
pub fn md5(msg: &[u8]) -> [u8; 16] {
    let m = pad64_le(msg);
    let h = m.chunks_exact(64).fold(MD5_INIT, |acc, blk| compress_md5(acc, blk));
    let mut o = [0u8; 16];
    for i in 0..4 {
        o[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_le_bytes());
    }
    o
}

/// Hex of bytes via hashtrinity's `ToHex` (the `hex` masquerade — no external `hex` crate).
pub fn to_hex(b: &[u8]) -> String {
    b.encode_hex::<String>()
}

/// Constant-time byte-slice compare (no early-exit timing leak on a MAC/token tag) — the
/// `subtle::ConstantTimeEq` replacement. Unequal lengths compare unequal (in non-constant time,
/// same as `subtle`: a length mismatch is not itself a secret worth protecting).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut d = 0u8;
    for i in 0..a.len() {
        d |= a[i] ^ b[i];
    }
    d == 0
}
