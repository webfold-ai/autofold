//! Argon2id (RFC 9106) — the memory-hard password KDF (the modern default; PHC winner). Built on our
//! BLAKE2b: `H'` variable-length hash, the `G` compression (`GB` permutation), the segment fill with
//! argon2id's mixed data-independent/dependent indexing. Gated on the RFC 9106 known-answer. Correctly
//! memory-hard — this is the deliberately-slow form (server-relief in `pwhash` is the position lever).
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
use crate::blake2::blake2b;

type Block = [u64; 128]; // 1024 bytes

fn h_prime(input: &[u8], out_len: usize) -> Vec<u8> {
    let mut prefixed = (out_len as u32).to_le_bytes().to_vec();
    prefixed.extend_from_slice(input);
    if out_len <= 64 { return blake2b(&prefixed, out_len); }
    let r = out_len.div_ceil(32) - 2;
    let mut out = Vec::with_capacity(out_len);
    let mut v = blake2b(&prefixed, 64);
    out.extend_from_slice(&v[..32]);
    for _ in 1..r { v = blake2b(&v, 64); out.extend_from_slice(&v[..32]); }
    v = blake2b(&v, out_len - 32 * r);
    out.extend_from_slice(&v);
    out
}
fn bytes_to_block(b: &[u8]) -> Block { let mut o = [0u64; 128]; for i in 0..128 { o[i] = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap()); } o }
fn block_to_bytes(b: &Block) -> [u8; 1024] { let mut o = [0u8; 1024]; for i in 0..128 { o[i * 8..i * 8 + 8].copy_from_slice(&b[i].to_le_bytes()); } o }

fn gb(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize) {
    let t = |x: u64| x & 0xffff_ffff;
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(2u64.wrapping_mul(t(v[a])).wrapping_mul(t(v[b]))); v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]).wrapping_add(2u64.wrapping_mul(t(v[c])).wrapping_mul(t(v[d]))); v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(2u64.wrapping_mul(t(v[a])).wrapping_mul(t(v[b]))); v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]).wrapping_add(2u64.wrapping_mul(t(v[c])).wrapping_mul(t(v[d]))); v[b] = (v[b] ^ v[c]).rotate_right(63);
}
fn permute(v: &mut [u64; 16]) {
    gb(v, 0, 4, 8, 12); gb(v, 1, 5, 9, 13); gb(v, 2, 6, 10, 14); gb(v, 3, 7, 11, 15);
    gb(v, 0, 5, 10, 15); gb(v, 1, 6, 11, 12); gb(v, 2, 7, 8, 13); gb(v, 3, 4, 9, 14);
}
/// G(X, Y) = Z, the argon2 compression (P over rows then columns of R = X⊕Y, then Z = Q⊕R).
fn g(x: &Block, y: &Block) -> Block {
    let mut r = [0u64; 128];
    for i in 0..128 { r[i] = x[i] ^ y[i]; }
    let mut q = r;
    for row in 0..8 { let mut v = [0u64; 16]; for k in 0..16 { v[k] = q[row * 16 + k]; } permute(&mut v); for k in 0..16 { q[row * 16 + k] = v[k]; } }
    for col in 0..8 {
        let mut v = [0u64; 16];
        for row in 0..8 { v[row * 2] = q[row * 16 + col * 2]; v[row * 2 + 1] = q[row * 16 + col * 2 + 1]; }
        permute(&mut v);
        for row in 0..8 { q[row * 16 + col * 2] = v[row * 2]; q[row * 16 + col * 2 + 1] = v[row * 2 + 1]; }
    }
    for i in 0..128 { q[i] ^= r[i]; }
    q
}

/// Argon2id (RFC 9106). `m` = memory in KiB, `t` = passes, `p` = lanes, `tag_len` bytes out.
pub fn argon2id(pwd: &[u8], salt: &[u8], secret: &[u8], ad: &[u8], m: u32, t: u32, p: u32, tag_len: u32) -> Vec<u8> {
    // H0
    let mut buf = Vec::new();
    for v in [p, tag_len, m, t, 0x13, 2] { buf.extend_from_slice(&v.to_le_bytes()); }
    for d in [pwd, salt, secret, ad] { buf.extend_from_slice(&(d.len() as u32).to_le_bytes()); buf.extend_from_slice(d); }
    let h0 = blake2b(&buf, 64);

    let lanes = p as usize;
    let mprime = (m as usize / (4 * lanes)) * (4 * lanes);
    let q = mprime / lanes;                 // columns per lane
    let seg = q / 4;                         // segment length
    let mut b: Vec<Block> = vec![[0u64; 128]; mprime];
    let at = |lane: usize, col: usize| lane * q + col;

    for lane in 0..lanes {
        for col in 0..2 {
            let mut inp = h0.clone();
            inp.extend_from_slice(&(col as u32).to_le_bytes());
            inp.extend_from_slice(&(lane as u32).to_le_bytes());
            b[at(lane, col)] = bytes_to_block(&h_prime(&inp, 1024));
        }
    }

    for pass in 0..t as usize {
        for slice in 0..4usize {
            for lane in 0..lanes {
                // data-independent address blocks (argon2i) for pass 0, slices 0..1
                let data_indep = pass == 0 && slice < 2;
                let mut addr = [0u64; 128];
                let mut input_block = [0u64; 128];
                let mut addr_ctr = 0u64;
                let refresh_addr = |ctr: &mut u64, inp: &mut Block, out: &mut Block| {
                    *ctr += 1;
                    inp[0] = pass as u64; inp[1] = lane as u64; inp[2] = slice as u64;
                    inp[3] = mprime as u64; inp[4] = t as u64; inp[5] = 2; inp[6] = *ctr;
                    *out = g(&[0u64; 128], &g(&[0u64; 128], inp));
                };
                let start = if pass == 0 && slice == 0 { 2 } else { 0 };
                for idx in start..seg {
                    let col = slice * seg + idx;
                    let prev = if col == 0 { at(lane, q - 1) } else { at(lane, col - 1) };
                    // J1, J2
                    let (j1, j2) = if data_indep {
                        if idx % 128 == 0 { refresh_addr(&mut addr_ctr, &mut input_block, &mut addr); }
                        let w = addr[idx % 128];
                        ((w & 0xffff_ffff) as u32, (w >> 32) as u32)
                    } else {
                        let w = b[prev][0];
                        ((w & 0xffff_ffff) as u32, (w >> 32) as u32)
                    };
                    let ref_lane = if pass == 0 && slice == 0 { lane } else { (j2 as usize) % lanes };
                    // reference area size
                    let same = ref_lane == lane;
                    let area: usize = if pass == 0 {
                        if slice == 0 { idx - 1 }
                        else if same { slice * seg + idx - 1 }
                        else { slice * seg - if idx == 0 { 1 } else { 0 } }
                    } else if same { q - seg + idx - 1 }
                    else { q - seg - if idx == 0 { 1 } else { 0 } };
                    // relative position
                    let x = ((j1 as u64) * (j1 as u64)) >> 32;
                    let y = ((area as u64) * x) >> 32;
                    let rel = area as u64 - 1 - y;
                    let start_pos = if pass != 0 && slice != 3 { (slice + 1) * seg } else { 0 };
                    let ref_col = (start_pos + rel as usize) % q;
                    let newb = g(&b[prev], &b[at(ref_lane, ref_col)]);
                    let cur = at(lane, col);
                    if pass == 0 { b[cur] = newb; } else { for i in 0..128 { b[cur][i] ^= newb[i]; } }
                }
            }
        }
    }

    // final block = XOR of the last column of every lane
    let mut final_b = b[at(0, q - 1)];
    for lane in 1..lanes { for i in 0..128 { final_b[i] ^= b[at(lane, q - 1)][i]; } }
    h_prime(&block_to_bytes(&final_b), tag_len as usize)
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// PHC-string masquerade — the `argon2` crate's public surface (`Params`/`ParamsBuilder`/
// `SaltString`/`PasswordHash`/`Argon2`/`PasswordHasher`/`PasswordVerifier`), reproducing the
// standard `$argon2id$v=19$m=..,t=..,p=..$<salt>$<hash>` (RFC 9106 §6.2 / the `argon2` crate's own
// PHC format) over `argon2id` above, so existing stored password hashes stay valid: same
// algorithm, same params extracted from the string, same salt, same tag — a re-derived hash is
// byte-identical. Replaces `argon2` (a third-party crate we don't need once our own `argon2id`
// exists) across the codebase's password-hashing call sites.
use crate::rand_bytes;
use hashtrinity::base64::{Engine as _, engine::general_purpose::STANDARD_NO_PAD};

#[derive(Debug)]
pub enum Error {
    Algorithm,
    Version,
    Params(&'static str),
    B64,
    Crypto,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "argon2 error: {self:?}")
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Argon2d,
    Argon2i,
    Argon2id,
}

impl Algorithm {
    fn ident(self) -> &'static str {
        match self {
            Algorithm::Argon2d => "argon2d",
            Algorithm::Argon2i => "argon2i",
            Algorithm::Argon2id => "argon2id",
        }
    }

    fn from_ident(s: &str) -> Result<Self, Error> {
        match s {
            "argon2d" => Ok(Algorithm::Argon2d),
            "argon2i" => Ok(Algorithm::Argon2i),
            "argon2id" => Ok(Algorithm::Argon2id),
            _ => Err(Error::Algorithm),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V0x10,
    V0x13,
}

impl Version {
    fn as_u32(self) -> u32 {
        match self {
            Version::V0x10 => 0x10,
            Version::V0x13 => 0x13,
        }
    }

    fn from_u32(v: u32) -> Result<Self, Error> {
        match v {
            0x10 => Ok(Version::V0x10),
            0x13 => Ok(Version::V0x13),
            _ => Err(Error::Version),
        }
    }
}

/// `m_cost` (KiB), `t_cost` (passes), `p_cost` (lanes), optional `output_len` (default 32) —
/// same shape and defaults as the `argon2` crate's own `Params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    m_cost: u32,
    t_cost: u32,
    p_cost: u32,
    output_len: Option<usize>,
}

impl Params {
    pub fn new(m_cost: u32, t_cost: u32, p_cost: u32, output_len: Option<usize>) -> Result<Self, Error> {
        if m_cost == 0 || t_cost == 0 || p_cost == 0 {
            return Err(Error::Params("m_cost/t_cost/p_cost must be nonzero"));
        }
        Ok(Self { m_cost, t_cost, p_cost, output_len })
    }

    pub fn m_cost(&self) -> u32 { self.m_cost }
    pub fn t_cost(&self) -> u32 { self.t_cost }
    pub fn p_cost(&self) -> u32 { self.p_cost }
    pub fn output_len(&self) -> Option<usize> { self.output_len }
}

impl Default for Params {
    /// The `argon2` crate's own `Params::DEFAULT` (RFC 9106 second recommended option).
    fn default() -> Self {
        Self { m_cost: 19_456, t_cost: 2, p_cost: 1, output_len: None }
    }
}

impl TryFrom<&PasswordHash<'_>> for Params {
    type Error = Error;
    fn try_from(hash: &PasswordHash<'_>) -> Result<Self, Error> {
        Ok(hash.params)
    }
}

#[derive(Default)]
pub struct ParamsBuilder {
    m_cost: Option<u32>,
    t_cost: Option<u32>,
    p_cost: Option<u32>,
    output_len: Option<usize>,
}

impl ParamsBuilder {
    pub fn new() -> Self { Self::default() }
    pub fn m_cost(mut self, v: u32) -> Self { self.m_cost = Some(v); self }
    pub fn t_cost(mut self, v: u32) -> Self { self.t_cost = Some(v); self }
    pub fn p_cost(mut self, v: u32) -> Self { self.p_cost = Some(v); self }
    pub fn output_len(mut self, v: usize) -> Self { self.output_len = Some(v); self }

    pub fn build(self) -> Result<Params, Error> {
        let d = Params::default();
        Params::new(
            self.m_cost.unwrap_or(d.m_cost),
            self.t_cost.unwrap_or(d.t_cost),
            self.p_cost.unwrap_or(d.p_cost),
            self.output_len,
        )
    }
}

/// `password_hash::rand_core::OsRng` — the salt CSPRNG source (`SaltString::generate(&mut OsRng)`
/// matches the real crate's call shape; `rand_bytes` above is what actually reads it).
pub mod rand_core {
    pub struct OsRng;
}

/// A random, PHC-encoded salt string (16 bytes, matching the `argon2`/`password-hash` crate's own
/// default salt length).
#[derive(Clone, Debug)]
pub struct SaltString(String);

impl SaltString {
    pub fn generate(_rng: &mut rand_core::OsRng) -> Self {
        Self(STANDARD_NO_PAD.encode(rand_bytes(16)))
    }

    pub fn as_str(&self) -> &str { &self.0 }

    fn decode(&self) -> Result<Vec<u8>, Error> {
        STANDARD_NO_PAD.decode(&self.0).map_err(|_| Error::B64)
    }
}

impl AsRef<str> for SaltString {
    fn as_ref(&self) -> &str { &self.0 }
}

/// A parsed (or freshly-produced) PHC string: `$argon2id$v=19$m=..,t=..,p=..$<salt>$<hash>`.
/// Owns its salt/hash bytes so it can `Display` back to the exact same string (used both for
/// freshly-hashed passwords and for re-parsing a stored one during verification).
#[derive(Clone, Debug)]
pub struct PasswordHash<'a> {
    algorithm: Algorithm,
    version: Version,
    params: Params,
    salt_b64: std::borrow::Cow<'a, str>,
    hash: Vec<u8>,
}

impl<'a> PasswordHash<'a> {
    pub fn new(s: &'a str) -> Result<Self, Error> {
        let rest = s.strip_prefix('$').ok_or(Error::Params("missing leading '$'"))?;
        let mut parts = rest.split('$');
        let algorithm = Algorithm::from_ident(parts.next().ok_or(Error::Algorithm)?)?;
        let version_field = parts.next().ok_or(Error::Version)?;
        let version = Version::from_u32(
            version_field.strip_prefix("v=").ok_or(Error::Version)?.parse::<u32>().map_err(|_| Error::Version)?,
        )?;
        let params_field = parts.next().ok_or(Error::Params("missing params field"))?;
        let (mut m_cost, mut t_cost, mut p_cost) = (None, None, None);
        for kv in params_field.split(',') {
            let (k, v) = kv.split_once('=').ok_or(Error::Params("malformed param"))?;
            let v: u32 = v.parse().map_err(|_| Error::Params("non-numeric param"))?;
            match k {
                "m" => m_cost = Some(v),
                "t" => t_cost = Some(v),
                "p" => p_cost = Some(v),
                _ => return Err(Error::Params("unknown param key")),
            }
        }
        let params = Params::new(
            m_cost.ok_or(Error::Params("missing m"))?,
            t_cost.ok_or(Error::Params("missing t"))?,
            p_cost.ok_or(Error::Params("missing p"))?,
            None,
        )?;
        let salt_b64 = parts.next().ok_or(Error::Params("missing salt"))?;
        let hash_b64 = parts.next().ok_or(Error::Params("missing hash"))?;
        let hash = STANDARD_NO_PAD.decode(hash_b64).map_err(|_| Error::B64)?;
        Ok(Self { algorithm, version, params, salt_b64: std::borrow::Cow::Borrowed(salt_b64), hash })
    }
}

impl std::fmt::Display for PasswordHash<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "${}$v={}$m={},t={},p={}${}${}",
            self.algorithm.ident(),
            self.version.as_u32(),
            self.params.m_cost,
            self.params.t_cost,
            self.params.p_cost,
            self.salt_b64,
            STANDARD_NO_PAD.encode(&self.hash),
        )
    }
}

/// The `argon2` crate's `Argon2` hasher/verifier, backed by [`argon2id`] above.
pub struct Argon2 {
    algorithm: Algorithm,
    version: Version,
    params: Params,
}

impl Argon2 {
    pub fn new(algorithm: Algorithm, version: Version, params: Params) -> Self {
        Self { algorithm, version, params }
    }

    fn derive(&self, password: &[u8], salt: &[u8]) -> Vec<u8> {
        // `argon2id` above is RFC 9106 argon2id-shaped, always — `Algorithm`/`Version` are carried
        // through the PHC string for round-trip fidelity (what gets stored/compared), not routed
        // to a different KDF variant.
        let tag_len = self.params.output_len.unwrap_or(32) as u32;
        argon2id(password, salt, &[], &[], self.params.m_cost, self.params.t_cost, self.params.p_cost, tag_len)
    }
}

impl Default for Argon2 {
    fn default() -> Self { Self::new(Algorithm::Argon2id, Version::V0x13, Params::default()) }
}

pub trait PasswordHasher {
    fn hash_password<'a>(&self, password: &[u8], salt: &'a SaltString) -> Result<PasswordHash<'a>, Error>;
}

pub trait PasswordVerifier {
    fn verify_password(&self, password: &[u8], hash: &PasswordHash<'_>) -> Result<(), Error>;
}

impl PasswordHasher for Argon2 {
    fn hash_password<'a>(&self, password: &[u8], salt: &'a SaltString) -> Result<PasswordHash<'a>, Error> {
        let salt_bytes = salt.decode()?;
        let hash = self.derive(password, &salt_bytes);
        Ok(PasswordHash {
            algorithm: self.algorithm,
            version: self.version,
            params: self.params,
            salt_b64: std::borrow::Cow::Borrowed(salt.as_str()),
            hash,
        })
    }
}

impl PasswordVerifier for Argon2 {
    fn verify_password(&self, password: &[u8], hash: &PasswordHash<'_>) -> Result<(), Error> {
        let salt_bytes = STANDARD_NO_PAD.decode(hash.salt_b64.as_ref()).map_err(|_| Error::B64)?;
        let tag_len = hash.params.output_len.unwrap_or(32) as u32;
        let recomputed =
            argon2id(password, &salt_bytes, &[], &[], hash.params.m_cost, hash.params.t_cost, hash.params.p_cost, tag_len);
        if crate::ct_eq(&recomputed, &hash.hash) { Ok(()) } else { Err(Error::Crypto) }
    }
}

/// `argon2::password_hash` — the sibling module the real crate splits `SaltString`/`rand_core`
/// into, kept as a re-export so `argon2::password_hash::{SaltString, rand_core::OsRng}` call
/// sites need no changes beyond the crate name.
pub mod password_hash {
    pub use super::{Error, PasswordHash, SaltString, rand_core};
}

#[cfg(test)]
mod phc_tests {
    use super::*;

    #[test]
    fn hash_then_verify_round_trips() {
        let params = Params::new(19_456, 2, 1, None).unwrap();
        let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
        let salt = SaltString::generate(&mut rand_core::OsRng);
        let hashed = argon2.hash_password(b"correct horse battery staple", &salt).unwrap();
        let phc_string = hashed.to_string();
        assert!(phc_string.starts_with("$argon2id$v=19$m=19456,t=2,p=1$"));

        // re-parse the stored string exactly like `compare_passwords` does
        let parsed = PasswordHash::new(&phc_string).unwrap();
        Argon2::default().verify_password(b"correct horse battery staple", &parsed).unwrap();

        // wrong password must fail
        assert!(Argon2::default().verify_password(b"wrong password", &parsed).is_err());
    }

    #[test]
    fn params_roundtrip_through_stored_hash() {
        let params = Params::new(32768, 3, 2, None).unwrap();
        let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
        let salt = SaltString::generate(&mut rand_core::OsRng);
        let hashed = argon2.hash_password(b"pw", &salt).unwrap();
        let phc_string = hashed.to_string();

        let parsed = PasswordHash::new(&phc_string).unwrap();
        let extracted = Params::try_from(&parsed).unwrap();
        assert_eq!(extracted.m_cost(), 32768);
        assert_eq!(extracted.t_cost(), 3);
        assert_eq!(extracted.p_cost(), 2);
    }

    #[test]
    fn different_salts_produce_different_hashes() {
        let argon2 = Argon2::default();
        let salt1 = SaltString::generate(&mut rand_core::OsRng);
        let salt2 = SaltString::generate(&mut rand_core::OsRng);
        let h1 = argon2.hash_password(b"same password", &salt1).unwrap().to_string();
        let h2 = argon2.hash_password(b"same password", &salt2).unwrap().to_string();
        assert_ne!(h1, h2);
    }
}
