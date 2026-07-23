//! SHA-3 / Keccak (FIPS 202) — the sponge. Distinct from the Merkle–Damgård `md` fold: absorb XORs
//! blocks into a 1600-bit state and permutes (the merge), squeeze reads it out (the get). SHA3-256/512,
//! the SHAKE XOFs, and Keccak-256 (Ethereum's pre-standard variant — same permutation, `0x01` domain).
//! Gated on FIPS 202 known-answers. Zero-dep.

const RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];
const RHO: [u32; 24] = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44];
const PI: [usize; 24] = [10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1];

/// The Keccak-f[1600] permutation — 24 rounds of θ ρ π χ ι over the 5×5 lane state.
fn keccakf(a: &mut [u64; 25]) {
    let mut bc = [0u64; 5];
    for round in 0..24 {
        // θ
        for i in 0..5 { bc[i] = a[i] ^ a[i + 5] ^ a[i + 10] ^ a[i + 15] ^ a[i + 20]; }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) { a[j + i] ^= t; }
        }
        // ρ + π
        let mut t = a[1];
        for i in 0..24 { let j = PI[i]; let tmp = a[j]; a[j] = t.rotate_left(RHO[i]); t = tmp; }
        // χ
        for j in (0..25).step_by(5) {
            for i in 0..5 { bc[i] = a[j + i]; }
            for i in 0..5 { a[j + i] ^= (!bc[(i + 1) % 5]) & bc[(i + 2) % 5]; }
        }
        // ι
        a[0] ^= RC[round];
    }
}

/// The sponge: absorb `input` at `rate` bytes with domain separator `delim`, squeeze `out.len()` bytes.
fn sponge(input: &[u8], rate: usize, delim: u8, out: &mut [u8]) {
    let mut a = [0u64; 25];
    let mut chunks = input.chunks_exact(rate);
    for block in chunks.by_ref() {
        for i in 0..rate / 8 { a[i] ^= u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap()); }
        keccakf(&mut a);
    }
    let rem = chunks.remainder();
    let mut last = [0u8; 200];
    last[..rem.len()].copy_from_slice(rem);
    last[rem.len()] ^= delim;   // domain separator (0x06 SHA3, 0x1f SHAKE, 0x01 Keccak)
    last[rate - 1] ^= 0x80;     // pad10*1 final bit
    for i in 0..rate / 8 { a[i] ^= u64::from_le_bytes(last[i * 8..i * 8 + 8].try_into().unwrap()); }
    keccakf(&mut a);
    let mut done = 0;
    loop {
        let take = (out.len() - done).min(rate);
        for i in 0..take { out[done + i] = (a[i / 8] >> (8 * (i % 8))) as u8; }
        done += take;
        if done >= out.len() { break; }
        keccakf(&mut a);
    }
}

/// SHA3-256 (FIPS 202) — rate 136, domain `0x06`.
pub fn sha3_256(msg: &[u8]) -> [u8; 32] { let mut o = [0u8; 32]; sponge(msg, 136, 0x06, &mut o); o }
/// SHA3-512 (FIPS 202) — rate 72.
pub fn sha3_512(msg: &[u8]) -> [u8; 64] { let mut o = [0u8; 64]; sponge(msg, 72, 0x06, &mut o); o }
/// Keccak-256 — Ethereum's pre-standard SHA-3 (domain `0x01`).
pub fn keccak256(msg: &[u8]) -> [u8; 32] { let mut o = [0u8; 32]; sponge(msg, 136, 0x01, &mut o); o }
/// SHAKE128 XOF — rate 168, domain `0x1f`, arbitrary output length.
pub fn shake128(msg: &[u8], out_len: usize) -> Vec<u8> { let mut o = vec![0u8; out_len]; sponge(msg, 168, 0x1f, &mut o); o }
/// SHAKE256 XOF — rate 136.
pub fn shake256(msg: &[u8], out_len: usize) -> Vec<u8> { let mut o = vec![0u8; out_len]; sponge(msg, 136, 0x1f, &mut o); o }
