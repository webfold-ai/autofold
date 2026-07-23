//! Password hashing, the framework way — **security and honest-party latency are separable axes**, and
//! the streaming law separates them by POSITION. The memory-hard fold stays correctly slow (its
//! sequential, data-dependent fill IS the security — it must NEVER be parallelized into an order-free
//! merge, or a GPU attacker parallelizes it and the memory-hardness is gone), but it runs at the CLIENT
//! coordinate, once per login; the SERVER hot path is an O(1) verify (the HashTrinity keep/get face).
//! `x = B/U` positioned: the drag `U` (the fold) at the edge, the boundary `B` (the O(1) verify) at the
//! center. An attacker who steals the DB STILL pays the full fold per guess — brute-force resistance
//! kept, server fast. (The fold below is the argon2-family SHAPE, not RFC 9106 byte-exact; argon2id is
//! the drop-in for it — the architecture is the point.)
use crate::{ct_eq, sha256};

/// A memory-hard KDF core: a sequential fill + **data-dependent addressing** over a working buffer —
/// the property that defeats GPU/ASIC parallelism (an attacker cannot skip the memory or run it wide).
pub fn memory_hard(password: &[u8], salt: &[u8], mem_blocks: usize, passes: usize) -> [u8; 32] {
    let mut mem = vec![[0u8; 32]; mem_blocks];
    let mut seed = Vec::from(password); seed.extend_from_slice(salt);
    mem[0] = sha256(&seed);
    for i in 1..mem_blocks { mem[i] = sha256(&mem[i - 1]); }               // sequential fill
    for _ in 0..passes {
        for i in 0..mem_blocks {
            let prev = mem[(i + mem_blocks - 1) % mem_blocks];
            let j = (u32::from_le_bytes([prev[0], prev[1], prev[2], prev[3]]) as usize) % mem_blocks; // data-dependent index
            let mut buf = [0u8; 64]; buf[..32].copy_from_slice(&prev); buf[32..].copy_from_slice(&mem[j]);
            mem[i] = sha256(&buf);
        }
    }
    let mut all = Vec::with_capacity(mem_blocks * 32);
    for b in &mem { all.extend_from_slice(b); }
    sha256(&all)
}
/// CLIENT (the edge coordinate): the expensive memory-hard fold. This is exactly the attacker's
/// per-guess cost — brute-force resistance lives here, unchanged.
pub fn client_derive(password: &[u8], salt: &[u8], mem_blocks: usize, passes: usize) -> [u8; 32] {
    memory_hard(password, salt, mem_blocks, passes)
}
/// SERVER register: store a fast hash of the client's fold output (never the password). O(1).
pub fn server_store(client_h: &[u8; 32]) -> [u8; 32] { sha256(client_h) }
/// SERVER verify: O(1) — the HashTrinity keep/get face. The hot path bears NONE of the fold's cost.
pub fn server_verify(client_h: &[u8; 32], stored: &[u8; 32]) -> bool { ct_eq(&sha256(client_h), stored) }
