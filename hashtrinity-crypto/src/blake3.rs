//! BLAKE3 — the tree hash iroh's blob layer is built on (content-addressing + bao verified streaming).
//! The compression is 7 rounds of the `g` mixing fold; chunks (1024 B) hash to chaining values that
//! combine in a binary tree; the root compression carries the ROOT flag. Gated on the official test
//! vectors (input byte `i` = `i % 251`). Zero-dep outside `hashtrinity`.
#![allow(clippy::needless_range_loop)]

const IV: [u32; 8] = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19];
const MSGP: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1; const CHUNK_END: u32 = 2; const PARENT: u32 = 4; const ROOT: u32 = 8;
/// BLAKE3's own chunk size in bytes — public so a caller of [`bao_verify_chunk`] can split a blob
/// into the exact chunks the tree is built over (`data.chunks(CHUNK_LEN)`, the last one possibly
/// shorter).
pub const CHUNK_LEN: usize = 1024;
const CHUNK: usize = CHUNK_LEN;

fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx); s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]); s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my); s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]); s[b] = (s[b] ^ s[c]).rotate_right(7);
}
fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]); g(s, 1, 5, 9, 13, m[2], m[3]); g(s, 2, 6, 10, 14, m[4], m[5]); g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]); g(s, 1, 6, 11, 12, m[10], m[11]); g(s, 2, 7, 8, 13, m[12], m[13]); g(s, 3, 4, 9, 14, m[14], m[15]);
}
fn words(block: &[u8]) -> [u32; 16] {
    let mut buf = [0u8; 64]; buf[..block.len()].copy_from_slice(block);
    let mut w = [0u32; 16];
    for i in 0..16 { w[i] = u32::from_le_bytes([buf[4*i], buf[4*i+1], buf[4*i+2], buf[4*i+3]]); }
    w
}
fn compress(cv: &[u32; 8], block: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
    let mut s = [cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7], IV[0], IV[1], IV[2], IV[3], counter as u32, (counter >> 32) as u32, block_len, flags];
    let mut m = *block;
    for i in 0..7 { round(&mut s, &m); if i < 6 { let mut p = [0u32; 16]; for j in 0..16 { p[j] = m[MSGP[j]]; } m = p; } }
    for i in 0..8 { s[i] ^= s[i + 8]; s[i + 8] ^= cv[i]; }
    s
}
fn cv8(o: &[u32; 16]) -> [u32; 8] { [o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]] }

/// Compress one chunk (≤1024 B) — the block chain with CHUNK_START/END flags — returning the full state.
fn chunk_compress(chunk: &[u8], counter: u64, extra: u32) -> [u32; 16] {
    let mut cv = IV;
    let blocks: Vec<&[u8]> = if chunk.is_empty() { vec![&[][..]] } else { chunk.chunks(64).collect() };
    let nb = blocks.len();
    let mut out = [0u32; 16];
    for (i, blk) in blocks.iter().enumerate() {
        let mut flags = 0u32;
        if i == 0 { flags |= CHUNK_START; }
        if i == nb - 1 { flags |= CHUNK_END | extra; } // ROOT belongs only on the final block
        out = compress(&cv, &words(blk), counter, blk.len() as u32, flags);
        cv = cv8(&out);
    }
    out
}
fn parent_compress(l: &[u32; 8], r: &[u32; 8], extra: u32) -> [u32; 16] {
    let mut block = [0u32; 16]; block[..8].copy_from_slice(l); block[8..].copy_from_slice(r);
    compress(&IV, &block, 0, 64, PARENT | extra)
}
fn left_len(n: usize) -> usize { let full = (n - 1) / CHUNK; let mut p = 1usize; while p * 2 <= full { p *= 2; } p * CHUNK }
/// A subtree's chaining value (non-root).
fn subtree(input: &[u8], counter: u64) -> [u32; 8] {
    if input.len() <= CHUNK { return cv8(&chunk_compress(input, counter, 0)); }
    let ll = left_len(input.len());
    let l = subtree(&input[..ll], counter);
    let r = subtree(&input[ll..], counter + (ll / CHUNK) as u64);
    cv8(&parent_compress(&l, &r, 0))
}

/// BLAKE3-256 of `input`. Bit-identical to the reference (the ROOT flag on the final compression).
pub fn blake3(input: &[u8]) -> [u8; 32] {
    let out = if input.len() <= CHUNK {
        chunk_compress(input, 0, ROOT)
    } else {
        let ll = left_len(input.len());
        let l = subtree(&input[..ll], 0);
        let r = subtree(&input[ll..], (ll / CHUNK) as u64);
        parent_compress(&l, &r, ROOT)
    };
    let mut o = [0u8; 32];
    for i in 0..8 { o[4*i..4*i+4].copy_from_slice(&out[i].to_le_bytes()); }
    o
}

/// Incremental BLAKE3 — `new().update(a).update(b).finalize()` is bit-identical to `blake3(a ++
/// b)` (the streaming law: `update` calls concatenate, they don't need to see the whole input up
/// front — `Collapse.stream_exact_general`, "incremental hashing IS this theorem"). A domain-salted,
/// multi-argument hash (`salt`, then a function name, then N args) is exactly this shape: several
/// `update`s, one `finalize`.
///
/// A plain accumulate-then-hash-once wrapper, not a chunk-at-a-time streaming state machine (the
/// ROOT flag can only be assigned once the *whole* input is known, so any BLAKE3 `Hasher` — this
/// one, or the reference implementation — has to buffer until `finalize()` regardless). This is
/// the honest, simple choice for `Hasher`'s actual callers (domain-salted small-argument hashes,
/// never a multi-gigabyte streamed file) — the buffer never grows past what a single `blake3()`
/// call would have needed anyway.
#[derive(Default)]
pub struct Hasher {
    buf: Vec<u8>,
}
impl Hasher {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn update(&mut self, data: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(data);
        self
    }
    #[must_use]
    pub fn finalize(&self) -> [u8; 32] {
        blake3(&self.buf)
    }
}

// ── bao verified streaming (BLAKE3's Merkle-tree streaming — iroh's blob verification) ──────────────
fn cv_bytes(cv: &[u32; 8]) -> [u8; 32] { let mut b = [0u8; 32]; for i in 0..8 { b[4*i..4*i+4].copy_from_slice(&cv[i].to_le_bytes()); } b }
fn cv_from_bytes(b: &[u8]) -> [u32; 8] { let mut cv = [0u32; 8]; for i in 0..8 { cv[i] = u32::from_le_bytes([b[4*i], b[4*i+1], b[4*i+2], b[4*i+3]]); } cv }

fn bao_emit(input: &[u8], counter: u64, ob: &mut Vec<u8>) {
    if input.len() <= CHUNK { return; }
    let ll = left_len(input.len());
    let l = subtree(&input[..ll], counter);
    let r = subtree(&input[ll..], counter + (ll / CHUNK) as u64);
    ob.extend_from_slice(&cv_bytes(&l)); ob.extend_from_slice(&cv_bytes(&r)); // pre-order: parent first
    bao_emit(&input[..ll], counter, ob);
    bao_emit(&input[ll..], counter + (ll / CHUNK) as u64, ob);
}
/// bao outboard encode: `(root, outboard)`. The outboard = 8-byte LE length + the tree's parent CVs in
/// pre-order. `root` equals `blake3(data)`. (Original bao = 1024-B chunks; iroh's bao-tree uses 16-KiB
/// chunk groups — the same structure at a coarser leaf, a parameter change for wire interop.)
pub fn bao_encode(data: &[u8]) -> ([u8; 32], Vec<u8>) {
    let mut ob = (data.len() as u64).to_le_bytes().to_vec();
    bao_emit(data, 0, &mut ob);
    (blake3(data), ob)
}
fn bao_verify_rec(expected: &[u32; 8], input: &[u8], counter: u64, is_root: bool, ob: &[u8], pos: &mut usize) -> bool {
    if input.len() <= CHUNK {
        return cv8(&chunk_compress(input, counter, if is_root { ROOT } else { 0 })) == *expected;
    }
    if *pos + 64 > ob.len() { return false; }
    let l = cv_from_bytes(&ob[*pos..*pos + 32]);
    let r = cv_from_bytes(&ob[*pos + 32..*pos + 64]);
    *pos += 64;
    if cv8(&parent_compress(&l, &r, if is_root { ROOT } else { 0 })) != *expected { return false; } // tamper convicts here
    let ll = left_len(input.len());
    bao_verify_rec(&l, &input[..ll], counter, false, ob, pos)
        && bao_verify_rec(&r, &input[ll..], counter + (ll / CHUNK) as u64, false, ob, pos)
}
/// Verify `data` against a known BLAKE3 `root` using the `outboard` — the verified-streaming check. A
/// tampered byte anywhere fails at the cell (the parent/chunk CV won't match the root). O(n), one pass.
pub fn bao_verify(root: &[u8; 32], outboard: &[u8], data: &[u8]) -> bool {
    if outboard.len() < 8 || u64::from_le_bytes(outboard[..8].try_into().unwrap()) != data.len() as u64 { return false; }
    let mut pos = 8;
    bao_verify_rec(&cv_from_bytes(root), data, 0, true, outboard, &mut pos)
}

/// Internal (parent) nodes in a subtree spanning `n` bytes: `ceil(n/CHUNK) - 1` (0 for a single leaf
/// chunk). Each contributes exactly 64 outboard bytes (two chaining values) in pre-order.
fn internal_node_count(n: usize) -> usize {
    n.div_ceil(CHUNK).saturating_sub(1)
}

/// **Verify ONE chunk's path, not the whole tree — the streaming law applied to bao.** `bao_verify`
/// certifies by walking every chunk (O(n)); this walks only `chunk_index`'s path to the root
/// (O(log(total_len/CHUNK))). The tree's shape is a pure function of `total_len` (`left_len` never
/// looks at data), so the exact pre-order byte offset of every sibling hash `chunk_index` needs is
/// computed directly — no touching, and no even reading, any other chunk's bytes in the outboard.
/// This is exactly "certify once (the outboard, built once by [`bao_encode`]), read at coordinate":
/// fetching chunk `k` of a huge blob (iroh-blobs' actual access pattern) never re-derives the whole
/// tree, only the O(log n) hashes on that one chunk's path.
///
/// `chunk_index` is 0-based; `chunk_data` must be exactly that chunk's bytes (`CHUNK`-sized, except
/// possibly the last chunk of the blob, which may be shorter).
pub fn bao_verify_chunk(root: &[u8; 32], outboard: &[u8], total_len: usize, chunk_index: usize, chunk_data: &[u8]) -> bool {
    if outboard.len() < 8 || u64::from_le_bytes(outboard[..8].try_into().unwrap()) != total_len as u64 {
        return false;
    }
    let ob = &outboard[8..];

    // Descend from the root, recording (sibling_cv, target_is_left) at each level -- root-first.
    let mut path: Vec<([u32; 8], bool)> = Vec::new();
    let (mut lo, mut hi) = (0_usize, total_len);
    let mut ob_off = 0_usize;
    let mut counter = 0_u64;
    while hi - lo > CHUNK {
        if ob_off + 64 > ob.len() {
            return false;
        }
        let l_cv = cv_from_bytes(&ob[ob_off..ob_off + 32]);
        let r_cv = cv_from_bytes(&ob[ob_off + 32..ob_off + 64]);
        let ll = left_len(hi - lo);
        if chunk_index * CHUNK < lo + ll {
            // Target is in the left subtree -- its own pre-order block starts right after this pair.
            path.push((r_cv, true));
            ob_off += 64;
            hi = lo + ll;
        } else {
            // Target is in the right subtree -- skip this pair AND all of the left subtree's nodes.
            path.push((l_cv, false));
            ob_off += 64 + 64 * internal_node_count(ll);
            counter += (ll / CHUNK) as u64;
            lo += ll;
        }
    }

    // The leaf itself carries ROOT only if the whole tree is a single chunk (no path at all).
    let mut cv = cv8(&chunk_compress(chunk_data, counter, if path.is_empty() { ROOT } else { 0 }));
    // Fold back up: the last-pushed level is the innermost; index 0 is the true tree root.
    for (level, &(sibling, target_is_left)) in path.iter().enumerate().rev() {
        let flags = if level == 0 { ROOT } else { 0 };
        cv = if target_is_left { cv8(&parent_compress(&cv, &sibling, flags)) } else { cv8(&parent_compress(&sibling, &cv, flags)) };
    }
    cv == cv_from_bytes(root)
}
