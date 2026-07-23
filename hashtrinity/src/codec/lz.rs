//! The LZ face — the suffix web's trinity read for THROUGHPUT (the LZMA structure, our parts).
//!
//! A back-reference is the trinity `{B, B/U, NB}` (see `proof/Substrate/Algebra/NullCell`):
//!   * **B/U — the offset** (`CoordMap`: where this k-gram occurred before), with the rep-distance
//!     SUB-TRINITY (`{rep0 monad, rep1..3 cone, new dark}` — recent offsets are cheap, the locality
//!     sort of `SpectralFold`);
//!   * **B — the run** ([`crate::codec::web::extend`]: how far the monad `1·s=s` carries the copy),
//!     coded as ONE token that advances `L` — O(1) amortized per run, the LZ speed class;
//!   * **NB — the literal** (the byte that broke the copy, the residual) — context-modelled.
//!
//! This is LZMA's exact shape. The one deviation is deliberate and is where we WIN: LZMA models its
//! literal by order-1 + match-byte; we route the NB face through our context-mixer (denser). The token
//! is coded three ways, each the readout its regime asks for (`EntropyFoldReadout`): the binary FLAGS
//! (is_match/is_rep) ride the adaptive range coder (small state, tracks drift by recompute); the length/
//! offset SLOTS (the skewed coordinate) are block-tANS'd (one table lookup/int, `table_is_the_fold`);
//! the equiprobable low bits are a chunk copy (`BitW`, the uniform corner `uniform_code_is_copy`). The
//! range coder is locked by `rc_roundtrip` before any model rides it.

// ── the parse: B/U offset (match-finder + rep0) · B run (extend) · NB literal (order-1) ──

use crate::codec::web::extend;

const MIN_MATCH: usize = 4; // shortest NEW-offset match (must pay a full offset code)
const MIN_REP: usize = 2; // shortest REP match — the offset is a cheap index, so short reps pay off
const HBITS: u32 = 17; // the short (4-byte) hash cache — last position per k-gram
const GOLD32: u32 = 0x9E37_79B1;
const GOLD64: u64 = 0x9E37_79B9_7F4A_7C15;
// the CM's bits/byte on the literal residual — the price of routing a byte to the NB face. A strong
// context-mixer hits ~2–3 on structured data; used to weigh a match token against coding its bytes
// as literals. (Derivable from the cone fraction / a running estimate; a conservative constant here.)
const LIT_EST: usize = 3;

#[inline]
fn hash4(a: &[u8], i: usize) -> usize {
    let v = u32::from_le_bytes(a[i..i + 4].try_into().unwrap());
    (v.wrapping_mul(GOLD32) >> (32 - HBITS)) as usize
}

/// A 4-byte little-endian read — the chain guard's cheap compare (zstd's `MEM_read32`).
#[inline(always)]
fn read4(a: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(a[i..i + 4].try_into().unwrap())
}


/// Move rep index `j` to the front of the recent-offset list (LZMA's rep move-to-front): the offset
/// just used becomes rep0, the cheapest to code next time.
#[inline]
fn mtf(reps: &mut [usize; 4], j: usize) {
    let v = reps[j];
    let mut k = j;
    while k > 0 {
        reps[k] = reps[k - 1];
        k -= 1;
    }
    reps[0] = v;
}

use crate::codec::bits::{BitR, BitW};

/// The match-finder result: `(len, offset, rep_index)` where `rep_index = -1` for a NEW offset.
struct Found {
    len: usize,
    off: usize,
    rep: i32,
}

// ── THE ROW FINDER — SimtSelect's movemask group-probe + CoordinateReadout's tag-confirm ──
// Derived, not copied from zstd: the framework already proves this. A hash row holds `GROUP` recent
// positions with a parallel row of 7-bit TAGS. Finding a match is one `SimtSelect.movemask` — compare
// the target tag against all `GROUP` lanes at once (`_mm_cmpeq_epi8 + _mm_movemask_epi8`, the crate's
// own `FreqLine.match_tag`) — then iterate the set lanes (`firstMatch` = tzcnt). The tag is a
// NON-INJECTIVE coordinate (7 bits), so a lane match is a candidate, not a proof — `extend` confirms
// it (`CoordinateReadout.partial_tag_false_positive`, the depth-2 readout). The dials are the
// framework's: `GROUP = 16` = the SSE lane count (`GroupProbe.winnow_exact`, `∀ w`, schedule-free);
// tag width 7 = maximal (`tag_width_is_maximal`, minimal false-positive) — neither tuned.
//
// RECALL IS SATURATED AT G=16 (measured 2026-07-11, code8 density): pushing the `FinderRecall` dial
// beyond this point moves nothing. A finder-local LANES=32 (two 16-wide glances) at constant window
// (rows halved) held code8 at 3.83 flat and cost enc; at double window (40 MiB, off-L3) STILL 3.83
// and dec cratered 1334→628. zstd-6 reaches denser code with a SMALLER window — so the code density
// gap is NOT finder memory (`FinderRecall` counts capacity; capacity is not the binding constraint
// here). It lives in the parse/coder: the offset+extra-bit `raw` stream is 44.5% of code8 output;
// the lever is offset COST (price-lazy `ParsePrice`, reps), not recall. G=16 stays.

use crate::{group_tag_mask, GROUP}; // the SHARED SwissTable movemask + lane count — one primitive for
                                    // the hashmap (FreqLine) and this match finder (CoordinateReadout)

/// Cap the row table so its footprint (rows·GROUP·5 B) stays L3-resident — the readout must be a CACHE
/// HIT, not a DRAM miss per position (`CoordinateReadout.footprint`). The bound: rows·G·5 B ≤ L3
/// (36 MiB here) ⇒ rows ≤ 2^18 at G=16 (20 MiB). The original cap 2^16 was set against a 40 MiB
/// counterexample with the middle unprobed; the 2026-07-10 single-variable sweep (16/17/18) measured
/// 18 dominant on every axis (prose 2.721→2.801 ratio at flat enc, dec +6%) — `FinderRecall`: window
/// = rows×lanes, and residency, not row count, is the binding constraint. DERIVED, then verified.
const ROW_BITS_CAP: u32 = 18;

/// The row index and 7-bit tag of position `i` — disjoint windows of one mixed hash (`GroupProbe.tagWindow`:
/// the tag is the LOW window, the row the high, so they never alias).
#[inline]
fn row_hash(a: &[u8], i: usize, row_bits: u32) -> (usize, u8) {
    let v = u64::from_le_bytes(unsafe { a.get_unchecked(i..i + 8) }.try_into().unwrap());
    let h = v.wrapping_mul(GOLD64);
    let row = (h >> (64 - row_bits)) as usize;
    let tag = (h & 0x7F) as u8; // 7 bits, high bit clear (never the 0x80 empty sentinel)
    (row, tag)
}

/// The row finder — `GROUP` recent positions per hash row + a parallel tag row, probed by movemask.
struct RowFinder {
    pos: Vec<u32>,  // rows × GROUP: position+1 (0 = empty)
    tags: Vec<u8>,  // rows × GROUP: 7-bit tag (0x80 = empty)
    head: Vec<u8>,  // per-row circular write cursor
    row_bits: u32,
    // the scan's RESERVATION VALUE (ParsePrice.geometric_scan_value/scan_value_antitone):
    // stop the lane walk once the best found crosses l* = log_{1/q}(mu/(c(1-q))) — a
    // threshold, logarithmic in the cost ratio; the inherited 512 was a stab. ME env =
    // calibration harness (hoisted here, read once per finder).
    match_enough: usize,
}
impl RowFinder {
    fn new(nbytes: usize) -> Self {
        // rows ≈ nbytes/GROUP so the table holds ~one slot per byte; clamp to a sane range.
        let row_bits = ((nbytes / GROUP).max(1) as u64).ilog2().clamp(12, ROW_BITS_CAP);
        let rows = 1usize << row_bits;
        RowFinder {
            pos: vec![0u32; rows * GROUP],
            tags: vec![0x80u8; rows * GROUP],
            head: vec![0u8; rows],
            row_bits,
            match_enough: std::env::var("ME")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(MATCH_ENOUGH),
        }
    }
    #[inline]
    fn insert(&mut self, data: &[u8], p: usize, n: usize) {
        if p + 8 > n {
            return;
        }
        let (row, tag) = row_hash(data, p, self.row_bits);
        let base = row * GROUP;
        unsafe {
            let slot = *self.head.get_unchecked(row) as usize;
            *self.pos.get_unchecked_mut(base + slot) = (p + 1) as u32;
            *self.tags.get_unchecked_mut(base + slot) = tag;
            *self.head.get_unchecked_mut(row) = ((slot + 1) & (GROUP - 1)) as u8;
        }
    }
    /// Pull the NEXT probe position's tag+pos rows toward L1 while other work runs — zstd's
    /// lazy_row issues the same pair of `prefetcht0` at hash time (objdump 0xe9b2e). At
    /// `ROW_BITS_CAP = 18` the table is 20 MiB L3-resident, so a cold probe is an L3 hit
    /// (~40 cy) the intervening insert/emit work can hide. (The old "prefetch is neutral"
    /// verdict was measured on the 5 MB L2-resident table — re-tested at 18.)
    #[inline]
    fn prefetch(&self, data: &[u8], i: usize, n: usize) {
        if i + 8 > n {
            return;
        }
        let (row, _) = row_hash(data, i, self.row_bits);
        let base = row * GROUP;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.tags.as_ptr().add(base).cast(), _MM_HINT_T0);
            _mm_prefetch(self.pos.as_ptr().add(base).cast(), _MM_HINT_T0);
        }
    }
    #[inline]
    fn index_span(&mut self, data: &[u8], from: usize, to: usize, n: usize) {
        for k in from..to {
            self.insert(data, k, n);
        }
    }
    /// Find the best token at `i`: the 4 reps (direct) and the row's `GROUP` candidates (movemask +
    /// tzcnt-iterate + `extend`-confirm). The confirm guard skips candidates that can't beat the best.
    #[inline]
    fn find(&self, data: &[u8], i: usize, n: usize, reps: &[usize; 4]) -> Found {
        let worth = |pos: usize, best: usize| {
            best < 4 || i + best >= n || read4(data, i + best - 3) == read4(data, pos + best - 3)
        };
        let (mut brl, mut bro, mut bri) = (0usize, 0usize, -1i32);
        // the candidate GATE before the extend (zstd's MEM_read32 gate, selection-identical
        // grains: 2 bytes for reps — MIN_REP = 2, so shorter is never taken — and 4 bytes for
        // lanes — MIN_MATCH = 4). The ungated loop ran four extends per position and the
        // extend was the finder's hottest region (2026-07-11 annotate, 23% on the 8-byte step).
        for (j, &r) in reps.iter().enumerate() {
            if r > 0 && i >= r && i + 2 <= n && data[i] == data[i - r] && data[i + 1] == data[i - r + 1]
            {
                let l = extend(data, i, i - r);
                if l > brl {
                    brl = l;
                    bro = r;
                    bri = j as i32;
                }
            }
        }
        let (mut bnl, mut bno) = (0usize, 0usize);
        if i + 8 <= n {
            let anchor4 = read4(data, i);
            let (row, tag) = row_hash(data, i, self.row_bits);
            let base = row * GROUP;
            let mut m = group_tag_mask(&self.tags, base, tag);
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1; // clear lowest set lane — the `firstMatch`/tzcnt iterate
                let p = unsafe { *self.pos.get_unchecked(base + lane) } as usize;
                if p != 0 && p - 1 < i && read4(data, p - 1) == anchor4 && worth(p - 1, bnl) {
                    let l = extend(data, i, p - 1);
                    if l > bnl {
                        bnl = l;
                        bno = i - (p - 1);
                        if l >= self.match_enough {
                            break;
                        }
                    }
                }
            }
        }
        let rep_ok = bri >= 0 && brl >= MIN_REP;
        let new_ok = bnl >= MIN_MATCH;
        if rep_ok && (!new_ok || brl + 2 >= bnl) {
            Found { len: brl, off: bro, rep: bri }
        } else if new_ok {
            Found { len: bnl, off: bno, rep: -1 }
        } else {
            Found { len: 0, off: 0, rep: -1 }
        }
    }
}

const MATCH_ENOUGH: usize = 512; // stop the chain walk once a match this long is found


#[inline]
fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        if v < 128 {
            out.push(v as u8);
            break;
        }
        out.push((v % 128 + 128) as u8);
        v /= 128;
    }
}
#[inline]
fn get_uvarint(bytes: &[u8], pos: &mut usize) -> u64 {
    let (mut v, mut mul) = (0u64, 1u64);
    loop {
        let b = bytes[*pos];
        *pos += 1;
        v += u64::from(b % 128) * mul;
        if b < 128 {
            break;
        }
        mul *= 128;
    }
    v
}

// ── THE CELL TABLE — FinderRecall at lanes = 1, the ONE single-cell finder primitive ──
// `FinderRecall`: a finder's memory is rows × lanes. The RowFinder is the lanes = 16 point;
// every other face (fast long/short, turbo) is lanes = 1 — this struct, u32 cells with pos+1
// in the low 24 bits and an 8-bit tag above (footprint beats touch-count, measured 2026-07-11:
// u64 cells +4-5%, split pos/tag arrays in between). Positions wrap mod 2^24 SAFELY: a copy is
// validated by the data (gate + lce), never by the finder's belief — a wrapped candidate either
// truly matches or fails; the window degrades, exactness never.
struct CellTable {
    cells: Vec<u32>,
    bits: u32,
}
impl CellTable {
    fn new(bits: u32) -> Self {
        CellTable { cells: vec![0u32; 1 << bits], bits }
    }
    /// Probe with a mixed hash: returns `(pos+1, stored tag, slot)` — the caller gates on the
    /// tag (rejects only, `CoordinateReadout`) and confirms with the data.
    #[inline(always)]
    fn probe(&self, h: u64) -> (usize, u8, usize) {
        let b = (h >> (64 - self.bits)) as usize;
        let c = unsafe { *self.cells.get_unchecked(b) };
        ((c & 0xFF_FFFF) as usize, (c >> 24) as u8, b)
    }
    #[inline(always)]
    fn insert_at(&mut self, slot: usize, i: usize, tag: u8) {
        unsafe {
            *self.cells.get_unchecked_mut(slot) = ((i + 1) as u32 & 0xFF_FFFF) | (u32::from(tag) << 24);
        }
    }
    #[inline(always)]
    fn insert(&mut self, h: u64, i: usize) {
        let b = (h >> (64 - self.bits)) as usize;
        self.insert_at(b, i, (h >> 8) as u8);
    }
}

// ── THE TURBO FACE — the single-cell finder, for RAW THROUGHPUT ──
// The dense faces above pay for density (16-lane search, reps, entropy coding). The turbo face gives
// ALL of that up for speed: ONE cell probed per position, no entropy — the throughput extreme, the
// mirror of the CM face's density extreme.
//   * the finder is one hash → one cell (`FinderRecall`: G = 1, so the retention window is the row
//     count 2^TURBO_BITS — the capacity, counted, not tuned). The cell carries `pos` plus a stored
//     fingerprint that gates the REJECT path only. NOTE the applicability boundary written in
//     `CoordinateReadout` (2026-07-10): the match VALUE (its length) lives in the source bytes, so
//     `lce` on every ACCEPT is mandatory under ANY confirm mechanism — a fingerprint (tag or stored
//     k-gram) can only save the source touch on rejects, and which fingerprint wins is an empirical
//     cell-layout question (footprint vs false-accept rate), measured in the 2×2 below, not derived.
//   * the scan is a tight inner loop that advances until a match, so the (unpredictable) match/no-match
//     branch mispredicts once PER MATCH, not per position (the mispredict concentrated, not scattered).
//   * a miss-driven STRIDE skips low-participation regions — the finder striding over empty
//     coordinates; incompressible data (f32 weights) flies.
//   * the coder is a byte emit (lz4 token `[litlen:4|matchlen:4]` + varint spills + 3-byte offset),
//     NO entropy — the uniform-copy extreme (`EntropyFoldReadout.uniform_code_is_copy`) taken whole.
//     The 3-byte offset CAPS the window at 2^24: the finder REJECTS farther candidates (`TURBO_MAX_OFF`)
//     — without the cap, offsets ≥ 16 MiB silently truncated into corruption (fixed 2026-07-10,
//     locked by `turbo_far_window` on a 24 MiB input).

const TURBO_BITS: u32 = 18; // hash-table log — the G=1 retention window (FinderRecall), L2-resident
const TURBO_MINM: usize = 4; // shortest match: a 3-byte offset must pay for itself
const TURBO_MAX_OFF: usize = 1 << 24; // the 3-byte-offset window — farther candidates are rejected

#[inline(always)]
fn read8(a: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(unsafe { a.get_unchecked(i..i + 8) }.try_into().unwrap())
}

/// The longest common extension at `(i, j)` — 8 bytes/step, the tail from the first differing byte
/// (`xor` → `trailing_zeros >> 3`). The B-face run length (`extend`), unrolled for the turbo path.
#[inline(always)]
fn lce(a: &[u8], mut i: usize, mut j: usize, n: usize) -> usize {
    let s = i;
    while i + 8 <= n {
        let x = read8(a, i) ^ read8(a, j);
        if x != 0 {
            return i - s + (x.trailing_zeros() as usize >> 3);
        }
        i += 8;
        j += 8;
    }
    i - s
}

#[inline]
fn put_len(o: &mut Vec<u8>, mut v: usize) {
    while v >= 255 {
        o.push(255);
        v -= 255;
    }
    o.push(v as u8);
}
#[inline]
fn get_len(b: &[u8], p: &mut usize) -> usize {
    let mut v = 0usize;
    loop {
        let x = b[*p];
        *p += 1;
        v += x as usize;
        if x != 255 {
            break;
        }
    }
    v
}

/// The turbo finder: one 8-byte-gram hash → one `(pos, tag)` cell. The 2026-07-10 2×2 measurement
/// (confirm mechanism × hash width, single-variable each) fixed both choices:
///   * **hash width owns the ratio** — H8 1.728/2.307 vs H4 1.347/1.828 (prose/code), IDENTICAL
///     across confirm mechanisms: the 8-byte anchor keys the G=1 retention window (`FinderRecall`:
///     same capacity, different retained POPULATION) on rare long-context grams instead of burning
///     it on " the"-class 4-grams.
///   * **the fingerprint owns the speed** — the 1-byte tag beat the stored 4-byte coordinate by
///     13–17% enc at equal ratio (5 B vs 8 B per cell, `footprint_mono`); the lce on ACCEPT is
///     mandatory either way (the `CoordinateReadout` applicability boundary: the match length lives
///     in the source bytes), and its first 8-byte XOR covers bytes 0–7 regardless, so the
///     coordinate's "pre-confirmed 4 bytes" bought nothing.
fn compress_turbo_impl(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut ct = CellTable::new(TURBO_BITS);
    let mut out = Vec::with_capacity(n / 2 + 16);
    put_len(&mut out, n);
    let (mut i, mut lst, mut miss) = (0usize, 0usize, 0usize);
    if n >= 8 {
        'outer: loop {
            let (mpos, mlen, moff);
            loop {
                if i + 8 > n {
                    break 'outer;
                }
                let h = read8(data, i).wrapping_mul(GOLD64);
                let t = (h >> 8) as u8;
                let (p, st, slot) = ct.probe(h);
                ct.insert_at(slot, i, t);
                if p != 0 && st == t && p - 1 < i && i - (p - 1) < TURBO_MAX_OFF {
                    // the tag gates the REJECT path only; lce confirms from 0 (a 2⁻⁸ false-accept
                    // pays one wasted extension) and measures the run — both jobs, one scan.
                    let l = lce(data, i, p - 1, n);
                    if l >= TURBO_MINM {
                        mpos = i;
                        mlen = l;
                        moff = i - (p - 1);
                        break;
                    }
                }
                miss += 1;
                i += 1 + (miss >> 6); // stride: skip low-participation runs
            }
            let litlen = mpos - lst;
            let ml = mlen - TURBO_MINM;
            out.push(((litlen.min(15) << 4) | ml.min(15)) as u8);
            if litlen >= 15 {
                put_len(&mut out, litlen - 15);
            }
            out.extend_from_slice(&data[lst..mpos]);
            out.extend_from_slice(&moff.to_le_bytes()[..3]);
            if ml >= 15 {
                put_len(&mut out, ml - 15);
            }
            i = mpos + mlen;
            lst = i;
            miss = 0;
        }
    }
    // tail: the final literal run (matchlen nibble 0, no offset follows — decode stops at n)
    let litlen = n - lst;
    out.push((litlen.min(15) << 4) as u8);
    if litlen >= 15 {
        put_len(&mut out, litlen - 15);
    }
    out.extend_from_slice(&data[lst..n]);
    out
}

/// Turbo compress — the single-cell throughput face (see the section header). Frame is a self-framed
/// byte stream: `[varint n]` then lz4-style sequences `[tok][litlen spill][literals][off:3][mlen spill]`.
#[must_use]
pub fn compress_turbo(data: &[u8]) -> Vec<u8> {
    compress_turbo_impl(data)
}

/// Copy `len` bytes inside `buf` from `src` to `dst` (`src < dst`), chunked with overshoot ≤ 31
/// into the buffer's slack — the WILDCOPY (`uniform_code_is_copy` at the memory system: a copy
/// is ONE uniform readout). The bounds proof is HOISTED to the single entry assert — the old
/// per-16B slice-indexed loop re-proved it `len/16` times (4 cmp/ja per chunk) and was the
/// hottest region of face decode (2026-07-11 annotate: ~30%, the Peano violation in the copy
/// loop). Close overlap (`gap < 8`) is widened by MEMOIZED sub-offsets (`table_is_the_fold` at
/// the copy: the widening pattern is a pure function of the offset, written down once — the
/// dec32/dec64 tables, zstd_decompress_block.c:808, replacing our recomputed doubling loop);
/// gap ≥ 8 self-replicates at stride 8, gap ≥ 16 at stride 16 (32 B strides measured WORSE,
/// +2.4%: prose matches average ~17 B).
///
/// REJECTED beside this (2026-07-11, do not retry at ≤ 8 MB history): the ring-of-8 match
/// PREFETCH (zstd's Long decoder, STORED_SEQS=8 — decode ahead, track the future `op` as the
/// running ll+ml sum, prefetch `out[pos−off]`): +7% prose / +10% code. zstd's own engage-gate
/// (history > 16 MiB AND long-offset share ≥ 2.73%, zstd_decompress_block.c:2140) is the
/// applicability boundary, confirmed from our side: at ≤ 8 MB the sources are L2/L3-resident
/// and the decode-ahead shuffle costs more than the latency it hides. Retest ONLY behind that
/// gate if we ever bench > 16 MiB inputs (`MemoryLevelParallelism.optimalDepth` sizes the ring
/// at 8 for DRAM-class misses; L2/L3-class misses need depth ≤ 2, which the 4 in-flight
/// sequences of the plain loop already provide).
#[inline]
fn wildcopy_within(buf: &mut [u8], src0: usize, dst0: usize, len: usize) {
    // the ONE guard — proves every unchecked chunk below (and catches corrupt streams: a
    // wrapped `op - off` fails `src0 < dst0`)
    assert!(src0 < dst0 && dst0 + len + 31 <= buf.len(), "wildcopy bounds"); // ≤31 B overshoot (the 2×16 tail)
    if dst0 - src0 >= 16 {
        unsafe { wildcopy_wide(buf.as_mut_ptr(), src0, dst0, len) }
    } else {
        unsafe { wildcopy_close(buf.as_mut_ptr(), src0, dst0, len) }
    }
}

/// The gap ≥ 16 arm: 16 B first chunk (almost always the whole copy), 32 B tail loop.
/// SAFETY: caller proves `src0 < dst0`, `dst0 − src0 ≥ 16`, `dst0 + len + 31 ≤ buf len`.
#[inline]
unsafe fn wildcopy_wide(base: *mut u8, src0: usize, dst0: usize, len: usize) {
    unsafe {
        let mut src = base.add(src0);
        let mut dst = base.add(dst0);
        let end = dst.add(len);
        std::ptr::copy_nonoverlapping(src, dst, 16);
        dst = dst.add(16);
        src = src.add(16);
        while dst < end {
            std::ptr::copy_nonoverlapping(src, dst, 16);
            std::ptr::copy_nonoverlapping(src.add(16), dst.add(16), 16);
            src = src.add(32);
            dst = dst.add(32);
        }
    }
}

/// The gap < 16 arm: widen the offset (memoized sub-offset tables at gap < 8), then 8 B steps.
/// SAFETY: caller proves `src0 < dst0`, `dst0 − src0 < 16`, `dst0 + len + 31 ≤ buf len`.
#[inline]
unsafe fn wildcopy_close(base: *mut u8, src0: usize, dst0: usize, len: usize) {
    unsafe {
        let mut src = base.add(src0);
        let mut dst = base.add(dst0);
        let end = dst.add(len);
        let off = dst0 - src0;
        if off < 8 {
            // spread the offset to ≥ 8: four byte-serial stores (each may read a byte the
            // previous one wrote — the RLE monad `1·s = s` unrolled), then one 4-byte copy at
            // the table-shifted source. New gap = off − DEC32[off] + DEC64[off] ∈ [8, 14].
            const DEC32: [usize; 8] = [0, 1, 2, 1, 4, 4, 4, 4];
            const DEC64: [usize; 8] = [8, 8, 8, 7, 8, 9, 10, 11];
            *dst = *src;
            *dst.add(1) = *src.add(1);
            *dst.add(2) = *src.add(2);
            *dst.add(3) = *src.add(3);
            src = src.add(DEC32[off]);
            std::ptr::copy_nonoverlapping(src, dst.add(4), 4);
            src = src.sub(DEC64[off]).add(8);
            dst = dst.add(8);
            while dst < end {
                std::ptr::copy_nonoverlapping(src, dst, 8);
                src = src.add(8);
                dst = dst.add(8);
            }
        } else {
            // gap 8..15: 8-byte steps never read an unwritten byte
            while dst < end {
                std::ptr::copy_nonoverlapping(src, dst, 8);
                src = src.add(8);
                dst = dst.add(8);
            }
        }
    }
}

/// Inverse of [`compress_turbo`]. Decode into a pre-sized buffer with slack via a cursor — the
/// common token (short literal, short match, room everywhere) takes a FAST PATH: one dominating
/// guard, then fixed-16/32-byte copies that compile to bare moves (the guard subsumes the bounds
/// checks). Long/tail/overlap tokens take the careful path. No byte loops anywhere.
#[must_use]
pub fn decompress_turbo(bytes: &[u8]) -> Vec<u8> {
    let mut p = 0usize;
    let n = get_len(bytes, &mut p);
    let blen = bytes.len();
    let mut out = vec![0u8; n + 64]; // slack absorbs every fast-path overshoot (≤ 47 B past a match end)
    let mut op = 0usize;
    while op < n {
        let tok = bytes[p];
        p += 1;
        let litlen0 = (tok >> 4) as usize;
        let ml0 = (tok & 15) as usize;
        // FAST PATH: in-nibble lengths, input room for a 16 B literal overshoot + 3 offset bytes,
        // output room for the overshoots, and a non-overlapping match — two fixed copies.
        if litlen0 < 15 && ml0 < 15 && p + 19 <= blen && op + 49 <= n + 64 {
            let lit: [u8; 16] = bytes[p..p + 16].try_into().unwrap();
            out[op..op + 16].copy_from_slice(&lit);
            op += litlen0;
            p += litlen0;
            if op >= n {
                break; // the tail token: ml nibble is padding, no offset follows
            }
            let off = (bytes[p] as usize)
                | ((bytes[p + 1] as usize) << 8)
                | ((bytes[p + 2] as usize) << 16);
            p += 3;
            let ml = ml0 + TURBO_MINM; // ≤ 18
            if off >= 18 {
                // fixed 32 B copy covers ml ≤ 18 with overshoot; src is ≥ 18 behind, no overlap
                let src = op - off;
                let a: [u8; 16] = out[src..src + 16].try_into().unwrap();
                let b: [u8; 16] = out[src + 16..src + 32].try_into().unwrap();
                out[op..op + 16].copy_from_slice(&a);
                out[op + 16..op + 32].copy_from_slice(&b);
            } else {
                wildcopy_within(&mut out, op - off, op, ml);
            }
            op += ml;
            continue;
        }
        // CAREFUL PATH: length spills, stream tail, tight output
        let mut litlen = litlen0;
        if litlen == 15 {
            litlen += get_len(bytes, &mut p);
        }
        out[op..op + litlen].copy_from_slice(&bytes[p..p + litlen]);
        op += litlen;
        p += litlen;
        if op >= n {
            break;
        }
        let off = (bytes[p] as usize) | ((bytes[p + 1] as usize) << 8) | ((bytes[p + 2] as usize) << 16);
        p += 3;
        let mut ml = ml0;
        if ml == 15 {
            ml += get_len(bytes, &mut p);
        }
        ml += TURBO_MINM;
        wildcopy_within(&mut out, op - off, op, ml);
        op += ml;
    }
    out.truncate(n);
    out
}

// ── THE SEQ FACE — the flagless sequence stream: zstd's shape, DERIVED (SequenceFraming) ──
// A sequence is ⟨litlen, matchlen, offCode⟩ — one literal run closed by one match, the trailing run
// last. NO flag bits anywhere: `SequenceFraming.sequence_framing_drops_the_flags` proves the framing
// is a bijection with the flagged token stream (the flags are the litlens in unary — Peano marks the
// framing carries as ONE field element each), so the old face's per-token adaptive flag chain coded
// zero information and put a serial range coder on the decode hot path for nothing. Here every stream
// is block-static (`table_is_the_fold`) and decode is pure readouts + copies, with NO adaptive state:
//   * literals — one tans4 block (`kway_stream_decode_exact`: 4 states, one loop);
//   * the three slot streams (ll/ml/off classes) — tans4 per 64K block (drift at block grain);
//   * the class residuals — equiprobable low bits, ONE BitW chunk each (`uniform_code_is_copy`);
//   * the copies — the turbo wildcopy.
// The finder is the RowFinder (G=16: retention window = rows×lanes, `FinderRecall`) with the LZMA
// rep candidates; the emitted offset maps through zstd-style REPCODES (offVal 0..2 = the three most
// recent offsets — tiny exact slots — else off+2), no adaptive state, one predictable decode branch.

const SEQ_MIN_MATCH: usize = 2; // ml is coded as ml−2: reps pay off from 2; new offsets need ≥ 4 (encoder policy)

// ── THE GENERATOR ROUTER — the Kfam min over the basis above {copy}, measured, never dialed ──
// `GeneratorBasis` (sanguine 4cb93bd): an LZ codec is Kfam at basis {copy}; growing the basis is
// free (`Kfam_cons_le`) and strictly wins on generator-shaped streams (`basis_growth_strictly_
// wins`). The Being cell ROTATES (a lossless permutation/bijection exposing lane structure), the
// Null cell then collapses the residual (`null_cell_is_the_entropy_coder`: "the two cells are the
// two halves of a codec"). The router IS the Kfam min: measure the coded size of a sample under
// each coordinate, take the smallest. Measured winners (2026-07-10 genbasis): p4 on f32 lanes
// (weights 1.080→1.175, audio 1.340→1.707), d4 on counters, identity on prose/code.

/// The generator alphabet — the tag is carried in the seq frame. 0 = identity (Kfam's raw arm).
/// Every non-id generator is length-preserving and bijective (`planes4_lossless`, delta = the
/// lag-k prefix-sum inverse), so `rawLen` and the parse are untouched; decode inverts at the end.
fn gen_apply(g: u8, d: &[u8]) -> Vec<u8> {
    match g {
        1 => crate::codec::gen::delta_encode(d, 1),
        2 => crate::codec::gen::delta_encode(d, 4),
        3 => crate::codec::gen::planes_encode(d, 4),
        4 => crate::codec::gen::planes_encode(d, 8),
        t => panic!("gen_apply on tag {t}"),
    }
}
fn gen_invert(g: u8, d: Vec<u8>) -> Vec<u8> {
    match g {
        0 => d,
        1 => crate::codec::gen::delta_decode(&d, 1),
        2 => crate::codec::gen::delta_decode(&d, 4),
        3 => crate::codec::gen::planes_decode(&d, 4),
        4 => crate::codec::gen::planes_decode(&d, 8),
        t => panic!("gen_invert on tag {t}"),
    }
}

/// The Kfam min on a ≤256 KiB sample, in TWO stages (the `CoordinateReadout` shape — the cheap
/// probe gates REJECTS only; an accept pays the full measurement):
///
/// 1. **The entropy gate**: blocked IDEAL size per arm — the Shannon sum over 64 KiB blocks,
///    `NullCellCoding.info_encode`'s exact length (the ALGEBRA prices the gate; only the accept
///    pays the realization). The block grain matters and is derived, not dialed: a transform's
///    gain lives in table LOCALITY (a p4 plane of the 256 KiB sample is 64 KiB — one block per
///    plane; a single-table probe re-mixes the planes and reads ~zero separation, measured
///    2026-07-11: p4 61191 vs id 61175 at one table, 240534 vs 243201 blocked). Prose/code
///    reject every transform here (subtraction raises text entropy; a permutation cannot lower
///    the global histogram) at five histogram passes' cost.
/// 2. **The confirm**: the winning arm, if any, is re-measured against identity with the REAL
///    fast face on the sample (matches included — the gate cannot see that a transform destroys
///    n-grams). Only a strict win routes; ties keep identity, Kfam's free raw arm.
///
/// Both stages are MEASUREMENTS of coded size — the theorem's own metric, never a shape rule.
fn route_gen(data: &[u8]) -> u8 {
    if data.len() < 64 {
        return 0; // below the coded floor every arm is a copy — nothing to measure
    }
    let sample = &data[..data.len().min(LIT_BLOCK)];
    let ent = |t: &[u8]| {
        let mut bits = 0.0f64;
        for ch in t.chunks(LIT_BLOCK / 4) {
            let mut h = [0u32; 256];
            for &b in ch {
                h[usize::from(b)] += 1;
            }
            let n = ch.len() as f64;
            for &c in &h {
                if c > 0 {
                    bits -= f64::from(c) * (f64::from(c) / n).log2();
                }
            }
        }
        bits
    };
    let mut cand = 0u8;
    let mut ce = ent(sample);
    for g in 1..=4u8 {
        let e = ent(&gen_apply(g, sample));
        if e < ce {
            ce = e;
            cand = g;
        }
    }
    if cand == 0 {
        return 0;
    }
    let zi = compress_seq_fast_inner(sample, 0).len();
    let zc = compress_seq_fast_inner(&gen_apply(cand, sample), 0).len();
    if zc < zi {
        cand
    } else {
        0
    }
}

/// Code a value into the seq slot alphabet: 0..15 EXACT (zero residual bits — reps, tiny lens, the
/// mass of the distribution), else a bitlen class (slot 16+, top bit implicit, nbits−1 raw residual
/// bits). One coder for all three fields — ll, ml−2, offVal.
#[inline]
fn enc_len16(v: u32, slots: &mut Vec<u8>, raw: &mut BitW) {
    if v < 16 {
        slots.push(v as u8);
    } else {
        let nbits = 32 - v.leading_zeros(); // ≥ 5
        slots.push((11 + nbits) as u8); // 16..=43
        raw.write(v & ((1 << (nbits - 1)) - 1), nbits - 1);
    }
}
/// REJECTED 2026-07-11: the BRANCHLESS `(base, nbits)` table form — `v = BASE[s] + raw.read(NB[s])`
/// with `read(0) = 0`, zstd's ZSTD_seqSymbol shape taken further than zstd takes it. Branch misses
/// fell 13.6M → 12.0M but cycles rose +13% Dense / +20% fast: the unconditional read puts the
/// SERIAL `bitpos` chain (load → shift → `bitpos += n`) on all three fields of every sequence,
/// where the `s < 16` branch skips it for the exact-slot majority. zstd guards `if (mlBits > 0)`
/// around its own reads for the same reason (zstd_decompress_block.c ZSTD_decodeSequence) — the
/// loop-carried dependency costs more than the mispredicts it removes. The dependency boundary,
/// found a third time (huf interleave, o1 construction, now the bit cursor).
#[inline]
fn dec_len16(slots: &[u8], sp: &mut usize, raw: &mut BitR) -> u32 {
    let s = slots[*sp];
    *sp += 1;
    if s < 16 {
        u32::from(s)
    } else {
        let nbits = u32::from(s) - 11;
        (1 << (nbits - 1)) | raw.read(nbits - 1)
    }
}

/// The slot-stream block: bounded BELOW by header amortization (the norm table must be ≪1% of a
/// block's code), well below stream length so drift is tracked at block grain.
const SLOT_BLOCK: usize = 1 << 16;
/// The literal-stream block (bytes): header amortization bounds it below; per-region tables
/// (drift, per-plane skew) bound it above.
const LIT_BLOCK: usize = 1 << 18;

/// tans4 per 64K-symbol block (drift tracking on the 4-stream kernel, small-alphabet headers).
fn tans4_blocked_at(slots: &[u8], block: usize) -> Vec<u8> {
    let mut out = Vec::new();
    put_uvarint(&mut out, slots.len() as u64);
    for chunk in slots.chunks(block) {
        let c = crate::codec::tans::compress4(chunk);
        put_uvarint(&mut out, c.len() as u64);
        out.extend_from_slice(&c);
    }
    out
}
fn tans4_blocked(slots: &[u8]) -> Vec<u8> {
    tans4_blocked_at(slots, SLOT_BLOCK)
}
fn untans4_blocked(bytes: &[u8], pos: &mut usize) -> Vec<u8> {
    let total = get_uvarint(bytes, pos) as usize;
    let mut out = Vec::with_capacity(total);
    while out.len() < total {
        let clen = get_uvarint(bytes, pos) as usize;
        crate::codec::tans::decompress4_into(&bytes[*pos..*pos + clen], &mut out);
        *pos += clen;
    }
    out
}

/// huf4 per literal block, 64 KiB grain — table LOCALITY one notch FINER than the tans
/// literals: the huf header is 128 B (vs the tans norm table's ~10× more), so the fine grain
/// costs 0.2% and keeps the router's plane transform separated even at the 256 KiB confirm
/// sample, where each plane is 64 KiB (at LIT_BLOCK grain the sample's four planes shared one
/// table, the confirm wrongly rejected p4, and the weights routing regressed — measured).
fn huf_blocked(lits: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_uvarint(&mut out, lits.len() as u64);
    for chunk in lits.chunks(LIT_BLOCK / 4) {
        let c = crate::codec::huf::compress4h(chunk);
        put_uvarint(&mut out, c.len() as u64);
        out.extend_from_slice(&c);
    }
    out
}
fn unhuf_blocked(bytes: &[u8]) -> Vec<u8> {
    let mut pos = 0usize;
    let total = get_uvarint(bytes, &mut pos) as usize;
    let mut out = Vec::with_capacity(total);
    while out.len() < total {
        let clen = get_uvarint(bytes, &mut pos) as usize;
        out.extend_from_slice(&crate::codec::huf::decompress4h(&bytes[pos..pos + clen]));
        pos += clen;
    }
    out
}

/// Map an absolute offset through the 3-entry repcode list (encode side): `offVal` 0..2 name the
/// recents (exact slots), else `off + 2`. The update mirrors the decoder exactly.
#[inline]
fn rep_encode(reps: &mut [usize; 3], off: usize) -> u32 {
    if off == reps[0] {
        0
    } else if off == reps[1] {
        reps.swap(0, 1);
        1
    } else if off == reps[2] {
        *reps = [reps[2], reps[0], reps[1]];
        2
    } else {
        *reps = [off, reps[0], reps[1]];
        (off + 2) as u32
    }
}
#[inline]
fn rep_decode(reps: &mut [usize; 3], off_val: u32) -> usize {
    match off_val {
        0 => reps[0],
        1 => {
            reps.swap(0, 1);
            reps[0]
        }
        2 => {
            *reps = [reps[2], reps[0], reps[1]];
            reps[0]
        }
        v => {
            let off = (v - 2) as usize;
            *reps = [off, reps[0], reps[1]];
            off
        }
    }
}

/// The sequence emitter — ONE emit + frame for every effort level (the format is the face; the
/// finder is the dial, `FinderRecall`).
struct SeqEmit {
    lits: Vec<u8>,
    lls: Vec<u8>,
    mls: Vec<u8>,
    offs: Vec<u8>,
    raw: BitW,
    creps: [usize; 3],
    nseq: u64,
}
impl SeqEmit {
    fn new() -> Self {
        SeqEmit {
            lits: Vec::new(),
            lls: Vec::new(),
            mls: Vec::new(),
            offs: Vec::new(),
            raw: BitW::new(),
            creps: [1, 4, 8],
            nseq: 0,
        }
    }
    /// Emit one sequence ⟨ll, ml−2, offVal⟩ — no flags (`SequenceFraming`): the literal run
    /// `[lst, i)` closed by the match `(len, off)` at `i`.
    #[inline]
    fn push(&mut self, data: &[u8], lst: usize, i: usize, len: usize, off: usize) {
        enc_len16((i - lst) as u32, &mut self.lls, &mut self.raw);
        enc_len16((len - SEQ_MIN_MATCH) as u32, &mut self.mls, &mut self.raw);
        let ov = rep_encode(&mut self.creps, off);
        enc_len16(ov, &mut self.offs, &mut self.raw);
        self.lits.extend_from_slice(&data[lst..i]);
        self.nseq += 1;
    }
    /// Assemble the frame: `[rawLen][nSeq][trailLits][litMode][gen][litSec][llSec][mlSec][offSec]
    /// [rawBits]`. `lit_mode`: 0 = tans4 literals; 2 = CM literals (the hybrid — the density crown
    /// takes the residual the parse leaves, ONE format, one executor). `gen` = the router's basis
    /// coordinate (see `route_gen`); the caller parsed the TRANSFORMED stream, decode inverts last.
    fn finish(mut self, data: &[u8], lst: usize, lit_mode_in: u8, gen: u8) -> Vec<u8> {
        // The literal arm is a MEASURED Kfam min with ONE full-stream encode: fold the trail into
        // the literal stream, decide o0-vs-o1 on a ≤256 KiB sample (`context_table_is_the_fold` —
        // the o1 family wins on residues with byte structure, loses its headers on noise), encode
        // the winner once. The raw-trail arm (mode 0 — protects match-free noise from the coder's
        // ~2% expansion) is priced only when the trail is big enough to matter. Modes:
        // 0 = blocked-o0 lits + RAW trail · 2 = CM lits (hybrid) · 3 = blocked-o0, trail folded ·
        // 4 = context-o1, trail folded.
        let ntrail = data.len() - lst;
        let mut lit_mode = lit_mode_in;
        let mut trail: &[u8] = &[];
        let litc = if lit_mode == 2 {
            self.lits.extend_from_slice(&data[lst..]);
            crate::codec::compress_at(crate::codec::DEFAULT_ORDER, &self.lits)
        } else if lit_mode == 5 {
            // the FAST face's literals — the stateless corner BY FACE POLICY
            // (`PrefixCodeReadout`: no inter-symbol state, the decode chain is a shift; the
            // integer-bit density loss is the face's priced trade, like turbo's no-entropy).
            // `compress4h`'s raw arm still protects match-free noise from expansion.
            let mut folded = std::mem::take(&mut self.lits);
            folded.extend_from_slice(&data[lst..]);
            huf_blocked(&folded)
        } else {
            let nlits = self.lits.len();
            let mut folded = std::mem::take(&mut self.lits);
            folded.extend_from_slice(&data[lst..]);
            let sample = &folded[..folded.len().min(LIT_BLOCK)];
            let s0 = crate::codec::tans::compress4(sample).len();
            let s1 = crate::codec::tans::compress4_o1(sample).len();
            let (cand, mode) = if s1 < s0 {
                (crate::codec::tans::compress4_o1(&folded), 4u8)
            } else {
                (tans4_blocked_at(&folded, LIT_BLOCK), 3u8)
            };
            if ntrail > 4096 {
                let base = tans4_blocked_at(&folded[..nlits], LIT_BLOCK);
                if base.len() + ntrail < cand.len() {
                    lit_mode = 0;
                    trail = &data[lst..];
                    base
                } else {
                    lit_mode = mode;
                    cand
                }
            } else {
                lit_mode = mode;
                cand
            }
        };
        let llc = tans4_blocked(&self.lls);
        let mlc = tans4_blocked(&self.mls);
        let offc = tans4_blocked(&self.offs);
        let rawb = self.raw.finish();
        let mut out = Vec::with_capacity(
            litc.len() + llc.len() + mlc.len() + offc.len() + rawb.len() + trail.len() + 32,
        );
        put_uvarint(&mut out, data.len() as u64);
        put_uvarint(&mut out, self.nseq);
        put_uvarint(&mut out, (data.len() - lst) as u64); // trailLits count (source, both modes)
        out.push(lit_mode);
        out.push(gen);
        put_uvarint(&mut out, litc.len() as u64);
        out.extend_from_slice(&litc);
        out.extend_from_slice(&llc);
        out.extend_from_slice(&mlc);
        out.extend_from_slice(&offc);
        put_uvarint(&mut out, rawb.len() as u64);
        out.extend_from_slice(&rawb);
        out.extend_from_slice(trail);
        out
    }
}

/// Seq compress, Dense effort: the RowFinder parse (G=16 retention window, LZMA rep candidates,
/// greedy) emitting flagless sequences. Same format as [`compress_seq_fast`]; ONE decoder serves
/// both. `SEQ_LAZY` env = the deeper Kfam-min approximation (lookahead 1): measured in the o1 era
/// (2026-07-11) prose 2.8675→2.9017 / code 3.8443→3.9082 at −29% enc, decode-cycles FLAT — the
/// denser point when encode time is cheap; greedy stays the default (zstd-9's enc class).
#[must_use]
pub fn compress_seq(data: &[u8]) -> Vec<u8> {
    let g = route_gen(data);
    if g == 0 {
        return compress_seq_inner(data, 0);
    }
    compress_seq_inner(&gen_apply(g, data), g)
}

/// Seq compress, MAX effort: the cost-optimal parse ([`compress_seq_optimal`]) — the density crown
/// of the seq family. Same format, same fast decode; the encode is slow (zstd-19 class) by
/// construction. The compress-once-load-many profile (.seed serialisation): pay the parse once,
/// win density AND decode speed on every load.
#[must_use]
pub fn compress_max(data: &[u8]) -> Vec<u8> {
    let g = route_gen(data);
    if g == 0 {
        return compress_seq_optimal(data, 0);
    }
    compress_seq_optimal(&gen_apply(g, data), g)
}
/// Derive the parse prices `(μ, L)` in QUARTER-BITS per byte from a 256 KiB sample —
/// `ParsePrice.defer_wins_iff_offset_priced` consumes MEASURED rates, nothing is dialed:
/// μ = the fast face's achieved rate on the sample (this input's residual rate);
/// L = the o1 literal coder's achieved rate on the sample's greedy literals (a single-cell
/// greedy mini-parse collects the literal POPULATION — raw sample bytes would overstate it).
/// Sparse-literal fallback: `L = 2μ`, the zstd corner (`zstd_threshold_is_L_eq_two_mu`).
fn derive_parse_prices(data: &[u8]) -> (i64, i64) {
    let sample = &data[..data.len().min(1 << 18)];
    let sn = sample.len().max(1);
    let muq = ((compress_seq_fast_inner(sample, 0).len() * 32 / sn) as i64).clamp(2, 32);
    let n = sample.len();
    let mut cell = CellTable::new(15);
    let mut lits: Vec<u8> = Vec::new();
    let (mut i, mut lst) = (0usize, 0usize);
    while i + 8 <= n {
        let h = read8(sample, i).wrapping_mul(GOLD64);
        let (p1, tag, slot) = cell.probe(h);
        cell.insert_at(slot, i, (h >> 8) as u8);
        if p1 > 0 && tag == (h >> 8) as u8 {
            let j = p1 - 1;
            if j < i && read4(sample, j) == read4(sample, i) {
                let l = lce(sample, i, j, n);
                if l >= 4 {
                    lits.extend_from_slice(&sample[lst..i]);
                    i += l;
                    lst = i;
                    continue;
                }
            }
        }
        i += 1;
    }
    lits.extend_from_slice(&sample[lst..n]);
    let lq = if lits.len() >= 4096 {
        ((crate::codec::tans::compress4_o1(&lits).len() * 32 / lits.len()) as i64).clamp(2, 32)
    } else {
        2 * muq
    };
    (muq, lq)
}

fn compress_seq_inner(data: &[u8], gen: u8) -> Vec<u8> {
    let n = data.len();
    let mut rf = RowFinder::new(n);
    let mut freps = [0usize; 4]; // the FINDER's rep candidates (search hints, LZMA MTF)
    let mut em = SeqEmit::new();
    // hoisted: NEVER read env in the loop. Dense IS the density face, so price-lazy is ON by
    // default: `ParsePrice.defer_wins_iff_offset_priced` governs each deferral, the depth is only
    // the search bound. depth 2 = the proven μ=4,L=8 corner (`zstd_gain_rule_is_mu_four_L_eight`,
    // zstd-9's lazy). MEASURED 2026-07-11 (code8/prose8): greedy→depth2 code 3.824→3.942, prose
    // 2.877→2.94 at ~1.7× enc, decode +14%; the knee is depth 4 (code 3.964, +0.5% at +50% enc) —
    // env SEQ_LAZY overrides for that deeper search when encode time is free.
    let lazy_depth = std::env::var("SEQ_LAZY").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2);
    let (muq, lq) = if lazy_depth > 0 { derive_parse_prices(data) } else { (4, 8) };
    let (mut i, mut lst) = (0usize, 0usize);
    while i < n {
        let f = rf.find(data, i, n, &freps);
        if f.len == 0 {
            rf.prefetch(data, i + 1, n); // next probe's rows ride the insert work
            rf.insert(data, i, n);
            i += 1;
            continue;
        }
        rf.insert(data, i, n);
        // THE PRICE-LAZY WALK (ParsePrice.defer_wins_iff_offset_priced): slide up to
        // `lazy_depth` positions past the current best start; a later match wins iff
        //   μ·l2 − 4·bl(off2) > μ·l1 − 4·bl(off1) + k·(L − μ)   (quarter-bit ints, k deferred)
        // with bl = offset residual bits (EXACT in our format: the offVal slot carries
        // bitlen−1 raw bits), bl = 0 for a rep. μ, L are DERIVED from this input; zstd's
        // lazy gain rule is the frozen corner μ=4, L=8 (zstd_gain_rule_is_mu_four_L_eight),
        // their depth-2 "+7" a recorded one-unit fudge below the exact 2·(L−μ).
        let (mut start, mut best) = (i, f);
        let mut walked = i; // last position inserted into the finder (span-index resumes after it)
        if lazy_depth > 0 && best.len < MATCH_ENOUGH {
            let price = |g: &Found| -> i64 {
                let b = if g.rep >= 0 { 0 } else { 4 * i64::from(64 - (g.off as u64).leading_zeros()) };
                g.len as i64 * muq - b
            };
            while walked + 1 < n && walked - start < lazy_depth {
                walked += 1;
                rf.insert(data, walked, n);
                let f2 = rf.find(data, walked, n, &freps);
                if f2.len > 0 && price(&f2) > price(&best) + (walked - start) as i64 * (lq - muq) {
                    start = walked;
                    best = f2;
                    if best.len >= MATCH_ENOUGH {
                        break;
                    }
                }
            }
        }
        // backward CATCH-UP (fresh offsets only — a rep's start is already pinned): bytes
        // equal to their offset-back twin belong to the copy, not the literal run
        if best.rep < 0 {
            while start > lst && best.off < start && data[start - 1] == data[start - 1 - best.off] {
                start -= 1;
                best.len += 1;
            }
        }
        em.push(data, lst, start, best.len, best.off);
        if best.rep >= 0 {
            mtf(&mut freps, best.rep as usize);
        } else {
            freps = [best.off, freps[0], freps[1], freps[2]];
        }
        let end = start + best.len;
        rf.prefetch(data, end, n); // next probe's rows ride the span-index + emit work
        rf.index_span(data, walked.max(start) + 1, end, n);
        i = end;
        lst = i;
    }
    em.finish(data, lst, 0, gen)
}

impl RowFinder {
    /// Collect ALL row candidates at `i` (offset, extend-length) for the optimal parse — the
    /// finder returns the full match SET, not just the greedy best, so the DP can price every
    /// offset. Reps are omitted (priced fresh in the DP; the emit's `rep_encode` still codes a
    /// coincidental rep cheaply, so the DP over-estimates and never under-counts).
    #[inline]
    fn candidates(&self, data: &[u8], i: usize, n: usize, out: &mut Vec<(usize, usize)>) {
        out.clear();
        if i + 8 > n {
            return;
        }
        let anchor4 = read4(data, i);
        let (row, tag) = row_hash(data, i, self.row_bits);
        let base = row * GROUP;
        let mut m = group_tag_mask(&self.tags, base, tag);
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            let p = unsafe { *self.pos.get_unchecked(base + lane) } as usize;
            if p != 0 && p - 1 < i && read4(data, p - 1) == anchor4 {
                let l = extend(data, i, p - 1);
                if l >= MIN_MATCH {
                    out.push((i - (p - 1), l));
                }
            }
        }
    }
}

/// The number of match lengths per candidate the DP prices explicitly. Beyond a match this long,
/// literals never win, so the maximal length is priced alone; below it, EVERY length is a distinct
/// DP edge (the non-greedy alignment freedom — take fewer bytes now to reach a cheaper next match).
const OPT_LEN_CAP: usize = 64;

/// Seq compress, OPTIMAL effort: the cost-minimising parse (`ParsePrice` prices, a forward
/// shortest-path DP over positions). Unlike greedy/lazy it prices EVERY offset by its bitlength,
/// so it prefers cheaper/closer offsets — directly shrinking the offset budget (the 44.5% of the
/// code8 output that is fresh-offset bits). Slow enc (zstd-19 class) by construction; decode is
/// the SAME format, unchanged.
fn compress_seq_optimal(data: &[u8], gen: u8) -> Vec<u8> {
    let n = data.len();
    if n < 256 {
        return compress_seq_inner(data, gen);
    }
    let mut rf = RowFinder::new(n);
    let (_muq, lq) = derive_parse_prices(data);
    let litq = lq.max(1); // quarter-bits per literal byte
    const SLOT_QB: i64 = 20; // ~5 bits: the tANS-coded slot symbol's average price
    let off_qb = |off: usize| -> i64 {
        let v = (off + 2) as u64; // enc_len16 codes off+2
        SLOT_QB + if v < 16 { 0 } else { 4 * (63 - v.leading_zeros() as i64) }
    };
    let ml_qb = |mlv: usize| -> i64 {
        let v = mlv as u64;
        SLOT_QB + if v < 16 { 0 } else { 4 * (63 - v.leading_zeros() as i64) }
    };
    const INF: i64 = i64::MAX / 4;
    let mut cost = vec![INF; n + 1];
    let mut bp = vec![(0u32, 0u32, 0u32); n + 1]; // (prev_pos, off | 0=literal, len)
    cost[0] = 0;
    let mut cand: Vec<(usize, usize)> = Vec::with_capacity(GROUP);
    for i in 0..n {
        let ci = cost[i];
        if ci >= INF {
            rf.insert(data, i, n);
            continue;
        }
        // literal edge
        if ci + litq < cost[i + 1] {
            cost[i + 1] = ci + litq;
            bp[i + 1] = (i as u32, 0, 0);
        }
        rf.insert(data, i, n);
        rf.candidates(data, i, n, &mut cand);
        for &(off, maxlen) in &cand {
            let base = ci + SLOT_QB + off_qb(off); // ll-symbol + off code
            let cap = maxlen.min(OPT_LEN_CAP);
            let mut l = MIN_MATCH;
            while l <= cap {
                let c = base + ml_qb(l - SEQ_MIN_MATCH);
                if c < cost[i + l] {
                    cost[i + l] = c;
                    bp[i + l] = (i as u32, off as u32, l as u32);
                }
                l += 1;
            }
            if maxlen > cap {
                let c = base + ml_qb(maxlen - SEQ_MIN_MATCH);
                if c < cost[i + maxlen] {
                    cost[i + maxlen] = c;
                    bp[i + maxlen] = (i as u32, off as u32, maxlen as u32);
                }
            }
        }
    }
    // backtrack: collect (start, off, len) matches from n to 0
    let mut steps: Vec<(usize, usize, usize)> = Vec::new();
    let mut pos = n;
    while pos > 0 {
        let (prev, off, len) = bp[pos];
        if off != 0 {
            steps.push((prev as usize, off as usize, len as usize));
        }
        pos = prev as usize;
    }
    steps.reverse();
    // forward emit
    let mut em = SeqEmit::new();
    let mut lst = 0usize;
    for (start, off, len) in steps {
        em.push(data, lst, start, len, off);
        lst = start + len;
    }
    em.finish(data, lst, 0, gen)
}

/// Seq compress, Fast effort: the turbo single-cell finder (t8, `FinderRecall` G=1) driving the
/// SAME sequence format — zstd-1's class, our parts.
#[must_use]
pub fn compress_seq_fast(data: &[u8]) -> Vec<u8> {
    let g = route_gen(data);
    if g == 0 {
        return compress_seq_fast_inner(data, 0);
    }
    compress_seq_fast_inner(&gen_apply(g, data), g)
}
fn compress_seq_fast_inner(data: &[u8], gen: u8) -> Vec<u8> {
    // THE DOUBLE-FAST FINDER (zstd_double_fast.c, read at source; our parts kept): a LONG
    // 8-byte anchor (rare, high-precision — keys the FinderRecall window on long context)
    // plus a SHORT 5-byte anchor (catches the 4-7 B matches a t8 finder cannot see at all).
    // Priority per position: rep0 (the monad) -> long -> short-then-try-longer-at-i+1 (their
    // _search_next_long: a short match is accepted only after the next position fails to
    // offer a long one). After EVERY match: backward CATCH-UP (the match start walks left
    // over pending literals — bytes that equal their offset-back twin belong to the copy,
    // not the literal run) and sparse in-match insertion (start+2, end-2 — their pattern;
    // full span indexing is the Dense face's job).
    let n = data.len();
    const SBITS: u32 = 17; // the short table: 2^17 cells, L2-resident
    let mut lcell = CellTable::new(TURBO_BITS); // the long 8-byte-anchor window
    let mut scell = CellTable::new(SBITS); // the short 5-byte-anchor window
    let mut em = SeqEmit::new();
    let (mut i, mut lst, mut miss) = (0usize, 0usize, 0usize);
    // THE MIXTURE-POSTERIOR STRIDE (StrideSampling.mixture_stride_sq, sanguine 367266f):
    // s*(k)^2 = A·(k+1)(k+2) + B·(k+2) — the sqrt law at short runs (B = probe/lateness
    // cost), the LINEAR tail at long runs (slope sqrt(A) = the incompressibility odds —
    // the folklore ramp, now derived). Incremental bump, no sqrt, ~one compare per miss.
    // STRIDE_AB="an/ad,bn/bd" = the calibration harness (hoisted); frozen after the sweep.
    let ((an, ad), (bn, bd)) = std::env::var("STRIDE_AB")
        .ok()
        .and_then(|v| {
            let mut parts = v.split(',');
            let frac = |t: &str| -> Option<(u64, u64)> {
                let mut it = t.split('/');
                Some((it.next()?.parse().ok()?, it.next().unwrap_or("1").parse().ok()?))
            };
            let a = frac(parts.next()?)?;
            let b = frac(parts.next()?)?;
            Some((a, b))
        })
        .unwrap_or(((1, 4096), (1, 16)));
    // the DEFERRAL threshold (ParsePrice.defer_wins_iff, sanguine fc2fff5): defer a short
    // match for a longer long-match at i+1 iff l1 > l + t, t = ceil(L/mu - 1) — the literal's
    // coded price L over the stream's residual rate mu. zstd's uncommented "+1" is the corner
    // L = 2mu (zstd_threshold_is_L_eq_two_mu); our huf literals price L/mu AT the 0/1 boundary
    // (measured sweep 2026-07-11: t=0 weakly dominates — code 3.5906 vs 3.5894, prose flat,
    // weights/audio flat — the denser-literal direction the theorem predicts). Default 0,
    // derived + measured; DEFER_T = the calibration harness (hoisted).
    let defer_t = std::env::var("DEFER_T").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let mut stride = 1u64;
    macro_rules! h8 {
        ($i:expr) => {
            read8(data, $i).wrapping_mul(GOLD64)
        };
    }
    macro_rules! h5 {
        ($i:expr) => {
            (read8(data, $i) & 0xFF_FFFF_FFFF).wrapping_mul(GOLD64)
        };
    }
    if n >= 8 {
        'outer: loop {
            let (mut mpos, mut mlen, mut moff);
            loop {
                if i + 8 > n {
                    break 'outer;
                }
                // the rep probe is DEAD at a match end (ParsePrice.rep_probe_at_match_end_
                // is_dead): lce-maximality means the first byte already differs from one
                // rep0-offset back — zstd's uncommented ip+1 rep check, derived. `i == lst`
                // marks exactly that position (and the harmless stream start).
                let r0 = em.creps[0];
                if i != lst && i >= r0 && read4(data, i) == read4(data, i - r0) {
                    let l = lce(data, i, i - r0, n);
                    if l >= MIN_MATCH {
                        mpos = i;
                        mlen = l;
                        moff = r0;
                        break;
                    }
                }
                let hl = h8!(i);
                let tl = (hl >> 8) as u8;
                let (pl, sl, bl) = lcell.probe(hl);
                let hs = h5!(i);
                let ts = (hs >> 8) as u8;
                let (ps, ss, bs) = scell.probe(hs);
                lcell.insert_at(bl, i, tl);
                scell.insert_at(bs, i, ts);
                // long first — an 8-byte anchor hit is almost always the better program
                if pl != 0 && sl == tl && pl - 1 < i {
                    let l = lce(data, i, pl - 1, n);
                    if l >= MIN_MATCH {
                        mpos = i;
                        mlen = l;
                        moff = i - (pl - 1);
                        break;
                    }
                }
                // short anchor: accept only if the NEXT position offers no long match
                if ps != 0 && ss == ts && ps - 1 < i && read4(data, ps - 1) == read4(data, i) {
                    let l = lce(data, i, ps - 1, n);
                    if l >= MIN_MATCH {
                        mpos = i;
                        mlen = l;
                        moff = i - (ps - 1);
                        if i + 9 <= n {
                            let hl1 = h8!(i + 1);
                            let tl1 = (hl1 >> 8) as u8;
                            let (pl1, sl1, _) = lcell.probe(hl1);
                            if pl1 != 0 && sl1 == tl1 && pl1 - 1 < i + 1 {
                                let l1 = lce(data, i + 1, pl1 - 1, n);
                                if l1 > l + defer_t {
                                    mpos = i + 1;
                                    mlen = l1;
                                    moff = i + 1 - (pl1 - 1);
                                }
                            }
                        }
                        break;
                    }
                }
                miss += 1;
                let k = miss as u64;
                while (stride + 1) * (stride + 1) * ad * bd
                    <= (k + 1) * (k + 2) * an * bd + (k + 2) * bn * ad
                {
                    stride += 1;
                }
                i += stride as usize;
            }
            // backward catch-up: literals that equal their offset-back twin join the copy
            while mpos > lst && mpos > moff && data[mpos - 1] == data[mpos - 1 - moff] {
                mpos -= 1;
                mlen += 1;
            }
            em.push(data, lst, mpos, mlen, moff);
            let end = mpos + mlen;
            // sparse in-match insertion (start+2, end-2): keeps long matches findable without
            // the Dense face's full span indexing
            for k in [mpos + 2, end.saturating_sub(2)] {
                if k + 8 <= n && k < end {
                    lcell.insert(h8!(k), k);
                    scell.insert(h5!(k), k);
                }
            }
            i = end;
            lst = i;
            miss = 0;
            stride = 1;
        }
    }
    em.finish(data, lst, 5, gen) // huf literals — the Fast face's stateless corner
}

/// Inverse of [`compress_seq`] — bulk-pre-decode every stream (tans4), then ONE executor loop:
/// per sequence, three slot reads + the raw residuals + a rep branch + two copies. No entropy
/// table walk and no adaptive state inside the loop (the zstd decode shape, our parts).
///
/// The pre-decoded slot `Vec`s are MEASURED cheaper than fusing the slot decode into the loop
/// (zstd-style, no materialization): the fused pull-cursor was built and rejected 2026-07-11 —
/// +17% cycles prose / +11% code, +12% INSTRUCTIONS at IPC ~4 (throughput-bound, not latency).
/// The arrays cost ~1 insn/symbol each way (L2-resident, ~2 MB); any in-place cursor over the
/// blocked 4-stream frames pays 3-4 insn/symbol in block/stream/raw-escape checks, and pulling
/// quarters in order serializes the 4-way chain besides. zstd's fusion is free only because
/// their block is ONE serial bit-container with always-on extra-bits; our format isn't.
#[must_use]
pub fn decompress_seq(bytes: &[u8]) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        return unsafe { decompress_seq_bmi2(bytes) };
    }
    decompress_seq_impl(bytes)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn decompress_seq_bmi2(bytes: &[u8]) -> Vec<u8> {
    decompress_seq_impl(bytes)
}
#[inline(always)]
fn decompress_seq_impl(bytes: &[u8]) -> Vec<u8> {
    let mut p = 0usize;
    let n = get_uvarint(bytes, &mut p) as usize;
    let nseq = get_uvarint(bytes, &mut p) as usize;
    let ntrail = get_uvarint(bytes, &mut p) as usize;
    let lit_mode = bytes[p];
    p += 1;
    let gen = bytes[p];
    p += 1;
    let litlen = get_uvarint(bytes, &mut p) as usize;
    let lits = if lit_mode == 2 {
        crate::codec::decompress_framed(&bytes[p..p + litlen])
    } else if lit_mode == 4 {
        crate::codec::tans::decompress4_o1(&bytes[p..p + litlen])
    } else if lit_mode == 5 {
        unhuf_blocked(&bytes[p..p + litlen])
    } else {
        let mut lp0 = p;
        untans4_blocked(bytes, &mut lp0)
    };
    p += litlen;
    let lls = untans4_blocked(bytes, &mut p);
    let mls = untans4_blocked(bytes, &mut p);
    let offs = untans4_blocked(bytes, &mut p);
    let rawlen = get_uvarint(bytes, &mut p) as usize;
    let mut raw = BitR::new(&bytes[p..p + rawlen]);
    p += rawlen;
    let mut creps = [1usize, 4, 8];
    let mut out = vec![0u8; n + 64]; // wildcopy slack
    let (mut op, mut lp) = (0usize, 0usize);
    let (mut llp, mut mlp, mut ofp) = (0usize, 0usize, 0usize);
    for _ in 0..nseq {
        // decode ALL THREE fields before any copy — the match-source address `op+ll−off` is
        // live before the literal move issues, so the OoO window overlaps its L2-class load
        // (annotate 2026-07-11: that ONE load held 26% of the executor) with the copies
        let ll = dec_len16(&lls, &mut llp, &mut raw) as usize;
        let ml = dec_len16(&mls, &mut mlp, &mut raw) as usize + SEQ_MIN_MATCH;
        let off_val = dec_len16(&offs, &mut ofp, &mut raw);
        let off = rep_decode(&mut creps, off_val);
        // ONE dominating edge filter (zstd's execSequenceEnd cut; `DeterministicTrips` — the
        // hoisted guard proves every copy below): literal room incl. the ≤31 B overshoot,
        // output room for both copies' overshoot, match source inside the written prefix.
        if lp + ll + 32 <= lits.len() && op + ll + ml + 32 <= n + 64 && off <= op + ll {
            unsafe {
                let lsrc = lits.as_ptr().add(lp);
                let base = out.as_mut_ptr();
                // literals: one UNCONDITIONAL 16 B move; the > 16 tail is the unlikely arm
                // (zstd's bet, zstd_decompress_block.c ZSTD_execSequence: "litLength <= 16
                // is nearly always true")
                std::ptr::copy_nonoverlapping(lsrc, base.add(op), 16);
                if ll > 16 {
                    let (mut s, mut d, e) = (lsrc.add(16), base.add(op + 16), base.add(op + ll));
                    while d < e {
                        std::ptr::copy_nonoverlapping(s, d, 16);
                        s = s.add(16);
                        d = d.add(16);
                    }
                }
                op += ll;
                lp += ll;
                // match: the LIKELY wide arm first (nearly all offsets ≥ 16), overlap spread else
                if off >= 16 {
                    wildcopy_wide(base, op - off, op, ml);
                } else {
                    wildcopy_close(base, op - off, op, ml);
                }
                op += ml;
            }
        } else {
            // CAREFUL PATH: stream tail / long-literal squeeze / corrupt input (bounds-checked)
            out[op..op + ll].copy_from_slice(&lits[lp..lp + ll]);
            op += ll;
            lp += ll;
            wildcopy_within(&mut out, op - off, op, ml);
            op += ml;
        }
    }
    if lit_mode >= 2 {
        out[op..op + ntrail].copy_from_slice(&lits[lp..lp + ntrail]);
    } else {
        out[op..op + ntrail].copy_from_slice(&bytes[p..p + ntrail]);
    }
    out.truncate(n);
    gen_invert(gen, out) // the Being-cell rotation undone LAST (encode applied it first)
}

// ── THE PUBLIC MID FACE — seq Dense under the historical names; hybrid = same format, CM literals ──

/// The mid face: seq Dense (see [`compress_seq`]). The LZMA-shaped face this replaced lived here
/// until 2026-07-10; `SequenceFraming` proves its per-token flags coded zero information, and the
/// measured verdict was strict domination (ratio +3.9%, dec 3.3×, equal enc).
#[must_use]
pub fn compress(data: &[u8]) -> Vec<u8> {
    compress_seq(data)
}
/// Inverse of [`compress`].
#[must_use]
pub fn decompress(bytes: &[u8]) -> Vec<u8> {
    decompress_seq(bytes)
}

/// Derive `lit_est` — the CM's ACTUAL bits/byte on the literal residual, so the hybrid router
/// weighs a match against the CM's real price, not a dialed constant. Parse a prefix, CM-compress
/// its literals, read the achieved rate. `LIT_EST` env forces a value.
fn derive_lit_est(data: &[u8]) -> f64 {
    if let Some(v) = std::env::var("LIT_EST").ok().and_then(|s| s.parse::<f64>().ok()) {
        return v;
    }
    let sample = &data[..data.len().min(1 << 19)];
    let (em, _lst) = parse_hybrid_seq(sample, LIT_EST as f64);
    if em.lits.len() < 4096 {
        return LIT_EST as f64;
    }
    let litc = crate::codec::cm::compress(crate::codec::DEFAULT_ORDER, &em.lits);
    (8.0 * litc.len() as f64 / em.lits.len() as f64).clamp(0.5, 8.0)
}

/// The hybrid parse — THE ROUTER: at each byte, take the match only when its token codes CHEAPER
/// than the CM would code those bytes as literals (`lit_est` b/B). Prose's short far-matches route
/// to the CM (density); repetition's long runs route to sequences (throughput). The mix is the
/// data's shape, decided per byte, not dialed. Single-slot hash4 finder + rep0 (the price gate
/// makes deep search pointless — the CM outbids marginal matches anyway).
fn parse_hybrid_seq(data: &[u8], lit_est: f64) -> (SeqEmit, usize) {
    let n = data.len();
    let mut htab = vec![0u32; 1usize << HBITS];
    let mut em = SeqEmit::new();
    let (mut rep0, mut i, mut lst) = (0usize, 0usize, 0usize);
    while i < n {
        let (mut best_len, mut best_off) = (0usize, 0usize);
        if rep0 > 0 && i >= rep0 {
            let l = extend(data, i, i - rep0);
            if l >= MIN_MATCH {
                best_len = l;
                best_off = rep0;
            }
        }
        if i + MIN_MATCH <= n {
            let h = hash4(data, i);
            let p = htab[h] as usize;
            if p != 0 && p - 1 < i {
                let l = extend(data, i, p - 1);
                if l >= MIN_MATCH && l > best_len {
                    best_len = l;
                    best_off = i - (p - 1);
                }
            }
            htab[h] = (i + 1) as u32;
        }
        let take = best_len >= MIN_MATCH && {
            let bitlen = |x: usize| 32 - (x as u32).leading_zeros();
            let lc = 2 * bitlen(best_len - MIN_MATCH + 1);
            let mc = if best_off == rep0 { 2 + lc } else { 2 + 2 * bitlen(best_off) + lc };
            (mc as f64) < best_len as f64 * lit_est
        };
        if take {
            em.push(data, lst, i, best_len, best_off);
            rep0 = best_off;
            let end = i + best_len;
            let mut k = i + 1;
            while k < end && k + MIN_MATCH <= n {
                htab[hash4(data, k)] = (k + 1) as u32;
                k += 1;
            }
            i = end;
            lst = i;
        } else {
            i += 1;
        }
    }
    (em, lst)
}

/// The hybrid: the price-routed parse, sequences + CM literals — ONE seq format (litMode 2), one
/// executor; the density crown takes exactly the residual the parse leaves it.
#[must_use]
pub fn compress_hybrid(data: &[u8]) -> Vec<u8> {
    let lit_est = derive_lit_est(data);
    let (em, lst) = parse_hybrid_seq(data, lit_est);
    em.finish(data, lst, 2, 0)
}
/// Inverse of [`compress_hybrid`] — [`decompress_seq`] dispatches on litMode.
#[must_use]
pub fn decompress_hybrid(bytes: &[u8]) -> Vec<u8> {
    decompress_seq(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn lz_roundtrip() {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![0u8; 5000],
            b"the quick brown fox. the quick brown dog. ".repeat(300),
            (0..40000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(),
            b"aaaaaaaaaaaaaaaaaaaaaaaaaX".repeat(500), // deep RLE (overlap copies)
        ];
        for c in cases {
            assert_eq!(decompress(&compress(&c)), c.clone(), "lz round-trip failed, len {}", c.len());
            assert_eq!(decompress_hybrid(&compress_hybrid(&c)), c, "hybrid round-trip failed, len {}", c.len());
            assert_eq!(decompress_turbo(&compress_turbo(&c)), c, "turbo round-trip failed, len {}", c.len());
            assert_eq!(decompress_seq(&compress_seq(&c)), c, "seq round-trip failed, len {}", c.len());
        }
    }

    /// The seq face on the awkward shapes: empty/tiny (no sequences, pure trail), all-literal
    /// (random), deep overlap RLE (rep0 + wildcopy doubling), rep-heavy structure, long runs
    /// (slot classes with residuals), and a >64K-sequence stream (slot blocking).
    #[test]
    fn seq_roundtrip() {
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7u8],
            b"abc".to_vec(),
            vec![0u8; 200_000],                       // one giant overlap match (ml class + residual)
            b"abcabcab".repeat(60_000),               // off<16 overlap, rep0-heavy
            (0..300_000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(), // ~no matches
            b"2026-07-10 INFO request id=1234 path=/api status=200\n".repeat(20_000), // rep cycling
        ];
        // many short matches → > 64K sequences → the slot-block boundary
        let mut s = 0xDEAD_BEEFu64;
        let mut v = Vec::with_capacity(1_500_000);
        while v.len() < 1_500_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            v.extend_from_slice(if s & 1 == 0 { b"the quick brown " } else { b"lazy dog jumped " });
            v.push((s >> 32) as u8);
        }
        cases.push(v);
        for c in &cases {
            assert_eq!(&decompress_seq(&compress_seq(c)), c, "seq round-trip failed, len {}", c.len());
        }
    }

    /// The 3-byte-offset window: a candidate FARTHER than 2^24 must be rejected, not truncated.
    /// Construction: 24 MiB of xorshift bytes (no natural matches; the stride grows, so early table
    /// entries SURVIVE — few insertions per span) + the first 4 KiB repeated at the end. The repeat's
    /// anchors hit live cells at distance ~24 MiB > 2^24; without the `TURBO_MAX_OFF` reject these
    /// truncated into corruption. Locks the fix on every finder variant.
    #[test]
    fn turbo_far_window() {
        let n = 24 << 20;
        let mut d = Vec::with_capacity(n + 4096);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        while d.len() < n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            d.extend_from_slice(&s.to_le_bytes());
        }
        let head: Vec<u8> = d[..4096].to_vec();
        d.extend_from_slice(&head);
        let z = compress_turbo(&d);
        assert_eq!(decompress_turbo(&z), d, "turbo far-window corruption");
    }

    /// The turbo face on the awkward shapes: empty, tiny (< 8 B, no finder), deep overlap RLE, and
    /// high-entropy (stride-heavy). All must round-trip exactly — the byte coder has no entropy state.
    #[test]
    fn turbo_roundtrip() {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7u8],
            b"abc".to_vec(),
            vec![0u8; 100_000],
            b"abcabcab".repeat(50_000), // overlap copies (off < len)
            (0..200_000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(), // ~random
            b"the quick brown fox. ".repeat(5000),
        ];
        for c in cases {
            assert_eq!(decompress_turbo(&compress_turbo(&c)), c, "turbo round-trip failed, len {}", c.len());
        }
    }

}

/// Probe harness — the Dense parse's literal residue (the stream the o1 coordinate would code).
#[doc(hidden)]
#[must_use]
pub fn parse_lits(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut rf = RowFinder::new(n);
    let mut freps = [0usize; 4];
    let mut em = SeqEmit::new();
    let (mut i, mut lst) = (0usize, 0usize);
    while i < n {
        let f = rf.find(data, i, n, &freps);
        if f.len == 0 {
            rf.insert(data, i, n);
            i += 1;
            continue;
        }
        rf.insert(data, i, n);
        em.push(data, lst, i, f.len, f.off);
        if f.rep >= 0 {
            mtf(&mut freps, f.rep as usize);
        } else {
            freps = [f.off, freps[0], freps[1], freps[2]];
        }
        rf.index_span(data, i + 1, i + f.len, n);
        i += f.len;
        lst = i;
    }
    em.lits
}

/// Ablation harness — run ONLY the match-finder loop (find + insert + advance), no coding, no tANS.
/// Returns total matched length. Used to isolate where compress time actually goes.
#[doc(hidden)]
#[must_use]
pub fn parse_bench(data: &[u8]) -> usize {
    let n = data.len();
    let mut rf = RowFinder::new(n);
    let mut reps = [0usize; 4];
    let (mut i, mut total) = (0usize, 0usize);
    while i < n {
        let f = rf.find(data, i, n, &reps);
        rf.insert(data, i, n);
        if f.len == 0 { i += 1; continue; }
        if f.rep < 0 { reps = [f.off, reps[0], reps[1], reps[2]]; }
        rf.index_span(data, i + 1, i + f.len, n);
        total += f.len;
        i += f.len;
    }
    total
}
