//! tANS — the entropy fold realized as a READOUT (a table), per `EntropyFoldReadout`.
//!
//! `NullCellCoding` proves the coder is the Null-cell product fold, Shannon-optimal, and (over ideal
//! ℝ) tableless. But a real coder runs a BOUNDED state; that bounded-state fold's per-symbol transition
//! is a pure function, so it is memoized into a TABLE (`SharedFold`) that gives the identical code, and
//! the table read is a `CoordinateReadout` (the state is the address). This module is that table:
//! per literal, one lookup + a few bits, where the range coder recomputes 8 renorm loops. Same fold
//! (`foldl_agrees`), read out instead of recomputed — `ReadoutIsNotSearch` on the coder.
//!
//! Static order-0 over a byte alphabet (the FSE construction: spread by `TABLESTEP`, `symbolTT`
//! deltas, the state tables). Encode is LIFO (reverse), decode forward — a bit-addressable stack makes
//! push/pop exact inverses by construction. Locked by `tans_roundtrip` before anything rides it.

const TABLE_LOG: u32 = 12; // 4096 states — the bounded coder register (the readout's coordinate space)

/// A bit-addressable stack: `push(v,n)` then `pop(n)` returns `v` exactly (LIFO). tANS encodes in
/// reverse and decodes forward, so the coder stream IS a stack; this makes the two provably inverse.
struct BitStack {
    words: Vec<u64>,
    top: usize, // bit index of the stack top
}
impl BitStack {
    fn new() -> Self {
        BitStack { words: vec![0u64], top: 0 }
    }
    fn from_bytes(bytes: &[u8], bits: usize) -> Self {
        let mut words = vec![0u64; bytes.len() / 8 + 2];
        for (i, &b) in bytes.iter().enumerate() {
            words[i >> 3] |= u64::from(b) << ((i & 7) * 8);
        }
        BitStack { words, top: bits }
    }
    #[inline]
    fn push(&mut self, v: u64, n: u32) {
        let w = self.top >> 6;
        let off = (self.top & 63) as u32;
        if w + 1 >= self.words.len() {
            self.words.push(0);
            self.words.push(0);
        }
        let m = v & mask(n);
        self.words[w] |= m << off;
        // branchless straddle: `(m >> (63-off)) >> 1` = `m >> (64-off)` without the off=0 UB shift
        self.words[w + 1] |= (m >> (63 - off)) >> 1;
        self.top += n as usize;
    }
    #[inline]
    fn pop(&mut self, n: u32) -> u64 {
        self.top -= n as usize;
        let w = self.top >> 6;
        let off = (self.top & 63) as u32;
        let mut v = self.words[w] >> off;
        if off + n > 64 {
            v |= self.words[w + 1] << (64 - off);
        }
        v & mask(n)
    }
    fn into_bytes(self) -> (Vec<u8>, usize) {
        let nbytes = self.top.div_ceil(8);
        let mut out = Vec::with_capacity(nbytes);
        for i in 0..nbytes {
            out.push((self.words[i >> 3] >> ((i & 7) * 8)) as u8);
        }
        (out, self.top)
    }
}

#[inline]
fn mask(n: u32) -> u64 {
    if n == 0 {
        0
    } else {
        (1u64 << n) - 1
    }
}

#[inline]
fn highbit(x: u32) -> u32 {
    31 - x.leading_zeros()
}

/// `FSE_TABLESTEP` — the spread stride that distributes symbol values pseudo-uniformly across the state
/// table (fastcompression.blogspot's distribution).
#[inline]
fn table_step(size: usize) -> usize {
    (size >> 1) + (size >> 3) + 3
}

/// Normalize the histogram so the slot counts sum to EXACTLY `tableSize`, every seen symbol ≥ 1. The
/// rounding remainder is absorbed by the most frequent symbol (FSE's largest-symbol correction).
fn normalize(hist: &[u32; 256], total: u32, table_size: u32) -> [u16; 256] {
    let mut norm = [0u16; 256];
    let (mut sum, mut maxs, mut maxc) = (0i64, 0usize, 0u32);
    for s in 0..256 {
        if hist[s] == 0 {
            continue;
        }
        if hist[s] > maxc {
            maxc = hist[s];
            maxs = s;
        }
        let p = ((u64::from(hist[s]) * u64::from(table_size)) / u64::from(total)) as u16;
        let p = p.max(1);
        norm[s] = p;
        sum += i64::from(p);
    }
    // absorb the remainder into the largest symbol (it has the slack to give or take)
    let diff = i64::from(table_size) - sum;
    norm[maxs] = (i64::from(norm[maxs]) + diff).max(1) as u16;
    norm
}

/// The per-symbol encode transform (`symbolTT`): `(deltaNbBits, deltaFindState)`.
#[derive(Clone, Copy, Default)]
struct SymTT {
    delta_nb_bits: i64,
    delta_find_state: i64,
}

/// Build the encode tables from the normalized counts: the spread, the state table (next-state per
/// slot), and the per-symbol transform. Mirrors `FSE_buildCTable`.
fn build_enc(norm: &[u16; 256], table_log: u32) -> (Vec<u16>, [SymTT; 256]) {
    let table_size = 1usize << table_log;
    let mask = table_size - 1;
    let step = table_step(table_size);
    // cumulative starts + spread
    let mut cumul = [0u32; 257];
    for s in 0..256 {
        cumul[s + 1] = cumul[s] + u32::from(norm[s]);
    }
    let mut symbol = vec![0u8; table_size];
    let mut pos = 0usize;
    for s in 0..256 {
        for _ in 0..norm[s] {
            symbol[pos] = s as u8;
            pos = (pos + step) & mask;
        }
    }
    // state table: sorted by symbol order, gives the next state value (tableSize + slot)
    let mut state_table = vec![0u16; table_size];
    let mut cur = cumul;
    for (u, &s) in symbol.iter().enumerate() {
        let idx = cur[s as usize];
        cur[s as usize] += 1;
        state_table[idx as usize] = (table_size + u) as u16;
    }
    // per-symbol transform
    let mut tt = [SymTT::default(); 256];
    let mut total: i64 = 0;
    for s in 0..256 {
        match norm[s] {
            0 => {}
            1 => {
                tt[s].delta_nb_bits = (i64::from(table_log) << 16) - (table_size as i64);
                tt[s].delta_find_state = total - 1;
                total += 1;
            }
            nc => {
                let max_bits_out = table_log - highbit(u32::from(nc) - 1);
                let min_state_plus = (u32::from(nc) << max_bits_out) as i64;
                tt[s].delta_nb_bits = (i64::from(max_bits_out) << 16) - min_state_plus;
                tt[s].delta_find_state = total - i64::from(nc);
                total += i64::from(nc);
            }
        }
    }
    (state_table, tt)
}

/// One decode-table slot: the symbol emitted, the bits to read, and the next-state base.
#[derive(Clone, Copy, Default)]
struct DEntry {
    symbol: u8,
    nb_bits: u8,
    new_state: u16,
}

/// One-pass PACKED decode-table build: spread into a reusable scratch, emit `sym|nb<<8|base<<16`
/// directly — no DEntry intermediate, no second packing pass (the 2026-07-11 annotate put the
/// pack pass + spread at ~19% of face decode; `table_is_the_fold` prices the table once, so the
/// build must cost one pass, not three).
fn build_dec_packed(norm: &[u16; 256], table_log: u32, scratch: &mut Vec<u8>, out: &mut [u32]) {
    let table_size = 1usize << table_log;
    let mask = table_size - 1;
    let step = table_step(table_size);
    scratch.clear();
    scratch.resize(table_size, 0);
    let mut pos = 0usize;
    for s in 0..256 {
        for _ in 0..norm[s] {
            scratch[pos] = s as u8;
            pos = (pos + step) & mask;
        }
    }
    let mut symbol_next = [0u16; 256];
    for s in 0..256 {
        symbol_next[s] = norm[s];
    }
    for u in 0..table_size {
        let sy = scratch[u];
        let next_state = symbol_next[usize::from(sy)];
        symbol_next[usize::from(sy)] += 1;
        let nb = table_log - highbit(u32::from(next_state));
        // Layout: nb[0..4] · sym[8..16] · base[16..]. nb in the LOW nibble so the hot decode loop
        // extracts it with one `& 0xF` (on the state chain); sym rides bits 8..16 read only by the
        // off-chain store. nb ≤ table_log ≤ 12 fits 4 bits.
        out[u] = nb
            | (u32::from(sy) << 8)
            | ((((u32::from(next_state)) << nb) - table_size as u32) << 16);
    }
}

/// Build the decode table from the normalized counts — mirrors `FSE_buildDTable`. The SAME spread, so
/// it is the inverse of the encode table.
fn build_dec(norm: &[u16; 256], table_log: u32) -> Vec<DEntry> {
    let table_size = 1usize << table_log;
    let mask = table_size - 1;
    let step = table_step(table_size);
    let mut symbol_next = [0u16; 256];
    for s in 0..256 {
        symbol_next[s] = norm[s];
    }
    let mut symbol = vec![0u8; table_size];
    let mut pos = 0usize;
    for s in 0..256 {
        for _ in 0..norm[s] {
            symbol[pos] = s as u8;
            pos = (pos + step) & mask;
        }
    }
    let mut dt = vec![DEntry::default(); table_size];
    for u in 0..table_size {
        let s = symbol[u];
        let next_state = symbol_next[s as usize];
        symbol_next[s as usize] += 1;
        let nb_bits = table_log - highbit(u32::from(next_state));
        dt[u] = DEntry {
            symbol: s,
            nb_bits: nb_bits as u8,
            new_state: ((u32::from(next_state) << nb_bits) - table_size as u32) as u16,
        };
    }
    dt
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        if v < 128 {
            out.push(v as u8);
            break;
        }
        out.push((v % 128 + 128) as u8);
        v /= 128;
    }
}
fn get_varint(b: &[u8], p: &mut usize) -> u64 {
    let (mut v, mut m) = (0u64, 1u64);
    loop {
        let x = b[*p];
        *p += 1;
        v += u64::from(x % 128) * m;
        if x < 128 {
            break;
        }
        m *= 128;
    }
    v
}

/// tANS-compress a byte stream: `[n][tableLog][256 norms][nbits][stack bytes]`. Static order-0.
#[must_use]
pub fn compress(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::new();
    put_varint(&mut out, n as u64);
    if n == 0 {
        return out;
    }
    let mut hist = [0u32; 256];
    for &b in data {
        hist[usize::from(b)] += 1;
    }
    // pick the table log (≤ TABLE_LOG, and ≥ what the alphabet needs)
    let table_log = TABLE_LOG;
    let table_size = 1u32 << table_log;
    let norm = normalize(&hist, n as u32, table_size);
    out.push(table_log as u8);
    for s in 0..256 {
        out.extend_from_slice(&norm[s].to_le_bytes());
    }
    let (state_table, tt) = build_enc(&norm, table_log);

    let mut bs = BitStack::new();
    let mut value = u32::from(table_size); // init state = tableSize (low end of [tableSize, 2·tableSize))
    // encode in REVERSE (LIFO)
    for &b in data.iter().rev() {
        let s = usize::from(b);
        let nb = ((i64::from(value) + tt[s].delta_nb_bits) >> 16) as u32;
        bs.push(u64::from(value) & mask(nb), nb);
        let idx = ((i64::from(value >> nb)) + tt[s].delta_find_state) as usize;
        value = u32::from(state_table[idx]);
    }
    // flush the final state (its low tableLog bits = state − tableSize, decode's initial state)
    bs.push(u64::from(value), table_log);
    let (bytes, bits) = bs.into_bytes();
    put_varint(&mut out, bits as u64);
    out.extend_from_slice(&bytes);
    out
}

/// Inverse of [`compress`].
#[must_use]
pub fn decompress(bytes: &[u8]) -> Vec<u8> {
    let mut p = 0usize;
    let n = get_varint(bytes, &mut p) as usize;
    if n == 0 {
        return Vec::new();
    }
    let table_log = u32::from(bytes[p]);
    p += 1;
    let table_size = 1u32 << table_log;
    let mut norm = [0u16; 256];
    for s in 0..256 {
        norm[s] = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
        p += 2;
    }
    let dt = build_dec(&norm, table_log);
    let bits = get_varint(bytes, &mut p) as usize;
    let mut bs = BitStack::from_bytes(&bytes[p..], bits);

    let mut out = Vec::with_capacity(n);
    // the final-state was pushed last → pop it first as the initial decode state
    let mut state = bs.pop(table_log) as usize;
    for _ in 0..n {
        let e = dt[state];
        out.push(e.symbol);
        let low = bs.pop(u32::from(e.nb_bits)) as usize;
        state = usize::from(e.new_state) + low;
        let _ = table_size;
    }
    out
}

// ── tans4 — the 4-stream kernel: ONE shared table, four states in one interleaved loop ──
// `SharedFold.kway_stream_decode_exact`: a contiguous split (`chunks_flatten` — the parts
// reassemble the message) decoded by k independent bounded-state folds under ANY interleaved
// schedule is exact. Four states advancing in one loop overlap the per-symbol serial chain
// (state → table → bits → state, ~6-8 cycles) across streams — the ILP the single state
// cannot have. One histogram, one norm header, one table: the four sub-streams share the
// block's distribution (they are the SAME source), so the header is paid once.
//
// REJECTED (2026-07-11, measured flat both corpora, both run orders — do not retry): the
// HUF-style REGISTER bit-container (huf_decompress_amd64.S: one 8-byte reload per symbol
// group instead of a per-symbol unaligned load). Flat because the tANS chain is serialized
// on the TABLE load (state → entry → next state, ~5 cy L1), so the bit-read beside it is off
// the critical path either way. Huffman's container pays only because Huffman HAS no state
// chain — its next address is the container top itself (a register shift): that is the
// structural speed gap between the coders, priced against tANS's density, not removable
// by porting their loop shape.

use crate::codec::bits::read_bits_at;

/// Encode the four streams in ONE interleaved loop (reverse order per stream) — the same
/// 4-chain ILP as the decode, `kway_stream_decode_exact` read encoder-side. Streams 0-2 are
/// length `q`, stream 3 is the (≤ q) remainder, so the loop runs two phases.
fn enc4(
    parts: [&[u8]; 4],
    state_table: &[u16],
    tt: &[SymTT; 256],
    table_log: u32,
) -> [(Vec<u8>, usize); 4] {
    let q = parts[0].len();
    let c3 = parts[3].len();
    // the FORWARD accumulator (zstd BIT_addBits/flushBits shape, read from bitstream.h:177):
    // BitStack's push already appended LSB-first at ascending positions — its stack-ness is
    // only the decoder's pop. Same bytes, no Vec<u64> straddle ORs, no growth branch: the
    // coder's reverse stream is the same O(1) field-element write as the raw bits (BitW).
    let mut acc = [0u64; 4];
    let mut cnt = [0u32; 4];
    let mut out4: [Vec<u8>; 4] = Default::default();
    for (k, o) in out4.iter_mut().enumerate() {
        o.reserve(parts[k].len() + 8);
    }
    let mut val = [1u32 << table_log; 4];
    macro_rules! estep {
        ($k:expr, $j:expr) => {{
            let s = usize::from(parts[$k][$j]);
            let nb = ((i64::from(val[$k]) + tt[s].delta_nb_bits) >> 16) as u32;
            acc[$k] |= (u64::from(val[$k]) & mask(nb)) << cnt[$k];
            cnt[$k] += nb;
            while cnt[$k] >= 8 {
                out4[$k].push(acc[$k] as u8);
                acc[$k] >>= 8;
                cnt[$k] -= 8;
            }
            let idx = ((i64::from(val[$k] >> nb)) + tt[s].delta_find_state) as usize;
            val[$k] = u32::from(state_table[idx]);
        }};
    }
    for j in (c3..q).rev() {
        estep!(0, j);
        estep!(1, j);
        estep!(2, j);
    }
    for j in (0..c3).rev() {
        estep!(0, j);
        estep!(1, j);
        estep!(2, j);
        estep!(3, j);
    }
    let mut out: [(Vec<u8>, usize); 4] = Default::default();
    for k in 0..4 {
        acc[k] |= (u64::from(val[k]) & mask(table_log)) << cnt[k];
        cnt[k] += table_log;
        while cnt[k] >= 8 {
            out4[k].push(acc[k] as u8);
            acc[k] >>= 8;
            cnt[k] -= 8;
        }
        let bits = out4[k].len() * 8 + cnt[k] as usize;
        if cnt[k] > 0 {
            out4[k].push(acc[k] as u8);
        }
        out[k] = (std::mem::take(&mut out4[k]), bits);
    }
    out
}

/// tans4 compress: `[varint n]` then either the RAW escape (`tableLog = 0`, tiny inputs) or
/// `[tableLog][maxSym][(maxSym+1)×u16 norms][4× varint bits][4 streams]` — the contiguous
/// 4-way split, one shared table. The alphabet cap keeps slot-stream headers ~10× smaller
/// than the fixed 512 B.
#[must_use]
pub fn compress4(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n / 2 + 64);
    put_varint(&mut out, n as u64);
    if n == 0 {
        return out;
    }
    if n < 32 {
        out.push(0); // RAW escape — a table costs more than the data
        out.extend_from_slice(data);
        return out;
    }
    let mut hist = [0u32; 256];
    for &b in data {
        hist[usize::from(b)] += 1;
    }
    let max_sym = (0..256).rev().find(|&s| hist[s] > 0).unwrap_or(0);
    // The table log is DERIVED, not fixed at 12: bounded BELOW by the alphabet's coordinate floor
    // (`EntropyFoldReadout.minimal_table_log`: clog2(alphabet) ≈ highbit(max_sym)+1 — states below
    // this can't name every symbol) and set by the COUNT for precision (log2(n)−2, the FSE rule:
    // more data justifies a wider register). A ~40-symbol / few-K-symbol slot block lands under 12
    // and drops build/spread + fits L1; high-count 256-symbol literals stay at 12.
    let alpha_floor = highbit((max_sym as u32).max(2)) + 1;
    let table_log = highbit(n as u32).saturating_sub(2).clamp(alpha_floor, TABLE_LOG).max(5);
    let norm = normalize(&hist, n as u32, 1 << table_log);
    out.push(table_log as u8);
    out.push(max_sym as u8);
    for s in 0..=max_sym {
        out.extend_from_slice(&norm[s].to_le_bytes());
    }
    let (state_table, tt) = build_enc(&norm, table_log);
    let q = n.div_ceil(4);
    let parts = [&data[..q], &data[q..2 * q], &data[2 * q..3 * q], &data[3 * q..]];
    let coded = enc4(parts, &state_table, &tt, table_log);
    for (_, bits) in &coded {
        put_varint(&mut out, *bits as u64);
    }
    for (bytes, _) in &coded {
        out.extend_from_slice(bytes);
    }
    out
}

/// Inverse of [`compress4`] — the four states advance in ONE interleaved loop (exact under any
/// schedule, `kway_stream_decode_exact`), each writing its contiguous quarter.
#[must_use]
pub fn decompress4(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    decompress4_into(bytes, &mut out);
    out
}

/// Decode one 4-stream block directly onto `dst`'s tail — no per-block temp `Vec` and no
/// zero-fill of the output (the four stream quarters cover every byte in `[start, start+n)`
/// before any read, so the region is written-not-zeroed). `untans4_blocked` was decoding into
/// a fresh `Vec` per block and copying it into the accumulator (a whole-stream memcpy + an
/// `n`-byte memset the decode then overwrites); this removes both. Byte-identical output.
/// Runtime BMI2 dispatch — SOVEREIGN multiversioning, not a baked-in `target-cpu=native` binary
/// (which SIGILLs on any CPU lacking the ISA). The bit loop wants two ops the branch-heavy generic
/// codegen misses: `bzhi(w, nb)` = the branchless low-`nb`-bit mask, and `shrx` = the flag-free
/// variable shift. Detect `bmi2` at runtime (cached), dispatch to the `#[target_feature]` variant
/// where present, generic fallback otherwise (and on every non-x86 target — where the same core
/// lowers to `ubfx`/`lsrv` on ARM, the Zbb/Zbs equivalents on RISC-V). The core is
/// `#[inline(always)]`, so it inlines into BOTH wrappers and each gets its target's codegen — this
/// IS "our ISA primitive lowers to the native op per target", the L3-L4 travel-reduction reading.
pub fn decompress4_into(bytes: &[u8], dst: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        return unsafe { decompress4_into_bmi2(bytes, dst) };
    }
    decompress4_into_impl(bytes, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn decompress4_into_bmi2(bytes: &[u8], dst: &mut Vec<u8>) {
    decompress4_into_impl(bytes, dst);
}

#[inline(always)]
fn decompress4_into_impl(bytes: &[u8], dst: &mut Vec<u8>) {
    let mut p = 0usize;
    let n = get_varint(bytes, &mut p) as usize;
    if n == 0 {
        return;
    }
    let table_log = u32::from(bytes[p]);
    p += 1;
    if table_log == 0 {
        dst.extend_from_slice(&bytes[p..p + n]); // RAW escape
        return;
    }
    let start = dst.len();
    dst.reserve(n);
    // SAFETY: capacity ≥ start+n after reserve; the loop below writes every byte of
    // dst[start..start+n] (stream quarters partition [0,n)) before it is read. u8 has no
    // invalid bit patterns.
    unsafe { dst.set_len(start + n) };
    let max_sym = usize::from(bytes[p]);
    p += 1;
    let mut norm = [0u16; 256];
    for s in 0..=max_sym {
        norm[s] = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
        p += 2;
    }
    // packed decode table: sym | nb<<8 | base<<16 — built in ONE fused pass. Allocated at DOUBLE
    // size, top half zero: `tans_state_bounded` proves a valid stream keeps state < table_size, so
    // the top half is never read; a CORRUPT stream reaches at most 2·table_size (base ≤ table_size
    // from the valid table + bits < 2^nb ≤ table_size) and lands on a zero entry (sym0 nb0 base0 →
    // state 0, recovers) — so the per-symbol `& tmask` index guard is removed from the hot loop's
    // load-address chain, SAFELY, no corruption UB.
    let mut tbl = vec![0u32; 2usize << table_log];
    let mut scratch = Vec::new();
    build_dec_packed(&norm, table_log, &mut scratch, &mut tbl[..1usize << table_log]);
    let mut bits = [0usize; 4];
    for b in &mut bits {
        *b = get_varint(bytes, &mut p) as usize;
    }
    // slice the four streams; each gets its own padded buffer (8 B slack for the unaligned load)
    let mut bufs: [Vec<u8>; 4] = Default::default();
    for k in 0..4 {
        let blen = bits[k].div_ceil(8);
        let mut buf = Vec::with_capacity(blen + 8);
        buf.extend_from_slice(&bytes[p..p + blen]);
        buf.extend_from_slice(&[0u8; 8]);
        bufs[k] = buf;
        p += blen;
    }
    let q = n.div_ceil(4);
    let c3 = n - 3 * q; // the last stream's (possibly shorter) count
    // pop the initial states (pushed last)
    let mut top = [0usize; 4];
    let mut st = [0usize; 4];
    for k in 0..4 {
        top[k] = bits[k] - table_log as usize;
        st[k] = (read_bits_at(&bufs[k], top[k]) & mask(table_log)) as usize;
    }
    let (mut o0, mut o1, mut o2, mut o3) = (0usize, q, 2 * q, 3 * q);
    // THE CONSTRUCTED LOOP (DeterministicTrips, sanguine 3b86fae; the huf-loop method):
    // scalar state (the array/spill traffic was the measured surplus), unchecked stores —
    // each stream writes exactly its quarter, one bound proof — masked table access, and
    // the REGISTER container (one 8-byte load per 4 symbols; retried here after measuring
    // flat inside the OLD loop shape, where the stack chain masked it). Variable bit
    // consumption means the trip count is NOT deterministic (the theorem's named boundary):
    // the group guard is per-group on scalars — rem ≥ 4 ∧ top ≥ 56 — and the exact tails
    // run the checked per-symbol step.
    let (mut t0, mut t1, mut t2, mut t3) = (top[0], top[1], top[2], top[3]);
    let (mut s0, mut s1, mut s2, mut s3) = (st[0], st[1], st[2], st[3]);
    let (mut r0, mut r1, mut r2, mut r3) = (q, q, q, c3);
    assert!(3 * q <= n && tbl.len() == 2usize << table_log);
    let tp = tbl.as_ptr();
    // write onto dst's tail (offsets o0..o3 are relative to `start`)
    let ob = unsafe { dst.as_mut_ptr().add(start) };
    macro_rules! g4 {
        ($buf:expr, $t:ident, $s:ident, $o:ident) => {{
            let b0 = ($t >> 3) - 7;
            let acc = unsafe { ($buf.as_ptr().add(b0) as *const u64).read_unaligned() };
            // track the SHIFT amount `sh = t - apos` directly (decrement by nb) instead of
            // updating t and recomputing (t - apos) each symbol — collapses two chain subs to
            // one; t is restored once per group for the reload and guard. apos = b0*8.
            let mut sh = $t - b0 * 8;
            for _ in 0..4 {
                // no per-symbol mask: state < table_size by construction (tans_state_bounded),
                // and the 2×-size table absorbs any corrupt overshoot (< 2·table_size) safely
                let e = unsafe { *tp.add($s) };
                unsafe {
                    *ob.add($o) = (e >> 8) as u8; // sym in bits 8..16 (off-chain store)
                }
                $o += 1;
                let nb = (e & 0xF) as u32; // nb in the low nibble: one AND on the state chain
                sh -= nb as usize;
                let w = acc >> sh;
                $s = ((e >> 16) as usize) + (w & mask(nb)) as usize;
            }
            $t = sh + b0 * 8; // restore t = sh + apos for the next group's reload + guard
        }};
    }
    while r0 >= 4 && r3 >= 4 && t0 >= 56 && t1 >= 56 && t2 >= 56 && t3 >= 56 {
        g4!(bufs[0], t0, s0, o0);
        g4!(bufs[1], t1, s1, o1);
        g4!(bufs[2], t2, s2, o2);
        g4!(bufs[3], t3, s3, o3);
        r0 -= 4;
        r1 -= 4;
        r2 -= 4;
        r3 -= 4;
    }
    let mut top = [t0, t1, t2, t3];
    let mut st = [s0, s1, s2, s3];
    let mut op = [o0, o1, o2, o3];
    let rem = [r0, r1, r2, r3];
    for k in 0..4 {
        for _ in 0..rem[k] {
            let e = tbl[st[k]];
            unsafe { *ob.add(op[k]) = (e >> 8) as u8 };
            op[k] += 1;
            let nb = (e & 0xF) as u32;
            top[k] -= nb as usize;
            let w = read_bits_at(&bufs[k], top[k]);
            st[k] = ((e >> 16) as usize) + (w & mask(nb)) as usize;
        }
    }
}

// ── tans4o1 — the CONTEXT-SHAPED table family: o1 tANS as order-0 on a larger coordinate ──
// `EntropyFoldReadout.context_table_is_the_fold`: instantiate the fold's State with
// Register × PrevClass and `table_is_the_fold` is already about context-indexed families —
// one table per (class, register) coordinate, same fold, identical code. The previous byte
// maps through a rank-derived CLASS (transmitted, 256 B): full o1 would pay 256 norm headers
// on a small residue stream, the classes pay C. Same 4-stream interleave
// (`kway_stream_decode_exact`), each stream carrying its own running context.

/// Number of context classes: the top `O1_C − 1` most frequent previous-bytes get their own
/// class, the rest pool into class 0. The probe (2026-07-10, prose/code parse residue):
/// C=32 captures ~10.4 of o1-full's 14% literal-bit saving at 1/8 the header cost.
const O1_C: usize = 32;

/// o1 compress: `[varint n][tableLog|0=RAW][256 B class map][per-class maxSym+norms]
/// [4× varint bits][4 streams]`. Context = previous byte in stream order (class 0 at each
/// sub-stream head — encoder and decoder agree).
#[must_use]
pub fn compress4_o1(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n / 2 + 64);
    put_varint(&mut out, n as u64);
    if n == 0 {
        return out;
    }
    if n < 4096 {
        out.push(0); // RAW escape — C norm tables need a real stream to amortize
        out.extend_from_slice(data);
        return out;
    }
    let table_log = TABLE_LOG;
    // rank-derived class map from the global o0 histogram
    let mut o0 = [0u32; 256];
    for &b in data {
        o0[usize::from(b)] += 1;
    }
    let mut rank: Vec<usize> = (0..256).collect();
    rank.sort_by_key(|&b| std::cmp::Reverse(o0[b]));
    let mut cls = [0u8; 256];
    for (r, &b) in rank.iter().enumerate() {
        if r < O1_C - 1 {
            cls[b] = (r + 1) as u8;
        }
    }
    // per-class histograms over (prev-class → symbol), sub-stream heads at class 0
    let q = n.div_ceil(4);
    let parts = [&data[..q], &data[q..2 * q], &data[2 * q..3 * q], &data[3 * q..]];
    let mut hist = vec![[0u32; 256]; O1_C];
    for part in &parts {
        let mut c = 0usize;
        for &b in *part {
            hist[c][usize::from(b)] += 1;
            c = usize::from(cls[usize::from(b)]);
        }
    }
    out.push(table_log as u8);
    out.extend_from_slice(&cls);
    // build per-class tables; empty classes get a degenerate 1-symbol table
    let mut encs = Vec::with_capacity(O1_C);
    for h in &hist {
        let total: u32 = h.iter().sum();
        let norm = if total == 0 {
            let mut nz = [0u16; 256];
            nz[0] = 1 << table_log;
            nz
        } else {
            normalize(h, total, 1 << table_log)
        };
        let max_sym = (0..256).rev().find(|&s| norm[s] > 0).unwrap_or(0);
        out.push(max_sym as u8);
        for s in 0..=max_sym {
            out.extend_from_slice(&norm[s].to_le_bytes());
        }
        encs.push(build_enc(&norm, table_log));
    }
    // encode each stream in REVERSE: at position j the table is the class of part[j-1]
    let mut coded: Vec<(Vec<u8>, usize)> = Vec::with_capacity(4);
    for part in &parts {
        let mut bs = BitStack::new();
        bs.words.reserve(part.len() / 4 + 4);
        let mut value = 1u32 << table_log;
        for j in (0..part.len()).rev() {
            let ctx = if j == 0 { 0 } else { usize::from(cls[usize::from(part[j - 1])]) };
            let (state_table, tt) = &encs[ctx];
            let sym = usize::from(part[j]);
            let nb = ((i64::from(value) + tt[sym].delta_nb_bits) >> 16) as u32;
            bs.push(u64::from(value) & mask(nb), nb);
            let idx = ((i64::from(value >> nb)) + tt[sym].delta_find_state) as usize;
            value = u32::from(state_table[idx]);
        }
        bs.push(u64::from(value), table_log);
        coded.push(bs.into_bytes());
    }
    for (_, bits) in &coded {
        put_varint(&mut out, *bits as u64);
    }
    for (bytes, _) in &coded {
        out.extend_from_slice(bytes);
    }
    out
}

/// Inverse of [`compress4_o1`] — four streams in one loop, each threading its own context
/// through the class map; the table select rides the decoded symbol (the extended coordinate).
#[must_use]
pub fn decompress4_o1(bytes: &[u8]) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        return unsafe { decompress4_o1_bmi2(bytes) };
    }
    decompress4_o1_impl(bytes)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn decompress4_o1_bmi2(bytes: &[u8]) -> Vec<u8> {
    decompress4_o1_impl(bytes)
}
#[inline(always)]
fn decompress4_o1_impl(bytes: &[u8]) -> Vec<u8> {
    let mut p = 0usize;
    let n = get_varint(bytes, &mut p) as usize;
    if n == 0 {
        return Vec::new();
    }
    let table_log = u32::from(bytes[p]);
    p += 1;
    if table_log == 0 {
        return bytes[p..p + n].to_vec();
    }
    let tsize = 1usize << table_log;
    let mut cls = [0u8; 256];
    cls.copy_from_slice(&bytes[p..p + 256]);
    p += 256;
    // per-class packed decode tables, contiguous class-major — fused builds, one shared scratch
    let mut tbl = vec![0u32; O1_C * tsize];
    let mut scratch = Vec::new();
    for c in 0..O1_C {
        let max_sym = usize::from(bytes[p]);
        p += 1;
        let mut norm = [0u16; 256];
        for s in 0..=max_sym {
            norm[s] = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
            p += 2;
        }
        build_dec_packed(&norm, table_log, &mut scratch, &mut tbl[c * tsize..(c + 1) * tsize]);
        // REPACK to the fused o1 entry (EntropyFoldReadout.o1_context_fuses): the next context is
        // `cls[sym]`, a function of the emitted symbol — store it IN the entry so the hot loop READS
        // it, not recomputes it (the `ctx = cls[sym]` load was removable Action, ReadoutIsNotSearch).
        // Layout: sym[0..8] · nb[8..12] (nb ≤ table_log = 12) · nextClass[12..17] · base[17..29].
        for e in tbl[c * tsize..(c + 1) * tsize].iter_mut() {
            let sym = ((*e >> 8) & 0xFF) as usize; // base layout is now nb[0..4]·sym[8..16]·base[16..]
            let nb = *e & 0xF;
            let base = *e >> 16;
            *e = (sym as u32) | (nb << 8) | (u32::from(cls[sym]) << 12) | (base << 17);
        }
    }
    let mut bits = [0usize; 4];
    for b in &mut bits {
        *b = get_varint(bytes, &mut p) as usize;
    }
    let mut bufs: [Vec<u8>; 4] = Default::default();
    for k in 0..4 {
        let blen = bits[k].div_ceil(8);
        let mut buf = Vec::with_capacity(blen + 8);
        buf.extend_from_slice(&bytes[p..p + blen]);
        buf.extend_from_slice(&[0u8; 8]);
        bufs[k] = buf;
        p += blen;
    }
    let q = n.div_ceil(4);
    let c3 = n - 3 * q;
    let mut out = vec![0u8; n];
    let mut top = [0usize; 4];
    let mut st = [0usize; 4];
    let mut ctx = [0usize; 4];
    for k in 0..4 {
        top[k] = bits[k] - table_log as usize;
        st[k] = (read_bits_at(&bufs[k], top[k]) & mask(table_log)) as usize;
    }
    let (mut o0, mut o1, mut o2, mut o3) = (0usize, q, 2 * q, 3 * q);
    // NOT constructed (DeterministicTrips's register boundary, measured +2.5% WORSE when
    // tried 2026-07-11): o1's context chain (symbol -> class load -> table address) adds a
    // live scalar per stream and lengthens the serial chain; with the register container the
    // pressure spills and the constructed shape loses. The plain interleaved loop stays.
    macro_rules! step {
        ($k:expr, $o:ident) => {{
            let e = tbl[(ctx[$k] << table_log) + st[$k]]; // shift, not runtime MUL on the addr chain
            out[$o] = e as u8;
            $o += 1;
            ctx[$k] = ((e >> 12) & 0x1F) as usize; // next class READ from the entry (o1_context_fuses)
            let nb = ((e >> 8) & 0xF) as u32;
            top[$k] -= nb as usize;
            let w = read_bits_at(&bufs[$k], top[$k]);
            st[$k] = ((e >> 17) as usize) + (w & mask(nb)) as usize;
        }};
    }
    for _ in 0..c3 {
        step!(0, o0);
        step!(1, o1);
        step!(2, o2);
        step!(3, o3);
    }
    for _ in c3..q {
        step!(0, o0);
        step!(1, o1);
        step!(2, o2);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tans4_o1_roundtrip() {
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7u8; 100],   // RAW escape
            vec![9u8; 5000],
            b"the quick brown fox jumps over the lazy dog. ".repeat(400),
            (0..50000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(),
            (0..=255u8).cycle().take(20001).collect(),
        ];
        let mut s = 0x9999_1111u32;
        cases.push(
            (0..60000)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    if s % 3 == 0 { b' ' } else { b'a' + (s % 26) as u8 }
                })
                .collect(),
        );
        for c in &cases {
            assert_eq!(&decompress4_o1(&compress4_o1(c)), c, "tans4o1 round-trip, len {}", c.len());
        }
    }

    #[test]
    fn tans4_roundtrip() {
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7u8; 1],
            vec![9u8; 31],  // RAW escape boundary
            vec![9u8; 32],  // smallest coded
            vec![0u8; 5000],
            b"the quick brown fox jumps over the lazy dog. ".repeat(300),
            (0..40000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(),
            (0..=255u8).cycle().take(9001).collect(), // n % 4 = 1 (tail fixup path)
            (0..=255u8).cycle().take(9002).collect(),
            (0..=255u8).cycle().take(9003).collect(),
        ];
        let mut s = 0x1234_5678u32;
        cases.push(
            (0..50000)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    if s % 4 == 0 { (s % 7) as u8 } else { b'e' }
                })
                .collect(),
        );
        for c in &cases {
            assert_eq!(&decompress4(&compress4(c)), c, "tans4 round-trip, len {}", c.len());
        }
    }

    #[test]
    fn tans_roundtrip() {
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7u8; 1],
            vec![0u8; 5000],
            b"the quick brown fox jumps over the lazy dog. ".repeat(300),
            (0..40000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(),
            (0..=255u8).cycle().take(9000).collect(),
        ];
        // a skewed distribution (few symbols dominate — where tANS earns its keep)
        let mut s = 0x1234_5678u32;
        cases.push(
            (0..50000)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    if s % 4 == 0 {
                        (s % 7) as u8
                    } else {
                        b'e'
                    }
                })
                .collect(),
        );
        for c in &cases {
            assert_eq!(&decompress(&compress(c)), c, "tans round-trip, len {}", c.len());
        }
    }
}
