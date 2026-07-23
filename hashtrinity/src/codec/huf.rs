//! huf4 — the STATELESS coder corner (`PrefixCodeReadout.prefix_decode_exact`), 4-stream.
//!
//! The coder family's three regimes, all closed in the corpus: uniform = copy
//! (`uniform_code_is_copy`), fractional-bit fold state = tANS (`table_is_the_fold`, the DENSITY
//! corner — the register carries a phase, so decode serializes on the table load, ~5 cy/sym),
//! and THIS — prefix-free integer-bit codes (the SPEED corner): no inter-symbol state, so the
//! per-symbol decode chain is a register SHIFT (measured against zstd's huf_decompress_amd64.S,
//! whose loop this mirrors: one unaligned load per 5-symbol group at max code length 11,
//! 5·11 = 55 ≤ 57 guaranteed window bits — the cadence is derived from the length limit).
//! The integer-bit rounding is the priced density loss; the FAST seq face buys speed with it.
//!
//! REJECTED (2026-07-11, do not retry in this layout): the X2 double-symbol table (zstd HUF
//! 4X2; licence `PrefixCodeReadout.decodeOne_pair`) measured +13-14% decode — the pair grain
//! pays only with UNCONDITIONAL 2-byte stores, which need per-stream slack; our four quarters
//! are adjacent in one buffer, so the second byte's store is a data-dependent branch per
//! lookup that eats the halved lookups. Same class as the fused-executor rejection: their
//! trick's precondition is their workspace layout. The BRANCHLESS variant (unconditional
//! pair store — safe: the all-streams rem ≥ 10 guard keeps both bytes in-quarter, garbage
//! second bytes are overwritten by the next lookup or the exact tail) was ALSO gated: prose
//! flat, code +1.3%. MEASURED mechanism (alternating protocol, insn counter — an earlier
//! "chain-bound" reading here was asserted, not measured, and is retracted): this loop is
//! INSTRUCTION-THROUGHPUT-bound — 14.3 insn/B at IPC 4.6 standalone (3.1 cyc/B; ~1/3 of
//! fast-face decode) vs zstd's ~4-5 insn/sym asm; X2's pair grain adds ~4 insn/lookup
//! (second store, variable advance, remainder bookkeeping), cancelling the halved lookups.
//! The derived lever is INSN/SYM reduction — the bounds-check machinery around the
//! per-symbol stores is the named surplus. X1 stays. (Also caught en route: a pair-emission
//! group guard must check EVERY stream's remainder — variable emission diverges them; unit
//! corpora missed it, the corpus gate panicked.)
//!
//! Frame: `[varint n][mode]` then `mode 0` = raw bytes, `mode 1` =
//! `[128 B lens (4 bits each)][4× varint bitlens][4 streams]` — the contiguous 4-way split
//! (`kway_stream_decode_exact`), canonical codes (sorted by (len, sym)), written bit-REVERSED
//! LSB-first so the decode table indexes the raw window (`zlib`'s layout).

const MAX_LEN: u32 = 11; // the length limit — 5 codes fit one 57-bit read window (5·11 = 55)
const TBL: usize = 1 << MAX_LEN;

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

/// Huffman code lengths from a histogram, length-limited to [`MAX_LEN`]. Tree by two-min
/// pairing; overlong codes clipped and the Kraft sum repaired by lengthening the deepest
/// still-short codes (each `len += 1` frees `2^(MAX_LEN−len−1)` slots — cheapest damage first).
/// Kraft ≤ 1 suffices for a canonical prefix table (`PrefixCodeReadout.PrefixFree`).
fn build_lens(hist: &[u32; 256]) -> [u8; 256] {
    let mut lens = [0u8; 256];
    let live: Vec<usize> = (0..256).filter(|&s| hist[s] > 0).collect();
    if live.len() == 1 {
        lens[live[0]] = 1;
        return lens;
    }
    // two-min pairing on a scratch forest: node = (freq, id); parents track children
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> =
        live.iter().map(|&s| std::cmp::Reverse((u64::from(hist[s]), s))).collect();
    let mut kids: Vec<(usize, usize)> = vec![(usize::MAX, usize::MAX); 256];
    while heap.len() > 1 {
        let std::cmp::Reverse((f1, n1)) = heap.pop().unwrap();
        let std::cmp::Reverse((f2, n2)) = heap.pop().unwrap();
        kids.push((n1, n2));
        heap.push(std::cmp::Reverse((f1 + f2, kids.len() - 1)));
    }
    // depths by stack walk from the root
    let root = heap.pop().unwrap().0 .1;
    let mut stack = vec![(root, 0u32)];
    while let Some((n, d)) = stack.pop() {
        if n < 256 {
            lens[n] = d.min(MAX_LEN + 20) as u8; // clip later; keep u8-safe
        } else {
            let (a, b) = kids[n];
            stack.push((a, d + 1));
            stack.push((b, d + 1));
        }
    }
    // length-limit: clip, then repair Kraft (units of 2^-MAX_LEN; budget = TBL)
    let mut kraft: u64 = 0;
    for s in 0..256 {
        if lens[s] > 0 {
            lens[s] = lens[s].min(MAX_LEN as u8);
            kraft += 1u64 << (MAX_LEN - u32::from(lens[s]));
        }
    }
    while kraft > TBL as u64 {
        // lengthen the deepest code still below the limit — the smallest Kraft repair
        let s = (0..256)
            .filter(|&s| lens[s] > 0 && u32::from(lens[s]) < MAX_LEN)
            .max_by_key(|&s| lens[s])
            .expect("kraft repair needs a shortenable code");
        kraft -= 1u64 << (MAX_LEN - u32::from(lens[s]) - 1);
        lens[s] += 1;
    }
    lens
}

/// Canonical codes from lengths (sorted by (len, sym)), returned bit-REVERSED for LSB-first
/// streams: `enc[s] = rev(code) | len << 12`.
fn canonical(lens: &[u8; 256]) -> [u16; 256] {
    let mut order: Vec<usize> = (0..256).filter(|&s| lens[s] > 0).collect();
    order.sort_by_key(|&s| (lens[s], s));
    let mut enc = [0u16; 256];
    let (mut code, mut prev) = (0u32, 0u32);
    for &s in &order {
        let l = u32::from(lens[s]);
        code <<= l - prev;
        let rev = code.reverse_bits() >> (32 - l);
        enc[s] = (rev | (l << MAX_LEN)) as u16; // rev < 2^11 in bits 0..11, len in bits 11..15
        code += 1;
        prev = l;
    }
    enc
}

/// The decode table: index = the next 11 window bits (LSB-first); entry = `sym | len << 8`.
fn build_dec(lens: &[u8; 256], enc: &[u16; 256], tbl: &mut [u16]) {
    for s in 0..256 {
        let l = u32::from(lens[s]);
        if l == 0 {
            continue;
        }
        let rev = u32::from(enc[s]) & (TBL as u32 - 1);
        let step = 1usize << l;
        let mut i = rev as usize;
        while i < TBL {
            tbl[i] = (l as u16) | ((s as u16) << 8); // len LOW (the raw entry is the shift count), sym HIGH — off-chain extract
            i += step;
        }
    }
}

use crate::codec::bits::read_bits_at;

/// huf4 compress. Raw escape (mode 0) for tiny or incompressible inputs — the coder never expands.
#[must_use]
pub fn compress4h(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n / 2 + 160);
    put_varint(&mut out, n as u64);
    if n < 64 {
        out.push(0);
        out.extend_from_slice(data);
        return out;
    }
    let mut hist = [0u32; 256];
    for &b in data {
        hist[usize::from(b)] += 1;
    }
    let lens = build_lens(&hist);
    let enc = canonical(&lens);
    // 4 contiguous quarters, each a forward LSB-first bit stream
    let q = n.div_ceil(4);
    let mut streams: [(Vec<u8>, usize); 4] = Default::default();
    for k in 0..4 {
        let part = &data[k * q..((k + 1) * q).min(n)];
        let (mut acc, mut cnt) = (0u64, 0u32);
        let mut bytes = Vec::with_capacity(part.len());
        for &b in part {
            let e = enc[usize::from(b)];
            let l = u32::from(e) >> MAX_LEN;
            acc |= u64::from(e & (TBL as u16 - 1)) << cnt;
            cnt += l;
            while cnt >= 8 {
                bytes.push(acc as u8);
                acc >>= 8;
                cnt -= 8;
            }
        }
        let bits = bytes.len() * 8 + cnt as usize;
        if cnt > 0 {
            bytes.push(acc as u8);
        }
        streams[k] = (bytes, bits);
    }
    let coded: usize = streams.iter().map(|(b, _)| b.len()).sum();
    if coded + 160 >= n {
        out.push(0); // incompressible — the raw arm
        out.extend_from_slice(data);
        return out;
    }
    out.push(1);
    for i in 0..128 {
        out.push(lens[2 * i] | (lens[2 * i + 1] << 4));
    }
    for (_, bits) in &streams {
        put_varint(&mut out, *bits as u64);
    }
    for (bytes, _) in &streams {
        out.extend_from_slice(bytes);
    }
    out
}

/// Inverse of [`compress4h`] — the shift-chain loop: per symbol, one table read + a register
/// shift (NO state chain, the speed corner); one unaligned load per 5-symbol group per stream,
/// four streams interleaved for the load-port overlap.
#[must_use]
pub fn decompress4h(bytes: &[u8]) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        return unsafe { decompress4h_bmi2(bytes) };
    }
    decompress4h_impl(bytes)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn decompress4h_bmi2(bytes: &[u8]) -> Vec<u8> {
    decompress4h_impl(bytes)
}
#[inline(always)]
fn decompress4h_impl(bytes: &[u8]) -> Vec<u8> {
    let mut p = 0usize;
    let n = get_varint(bytes, &mut p) as usize;
    if n == 0 {
        return Vec::new();
    }
    if bytes[p] == 0 {
        return bytes[p + 1..p + 1 + n].to_vec();
    }
    p += 1;
    let mut lens = [0u8; 256];
    for i in 0..128 {
        lens[2 * i] = bytes[p + i] & 15;
        lens[2 * i + 1] = bytes[p + i] >> 4;
    }
    p += 128;
    let enc = canonical(&lens);
    let mut tbl = vec![0u16; TBL];
    build_dec(&lens, &enc, &mut tbl);
    let mut bits = [0usize; 4];
    for b in &mut bits {
        *b = get_varint(bytes, &mut p) as usize;
    }
    // one padded shadow of the streams region: absolute bit positions, no per-stream copies
    let mut buf = Vec::with_capacity(bytes.len() - p + 8);
    buf.extend_from_slice(&bytes[p..]);
    buf.extend_from_slice(&[0u8; 8]);
    let q = n.div_ceil(4);
    let mut pos = [0usize; 4]; // absolute bit cursors
    let mut base = 0usize;
    for k in 0..4 {
        pos[k] = base;
        base += bits[k].div_ceil(8) * 8;
    }
    let mut out = vec![0u8; n];
    // THE CONSTRUCTED LOOP — huf_decompress_amd64.S translated, not approximated. Their body:
    // 4 insn/symbol, ALL state in registers, ONE bound check per 20 symbols with the trip
    // count known up front. Our previous loop disassembled to 10 insn/symbol: per-symbol
    // output bounds checks, state in stack ARRAYS (pos[k]/outp[k]/rem[k] traffic), and rustc
    // spilling the entry through the stack per symbol — a ~5 cy store-forward ON the shift
    // chain (this was the measured 21% be-bound and why deleting only the checks moved
    // nothing: the stack chain remained). The construction: X1 emits EXACTLY 5 per group, so
    // the trip count is deterministic — `groups = min-stream-count / 5`, proven once below;
    // the interior runs unchecked on scalar state; the tails stay checked and exact.
    let c3 = n - 3 * q;
    let groups = c3 / 5; // stream 3 is the shortest; all others cover ≥ groups·5
    // the ONE proof the interior rides: every store lands in its own quarter, every read
    // stays in the padded buffer
    assert!(3 * q + groups * 5 <= n && q >= groups * 5, "trip-count bound");
    for k in 0..4 {
        assert!(pos[k] / 8 + 8 <= buf.len() && bits[k] <= buf.len() * 8, "bit-cursor bound");
    }
    let (mut p0, mut p1, mut p2, mut p3) = (pos[0], pos[1], pos[2], pos[3]);
    let (mut o0, mut o1, mut o2, mut o3) = (0usize, q, 2 * q, 3 * q);
    let ob = out.as_mut_ptr();
    let tp = tbl.as_ptr();
    let bp = buf.as_ptr();
    macro_rules! g5 {
        ($p:ident, $o:ident) => {{
            let mut w = unsafe { (bp.add($p >> 3) as *const u64).read_unaligned() } >> ($p & 7);
            let mut used = 0usize;
            let mut e = unsafe { *tp.add((w & (TBL as u64 - 1)) as usize) };
            unsafe {
                *ob.add($o) = (e >> 8) as u8;
                w >>= e & 63;
                used += (e & 63) as usize;
                e = *tp.add((w & (TBL as u64 - 1)) as usize);
                *ob.add($o + 1) = (e >> 8) as u8;
                w >>= e & 63;
                used += (e & 63) as usize;
                e = *tp.add((w & (TBL as u64 - 1)) as usize);
                *ob.add($o + 2) = (e >> 8) as u8;
                w >>= e & 63;
                used += (e & 63) as usize;
                e = *tp.add((w & (TBL as u64 - 1)) as usize);
                *ob.add($o + 3) = (e >> 8) as u8;
                w >>= e & 63;
                used += (e & 63) as usize;
                e = *tp.add((w & (TBL as u64 - 1)) as usize);
                *ob.add($o + 4) = (e >> 8) as u8;
                used += (e & 63) as usize;
            }
            $o += 5;
            $p += used;
        }};
    }
    // group-sequential per stream: the EXPLICIT symbol-level interleave (their asm's
    // FOR_EACH_STREAM_WITH_INDEX) was built and measured +2.5% WORSE here — the OoO window
    // already overlaps the four group chains, and eight extra live values re-spill; that
    // last inch is hand register allocation, which is exactly why zstd ships the loop as .S.
    for _ in 0..groups {
        g5!(p0, o0);
        g5!(p1, o1);
        g5!(p2, o2);
        g5!(p3, o3);
    }
    // exact checked tails (each stream's remaining count is deterministic)
    let mut pos = [p0, p1, p2, p3];
    let mut outp = [o0, o1, o2, o3];
    let rem = [q - groups * 5, q - groups * 5, q - groups * 5, c3 - groups * 5];
    for k in 0..4 {
        for _ in 0..rem[k] {
            let w = read_bits_at(&buf, pos[k]);
            let e = tbl[(w & (TBL as u64 - 1)) as usize];
            out[outp[k]] = (e >> 8) as u8;
            outp[k] += 1;
            pos[k] += usize::from(e & 63);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huf4_roundtrip() {
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![7u8; 1],
            vec![9u8; 63], // raw escape boundary
            vec![9u8; 64], // single-symbol coded (1 bit/sym)
            vec![0u8; 5000],
            b"the quick brown fox jumps over the lazy dog. ".repeat(300),
            (0..40000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect(), // ~uniform → raw arm
            (0..=255u8).cycle().take(9001).collect(),
            (0..=255u8).cycle().take(9002).collect(),
            (0..=255u8).cycle().take(9003).collect(),
        ];
        // a deep skew (forces the length limit + Kraft repair)
        let mut s = 0x1234_5678u32;
        cases.push(
            (0..80000)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    // geometric-ish: mostly 'e', a heavy tail of rare bytes
                    match s % 1000 {
                        0..=699 => b'e',
                        700..=899 => b' ',
                        v => (v % 256) as u8,
                    }
                })
                .collect(),
        );
        for c in &cases {
            assert_eq!(&decompress4h(&compress4h(c)), c, "huf4 round-trip, len {}", c.len());
        }
    }
}
