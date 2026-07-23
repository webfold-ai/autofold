//! The register-resident literal scan — the XOR-compare floor. The model (the first byte) is a
//! register; `cmpeq` is the Axiom-V flaw injection; the only data movement is the one haystack load.
//! On data bigger than cache that load saturates memory bandwidth (SSE2 already at the floor,
//! measured ~19 GB/s in `~/projects/floortest`, past memchr); on cache-resident data the load width
//! matters, so we run AVX2 (32 B) when present, else SSE2 (16 B, baseline x86-64).
//! Non-overlapping leftmost spans, byte-exact with `memchr::memmem::find_iter`.

use crate::Match;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
pub fn find_literal(hay: &[u8], needle: &[u8], out: &mut Vec<Match>) {
    if is_x86_feature_detected!("avx2") {
        unsafe { find_avx2(hay, needle, out) }
    } else {
        find_sse2(hay, needle, out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_avx2(hay: &[u8], needle: &[u8], out: &mut Vec<Match>) {
    let (n, nlen) = (hay.len(), needle.len());
    if nlen == 0 || n < nlen {
        return;
    }
    let first = _mm256_set1_epi8(needle[0] as i8);
    let p = hay.as_ptr();
    let mut i = 0usize;
    let lim = if n >= 32 { n - 31 } else { 0 };
    'outer: while i < lim {
        let chunk = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let eq = _mm256_cmpeq_epi8(chunk, first);
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let j = i + mask.trailing_zeros() as usize;
            if j + nlen <= n && hay.get_unchecked(j..j + nlen) == needle {
                out.push(Match { start: j, end: j + nlen });
                i = j + nlen;
                continue 'outer;
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    while i + nlen <= n {
        if hay.get_unchecked(i..i + nlen) == needle {
            out.push(Match { start: i, end: i + nlen });
            i += nlen;
        } else {
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn find_sse2(hay: &[u8], needle: &[u8], out: &mut Vec<Match>) {
    let (n, nlen) = (hay.len(), needle.len());
    if nlen == 0 || n < nlen {
        return;
    }
    unsafe {
        let first = _mm_set1_epi8(needle[0] as i8);
        let p = hay.as_ptr();
        let mut i = 0usize;
        let lim = if n >= 16 { n - 15 } else { 0 };
        'outer: while i < lim {
            let chunk = _mm_loadu_si128(p.add(i) as *const __m128i);
            let eq = _mm_cmpeq_epi8(chunk, first);
            let mut mask = _mm_movemask_epi8(eq) as u32;
            while mask != 0 {
                let j = i + mask.trailing_zeros() as usize;
                if j + nlen <= n && hay.get_unchecked(j..j + nlen) == needle {
                    out.push(Match { start: j, end: j + nlen });
                    i = j + nlen;
                    continue 'outer;
                }
                mask &= mask - 1;
            }
            i += 16;
        }
        while i + nlen <= n {
            if hay.get_unchecked(i..i + nlen) == needle {
                out.push(Match { start: i, end: i + nlen });
                i += nlen;
            } else {
                i += 1;
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn find_literal(hay: &[u8], needle: &[u8], out: &mut Vec<Match>) {
    let (n, nlen) = (hay.len(), needle.len());
    if nlen == 0 || n < nlen {
        return;
    }
    let first = needle[0];
    let mut i = 0;
    while i + nlen <= n {
        if hay[i] == first && &hay[i..i + nlen] == needle {
            out.push(Match { start: i, end: i + nlen });
            i += nlen;
        } else {
            i += 1;
        }
    }
}

/// First occurrence only (for `find` / `is_match`).
pub fn find_one(hay: &[u8], needle: &[u8]) -> Option<Match> {
    let mut v = Vec::with_capacity(1);
    find_literal(hay, needle, &mut v);
    v.into_iter().next()
}

// ── multi-literal: the same subtraction, the model as register first-byte compares ───────────────
// A small literal alternation. The certified rest is the set of DISTINCT first bytes, splatted into
// registers; the prefilter is an OR of `cmpeq`s (no hash table, no L2). On a candidate we verify the
// literals sharing that first byte and take the longest (leftmost-longest, non-overlapping — exactly
// tregex's current alternation semantics, so rebar's verified count is preserved).

/// The model: the distinct first bytes, and the literals grouped by first byte (≤8 distinct bytes,
/// or this isn't built and the hash path runs).
pub struct MultiLit {
    pub fbs: Vec<u8>,
    pub by_first: Box<[Vec<Vec<u8>>; 256]>,
}

#[inline]
fn verify_longest(by_first: &[Vec<Vec<u8>>; 256], hay: &[u8], j: usize, n: usize) -> usize {
    let mut best = 0usize;
    for lit in unsafe { by_first.get_unchecked(*hay.get_unchecked(j) as usize) } {
        let l = lit.len();
        if l > best && j + l <= n && &hay[j..j + l] == lit.as_slice() {
            best = l;
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
pub fn find_multi(hay: &[u8], m: &MultiLit, out: &mut Vec<Match>) {
    if is_x86_feature_detected!("avx2") {
        unsafe { find_multi_avx2(hay, m, out) }
    } else {
        find_multi_sse2(hay, m, out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_multi_avx2(hay: &[u8], m: &MultiLit, out: &mut Vec<Match>) {
    let n = hay.len();
    let mut splat = [_mm256_setzero_si256(); 8];
    for (k, &b) in m.fbs.iter().enumerate().take(8) {
        splat[k] = _mm256_set1_epi8(b as i8);
    }
    let nfb = m.fbs.len().min(8);
    let p = hay.as_ptr();
    let mut i = 0usize;
    let lim = if n >= 32 { n - 31 } else { 0 };
    'outer: while i < lim {
        let chunk = _mm256_loadu_si256(p.add(i) as *const __m256i);
        let mut eq = _mm256_cmpeq_epi8(chunk, splat[0]);
        for s in splat.iter().take(nfb).skip(1) {
            eq = _mm256_or_si256(eq, _mm256_cmpeq_epi8(chunk, *s));
        }
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let j = i + mask.trailing_zeros() as usize;
            let best = verify_longest(&m.by_first, hay, j, n);
            if best > 0 {
                out.push(Match { start: j, end: j + best });
                i = j + best;
                continue 'outer;
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    while i < n {
        let best = verify_longest(&m.by_first, hay, i, n);
        if best > 0 {
            out.push(Match { start: i, end: i + best });
            i += best;
        } else {
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn find_multi_sse2(hay: &[u8], m: &MultiLit, out: &mut Vec<Match>) {
    let n = hay.len();
    unsafe {
        let mut splat = [_mm_setzero_si128(); 8];
        for (k, &b) in m.fbs.iter().enumerate().take(8) {
            splat[k] = _mm_set1_epi8(b as i8);
        }
        let nfb = m.fbs.len().min(8);
        let p = hay.as_ptr();
        let mut i = 0usize;
        let lim = if n >= 16 { n - 15 } else { 0 };
        'outer: while i < lim {
            let chunk = _mm_loadu_si128(p.add(i) as *const __m128i);
            let mut eq = _mm_cmpeq_epi8(chunk, splat[0]);
            for s in splat.iter().take(nfb).skip(1) {
                eq = _mm_or_si128(eq, _mm_cmpeq_epi8(chunk, *s));
            }
            let mut mask = _mm_movemask_epi8(eq) as u32;
            while mask != 0 {
                let j = i + mask.trailing_zeros() as usize;
                let best = verify_longest(&m.by_first, hay, j, n);
                if best > 0 {
                    out.push(Match { start: j, end: j + best });
                    i = j + best;
                    continue 'outer;
                }
                mask &= mask - 1;
            }
            i += 16;
        }
        while i < n {
            let best = verify_longest(&m.by_first, hay, i, n);
            if best > 0 {
                out.push(Match { start: i, end: i + best });
                i += best;
            } else {
                i += 1;
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn find_multi(hay: &[u8], m: &MultiLit, out: &mut Vec<Match>) {
    let n = hay.len();
    let mut i = 0;
    while i < n {
        let best = verify_longest(&m.by_first, hay, i, n);
        if best > 0 {
            out.push(Match { start: i, end: i + best });
            i += best;
        } else {
            i += 1;
        }
    }
}
