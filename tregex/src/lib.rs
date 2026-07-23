//! `tregex` — write `regex` syntax, run on the streaming-law membership engine. A drop-in for the
//! common subset of the `regex` crate's API (`Regex::new`, `is_match`, `find`, `find_iter`), backed
//! by the membership/streaming primitive: pure-literal alternations route to a one-GET-per-byte
//! prefilter; class/quantifier patterns use a per-byte class GET (also stateless) over a linear
//! segment program. No backtracking blowup, no NFA simulation, no Unicode-table machinery.
//!
//! The thesis (`mem` module): a DFA's `state[n+1]` depends on `state[n]` — a serial chain that is
//! latency-bound. The membership GET reads each position independently, so the loads pipeline:
//! throughput-bound. That is why the class-scan beats a general regex engine ~2× while staying
//! byte-exact (`tests/parity.rs` asserts span equality against the `regex` crate).
//!
//! Supported syntax: literals, top-level alternation `a|b|c`, char classes `[...]` / `[^...]`,
//! `.`, the escapes `\d \w \s \D \W \S` + `\.\-\+` etc., quantifiers `* + ? {n} {n,} {n,m}`,
//! and `\b` word boundaries. Captures, backrefs, and nested groups are the named next rung.

pub mod mem;
pub mod simd;
pub mod term;

use term::{is_word, Seg};

/// A match span (byte offsets, `end` exclusive) — the `regex::Match` shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub end: usize,
}
impl Match {
    #[must_use]
    pub fn start(&self) -> usize { self.start }
    #[must_use]
    pub fn end(&self) -> usize { self.end }
    #[must_use]
    pub fn range(&self) -> std::ops::Range<usize> { self.start..self.end }
}

const C: u64 = 0x9E37_79B9_7F4A_7C15;

/// THE UNIFIED PREFILTERED ENGINE. Every alternative carries a prefilter so the expensive verify
/// runs only at candidate positions — never per-position-per-alt, and one non-literal alt can no
/// longer drag the literals to the slow path:
///   * alts that start with a literal -> a MEMBERSHIP prefilter (one window GET/byte);
///   * alts that start with a class (`\d`, `[a-z]`) -> a stateless CLASS GET (`class_first[byte]`).
/// Both are the same membership face (the streaming law): certify once, read each coordinate
/// independently. Verify (full segment program) fires only on a prefilter hit.
pub struct Regex {
    alts: Vec<Vec<Seg>>,
    // literal-prefix prefilter
    k: usize,
    lit_bits: u32,
    lit_seen: Vec<u64>,
    lit_map: std::collections::HashMap<u64, Vec<usize>>,
    has_lit: bool,
    // class-led prefilter (union first-class mask)
    class_first: Box<[bool; 256]>,
    class_alts: Vec<usize>,
    has_class: bool,
    /// per-alt: `Some(bytes)` if the alt is a single literal — verified by inline compare, not `match_segs`
    pure_lit: Vec<Option<Vec<u8>>>,
    anchored_start: bool,
    anchored_end: bool,
    /// `Some(bytes)` when the whole pattern is one unanchored literal — routes to the register
    /// XOR-compare (`simd::find_literal`) instead of the hash-membership L2 gather.
    single_lit: Option<Vec<u8>>,
    /// `Some` when the pattern is a small (≤8 distinct first bytes) pure-literal alternation — routes
    /// to the register first-byte compares (`simd::find_multi`) instead of the L2 hash membership.
    multi_lit: Option<simd::MultiLit>,
    src: String,
}

/// the first `k` bytes at `i` as a little-endian u64 (`k <= 8`); caller ensures `i + k <= n`.
#[inline]
fn window(hay: &[u8], i: usize, _k: usize, kmask: u64) -> u64 {
    let n = hay.len();
    if i + 8 <= n {
        (unsafe { (hay.as_ptr().add(i) as *const u64).read_unaligned() }) & kmask
    } else {
        let mut pre = [0u8; 8];
        let avail = (n - i).min(8);
        pre[..avail].copy_from_slice(&hay[i..i + avail]);
        u64::from_le_bytes(pre) & kmask
    }
}

/// index of the first CONSUMING seg (skip leading zero-width `\b`), if any.
fn lead_idx(segs: &[Seg]) -> Option<usize> {
    segs.iter().position(|s| !matches!(s, Seg::WordB))
}

// ── matcher ─────────────────────────────────────────────────────────────────
/// match a linear segment program at `pos`; return the end offset of the (greedy) match.
fn match_segs(segs: &[Seg], hay: &[u8], pos: usize) -> Option<usize> {
    fn go(segs: &[Seg], si: usize, hay: &[u8], pos: usize) -> Option<usize> {
        if si == segs.len() { return Some(pos); }
        match &segs[si] {
            Seg::Lit(v) => {
                if pos + v.len() <= hay.len() && &hay[pos..pos + v.len()] == v.as_slice() {
                    go(segs, si + 1, hay, pos + v.len())
                } else { None }
            }
            Seg::WordB => {
                let before = pos > 0 && is_word(hay[pos - 1]);
                let after = pos < hay.len() && is_word(hay[pos]);
                if before != after { go(segs, si + 1, hay, pos) } else { None }
            }
            Seg::Class { mask, min, max } => {
                let mut avail = 0usize;
                while pos + avail < hay.len() && mask[hay[pos + avail] as usize] {
                    avail += 1;
                    if avail == *max { break; }
                }
                if avail < *min { return None; }
                let mut take = avail;
                loop {
                    if let Some(end) = go(segs, si + 1, hay, pos + take) { return Some(end); }
                    if take == *min { return None; }
                    take -= 1;
                }
            }
        }
    }
    go(segs, 0, hay, pos)
}

impl Regex {
    /// Compile a pattern (the `regex::Regex::new` shape). The surface syntax is parsed into the
    /// universal Term (`term::parse`) and lowered to the flat membership program (`term::lower` =
    /// `fromTerm` at the metal applicative); the engine below scans that with the stateless GET.
    pub fn new(pat: &str) -> Result<Regex, String> {
        let (alts, anchored_start, anchored_end) = term::parse_lower(pat)?;
        // classify each alt by its lead (first consuming seg)
        let mut lit_prefixes: Vec<(usize, Vec<u8>)> = Vec::new(); // (alt idx, lead literal bytes)
        let mut class_alts: Vec<usize> = Vec::new();
        let mut class_first = Box::new([false; 256]);
        for (ai, segs) in alts.iter().enumerate() {
            match lead_idx(segs).map(|li| &segs[li]) {
                Some(Seg::Lit(v)) => lit_prefixes.push((ai, v.clone())),
                Some(Seg::Class { mask, .. }) => {
                    class_alts.push(ai);
                    for b in 0..256 { if mask[b] { class_first[b] = true; } }
                }
                _ => {
                    // anchor-only / empty alt: no prefilter -> try every position
                    class_alts.push(ai);
                    for b in 0..256 { class_first[b] = true; }
                }
            }
        }
        // k = shortest lead-literal length (capped 8) — every lit alt has a k-byte prefix
        let k = lit_prefixes.iter().map(|(_, v)| v.len()).min().unwrap_or(1).clamp(1, 8);
        let kmask = if k >= 8 { u64::MAX } else { (1u64 << (8 * k)) - 1 };
        let lit_bits = 18u32; // 256 Kbit = 32 KB seen-table (L1/L2)
        let mut lit_seen = vec![0u64; (1usize << lit_bits) / 64];
        let mut lit_map: std::collections::HashMap<u64, Vec<usize>> = std::collections::HashMap::new();
        for (ai, v) in &lit_prefixes {
            let mut pre = [0u8; 8];
            pre[..k].copy_from_slice(&v[..k]);
            let w = u64::from_le_bytes(pre) & kmask;
            let s = (w.wrapping_mul(C) >> (64 - lit_bits)) as usize;
            lit_seen[s >> 6] |= 1u64 << (s & 63);
            lit_map.entry(w).or_default().push(*ai);
        }
        let has_lit = !lit_prefixes.is_empty();
        let has_class = !class_alts.is_empty();
        let pure_lit: Vec<Option<Vec<u8>>> = alts
            .iter()
            .map(|segs| match segs.first() {
                Some(Seg::Lit(v)) if segs.len() == 1 => Some(v.clone()),
                _ => None,
            })
            .collect();
        // the whole pattern is one unanchored literal? → the register XOR-compare fast path.
        let single_lit = if !anchored_start && !anchored_end && alts.len() == 1 && alts[0].len() == 1 {
            match &alts[0][0] {
                Seg::Lit(v) => Some(v.clone()),
                _ => None,
            }
        } else {
            None
        };
        // a small pure-literal alternation? → register first-byte compares (no hash table).
        let multi_lit = if !anchored_start && !anchored_end && single_lit.is_none()
            && pure_lit.len() > 1 && pure_lit.iter().all(Option::is_some)
        {
            let lits: Vec<Vec<u8>> = pure_lit.iter().filter_map(|x| x.clone()).filter(|v| !v.is_empty()).collect();
            let mut fbs: Vec<u8> = lits.iter().map(|v| v[0]).collect();
            fbs.sort_unstable();
            fbs.dedup();
            if !lits.is_empty() && lits.len() == pure_lit.len() && fbs.len() <= 8 {
                let mut by_first: Box<[Vec<Vec<u8>>; 256]> = Box::new(std::array::from_fn(|_| Vec::new()));
                for v in lits {
                    by_first[v[0] as usize].push(v);
                }
                Some(simd::MultiLit { fbs, by_first })
            } else {
                None
            }
        } else {
            None
        };
        Ok(Regex {
            alts, k, lit_bits, lit_seen, lit_map, has_lit,
            class_first, class_alts, has_class, pure_lit, anchored_start, anchored_end,
            single_lit, multi_lit,
            src: pat.to_string(),
        })
    }

    /// The per-position step (the prefiltered GET): the longest match starting exactly at `i`, or
    /// None. One window GET + (on hit) verify for literal alts; one class GET + verify for class
    /// alts. `#[inline]` so the scan loops below carry no call overhead.
    #[inline(always)]
    fn match_at(&self, hay: &[u8], i: usize, n: usize, kmask: u64, shift: u32) -> Option<usize> {
        let mut best: Option<usize> = None;
        if self.has_lit && i + self.k <= n {
            let w = window(hay, i, self.k, kmask);
            let s = (w.wrapping_mul(C) >> shift) as usize;
            if self.lit_seen[s >> 6] & (1u64 << (s & 63)) != 0 {
                if let Some(ais) = self.lit_map.get(&w) {
                    for &ai in ais {
                        let end = match &self.pure_lit[ai] {
                            Some(lit) if i + lit.len() <= n && &hay[i..i + lit.len()] == lit.as_slice() => Some(i + lit.len()),
                            Some(_) => None,
                            None => match_segs(&self.alts[ai], hay, i),
                        };
                        if let Some(end) = end {
                            if (!self.anchored_end || end == n) && best.map_or(true, |b| end > b) {
                                best = Some(end);
                            }
                        }
                    }
                }
            }
        }
        if self.has_class && i < n && self.class_first[hay[i] as usize] {
            for &ai in &self.class_alts {
                if let Some(end) = match_segs(&self.alts[ai], hay, i) {
                    if (!self.anchored_end || end == n) && best.map_or(true, |b| end > b) {
                        best = Some(end);
                    }
                }
            }
        }
        best
    }

    #[must_use]
    pub fn is_match(&self, hay: &[u8]) -> bool {
        self.find(hay).is_some()
    }

    /// Leftmost match (the `regex` default semantics).
    #[must_use]
    pub fn find(&self, hay: &[u8]) -> Option<Match> {
        if let Some(lit) = &self.single_lit {
            return simd::find_one(hay, lit);
        }
        let n = hay.len();
        let kmask = if self.k >= 8 { u64::MAX } else { (1u64 << (8 * self.k)) - 1 };
        let shift = 64 - self.lit_bits;
        let mut i = 0;
        while i <= n {
            if self.anchored_start && i != 0 {
                break;
            }
            if let Some(end) = self.match_at(hay, i, n, kmask, shift) {
                return Some(Match { start: i, end });
            }
            i += 1;
        }
        None
    }

    /// All non-overlapping leftmost matches (the `regex::find_iter` shape) — ONE pass, jumping past
    /// each match. The literal/class prefilter `match_at` is inlined, so this is the membership
    /// hot loop with a verify on hits.
    #[must_use]
    pub fn find_iter(&self, hay: &[u8]) -> Vec<Match> {
        let mut out = Vec::new();
        // single unanchored literal → the register XOR-compare (no hash, no L2 gather).
        if let Some(lit) = &self.single_lit {
            simd::find_literal(hay, lit, &mut out);
            return out;
        }
        // small pure-literal alternation → register first-byte compares (no L2 hash membership).
        if let Some(m) = &self.multi_lit {
            simd::find_multi(hay, m, &mut out);
            return out;
        }
        let n = hay.len();
        let kmask = if self.k >= 8 { u64::MAX } else { (1u64 << (8 * self.k)) - 1 };
        let shift = 64 - self.lit_bits;

        // SPECIALISED pure-literal hot loop (no class check, no per-byte engine branch): the
        // membership GET + inline verify + jump — the tightest form.
        if self.has_lit && !self.has_class && !self.anchored_start && !self.anchored_end {
            let mut i = 0;
            while i + self.k <= n {
                let w = window(hay, i, self.k, kmask);
                let s = (w.wrapping_mul(C) >> shift) as usize;
                if self.lit_seen[s >> 6] & (1u64 << (s & 63)) != 0 {
                    if let Some(ais) = self.lit_map.get(&w) {
                        let mut best = 0usize;
                        for &ai in ais {
                            match &self.pure_lit[ai] {
                                Some(lit) if lit.len() > best && i + lit.len() <= n && &hay[i..i + lit.len()] == lit.as_slice() => best = lit.len(),
                                Some(_) => {}
                                None => if let Some(end) = match_segs(&self.alts[ai], hay, i) { if end - i > best { best = end - i; } },
                            }
                        }
                        if best > 0 {
                            out.push(Match { start: i, end: i + best });
                            i += best;
                            continue;
                        }
                    }
                }
                i += 1;
            }
            return out;
        }

        // SPECIALISED pure-class hot loop (no membership GET, no per-byte engine branch): the
        // stateless class GET + verify-on-hit + jump.
        if self.has_class && !self.has_lit && !self.anchored_start && !self.anchored_end {
            let mut i = 0;
            while i < n {
                if self.class_first[hay[i] as usize] {
                    let mut best = 0usize;
                    for &ai in &self.class_alts {
                        if let Some(end) = match_segs(&self.alts[ai], hay, i) {
                            if end - i > best {
                                best = end - i;
                            }
                        }
                    }
                    if best > 0 {
                        out.push(Match { start: i, end: i + best });
                        i += best;
                        continue;
                    }
                }
                i += 1;
            }
            return out;
        }

        // general loop (mixed lit+class, or anchored): the inlined prefilter step
        let mut i = 0;
        while i <= n {
            if self.anchored_start && i != 0 {
                break;
            }
            if let Some(end) = self.match_at(hay, i, n, kmask, shift) {
                out.push(Match { start: i, end });
                i = if end > i { end } else { i + 1 };
                continue;
            }
            i += 1;
        }
        out
    }

    #[must_use]
    pub fn as_str(&self) -> &str { &self.src }

    /// true iff the pattern is a pure literal set (routes entirely through the membership prefilter)
    #[must_use]
    pub fn is_membership(&self) -> bool { self.has_lit && !self.has_class }

    /// The literals that EVERY match must contain — the index prefilter hook. For a single
    /// (unanchored) alternative, all its `Lit` segments are required by the concat, so a match's
    /// line must contain each. `None` for a top-level alternation (no single literal is guaranteed)
    /// or a pattern with no literal — the caller must then scan rather than narrow.
    #[must_use]
    pub fn required_literals(&self) -> Option<Vec<Vec<u8>>> {
        if self.anchored_start || self.anchored_end || self.alts.len() != 1 {
            return None;
        }
        let lits: Vec<Vec<u8>> = self.alts[0]
            .iter()
            .filter_map(|s| match s { Seg::Lit(v) => Some(v.clone()), _ => None })
            .filter(|v| v.len() >= 3)
            .collect();
        if lits.is_empty() { None } else { Some(lits) }
    }

    /// The regex-as-trigram-query hook (csearch-style). One entry per top-level alternative; each is
    /// that alternative's required literals (≥3 bytes — its concat ⇒ AND). The pattern matches iff
    /// SOME alternative matches (⇒ OR), so the index query is `OR over alts (AND over its literals)`.
    /// An EMPTY inner vec = that alternative has no usable literal (it can match "anything"), so the
    /// caller cannot narrow and must scan. Anchored patterns return one empty entry (scan).
    #[must_use]
    pub fn alt_literals(&self) -> Vec<Vec<Vec<u8>>> {
        if self.anchored_start || self.anchored_end {
            return vec![Vec::new()];
        }
        self.alts
            .iter()
            .map(|alt| {
                alt.iter()
                    .filter_map(|s| match s { Seg::Lit(v) => Some(v.clone()), _ => None })
                    .filter(|v| v.len() >= 3)
                    .collect()
            })
            .collect()
    }
}
