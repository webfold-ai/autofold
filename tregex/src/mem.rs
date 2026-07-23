//! THE MULTI-PATTERN PRIMITIVE — two faces of the HashTrinity over a literal set.
//!
//! `Dfa` is THE TRANSITION FACE — a byte automaton, the merge `(state, byteclass) → next`
//! (Web's graph face folded into a complete table). One array load per byte, but `state[n+1]`
//! depends on `state[n]`: a serial chain, latency-bound. This is the cold re-scan in a lab coat.
//!
//! `MemMatch` is THE MEMBERSHIP FACE — the streaming law (`Substrate/Collapse.streaming_law`).
//! Certify the patterns ONCE (a bit-array of their k-byte prefixes); then read each position
//! INDEPENDENTLY — one window load, one hashed GET, no carried state. The GET loads pipeline
//! (nothing depends on the previous), so it is throughput-bound, not latency-bound. The rare
//! bit-set hit verifies the full pattern (the Map face). Measured ~2× the DFA, ~1.35× aho-corasick.

use std::collections::VecDeque;

const ACCEPT: u32 = 0x8000_0000;
const STATE: u32 = 0x7fff_ffff;

pub struct Dfa {
    trans: Vec<u32>,        // [num_states * nclass]; top bit = accept
    class: [u32; 256],      // byte -> class (alphabet equivalence; 0 = "other")
    nclass: usize,
    outputs: Vec<Vec<u32>>, // [num_states]; pattern ids ending in this state
    pub lens: Vec<usize>,
}

impl Dfa {
    #[must_use]
    pub fn build(patterns: &[&[u8]]) -> Dfa {
        // --- byte classes: significant bytes (used in patterns) each get a class; rest -> 0.
        let mut sig = [false; 256];
        for p in patterns {
            for &b in p.iter() {
                sig[b as usize] = true;
            }
        }
        let mut class = [0u32; 256];
        let mut nclass = 1usize; // class 0 = "other"
        let mut rep: Vec<usize> = vec![{
            // a representative byte for class 0: the first non-significant byte (exists for ASCII patterns)
            (0..256).find(|&b| !sig[b]).unwrap_or(0)
        }];
        for b in 0..256 {
            if sig[b] {
                class[b] = nclass as u32;
                rep.push(b);
                nclass += 1;
            }
        }

        // --- trie (goto), sparse during construction (keyed by raw byte).
        let mut goto: Vec<[i64; 256]> = vec![[-1; 256]];
        let mut outputs: Vec<Vec<u32>> = vec![vec![]];
        let lens: Vec<usize> = patterns.iter().map(|p| p.len()).collect();
        for (pid, pat) in patterns.iter().enumerate() {
            let mut s = 0usize;
            for &b in pat.iter() {
                let nxt = goto[s][b as usize];
                s = if nxt >= 0 {
                    nxt as usize
                } else {
                    let n = goto.len();
                    goto.push([-1; 256]);
                    outputs.push(vec![]);
                    goto[s][b as usize] = n as i64;
                    n
                };
            }
            outputs[s].push(pid as u32);
        }
        let n = goto.len();

        // --- failure links (BFS), merging outputs along the fail chain (overlapping matches).
        let mut fail = vec![0u32; n];
        let mut q = VecDeque::new();
        for b in 0..256 {
            let t = goto[0][b];
            if t > 0 {
                fail[t as usize] = 0;
                q.push_back(t as usize);
            }
        }
        while let Some(s) = q.pop_front() {
            for b in 0..256 {
                let t = goto[s][b];
                if t < 0 {
                    continue;
                }
                let t = t as usize;
                q.push_back(t);
                let mut f = fail[s] as usize;
                while f != 0 && goto[f][b] < 0 {
                    f = fail[f] as usize;
                }
                let cand = goto[f][b];
                fail[t] = if cand >= 0 && cand as usize != t { cand as u32 } else { 0 };
                let extra = outputs[fail[t] as usize].clone();
                outputs[t].extend(extra);
            }
        }

        // --- complete table over CLASSES, in BFS order (fail row already complete).
        let mut trans = vec![0u32; n * nclass];
        let mut order = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut q2 = VecDeque::new();
        q2.push_back(0usize);
        seen[0] = true;
        while let Some(s) = q2.pop_front() {
            order.push(s);
            for b in 0..256 {
                let t = goto[s][b];
                if t > 0 && !seen[t as usize] {
                    seen[t as usize] = true;
                    q2.push_back(t as usize);
                }
            }
        }
        for &s in &order {
            for c in 0..nclass {
                let b = rep[c];
                let next = if goto[s][b] >= 0 {
                    goto[s][b] as u32
                } else if s == 0 {
                    0
                } else {
                    trans[fail[s] as usize * nclass + c] & STATE
                };
                let tag = if outputs[next as usize].is_empty() { 0 } else { ACCEPT };
                trans[s * nclass + c] = next | tag;
            }
        }
        Dfa { trans, class, nclass, outputs, lens }
    }

    /// THE HOT LOOP — two L1 loads per byte (class map, transition), nothing else off the accept path.
    #[must_use]
    pub fn count(&self, hay: &[u8]) -> usize {
        let trans = &self.trans;
        let class = &self.class;
        let nclass = self.nclass;
        let mut s = 0usize;
        let mut c = 0usize;
        for &b in hay {
            let cls = unsafe { *class.get_unchecked(b as usize) } as usize;
            let cell = unsafe { *trans.get_unchecked(s * nclass + cls) };
            s = (cell & STATE) as usize;
            if cell & ACCEPT != 0 {
                c += unsafe { self.outputs.get_unchecked(s) }.len();
            }
        }
        c
    }

    pub fn find_all(&self, hay: &[u8], out: &mut Vec<(usize, u32)>) {
        let trans = &self.trans;
        let class = &self.class;
        let nclass = self.nclass;
        let mut s = 0usize;
        for (i, &b) in hay.iter().enumerate() {
            let cls = unsafe { *class.get_unchecked(b as usize) } as usize;
            let cell = unsafe { *trans.get_unchecked(s * nclass + cls) };
            s = (cell & STATE) as usize;
            if cell & ACCEPT != 0 {
                for &pid in &self.outputs[s] {
                    out.push((i, pid));
                }
            }
        }
    }

    #[must_use]
    pub fn num_states(&self) -> usize {
        self.outputs.len()
    }
    #[must_use]
    pub fn num_classes(&self) -> usize {
        self.nclass
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// THE MEMBERSHIP FACE — the streaming law, NOT the re-scan (Substrate/Collapse).
// ═══════════════════════════════════════════════════════════════════════════

const C: u64 = 0x9E37_79B9_7F4A_7C15;

pub struct MemMatch {
    seen: Vec<u64>, // bit-array indexed by hash(prefix); the certified rest state
    bits: u32,
    k: usize,    // window = the shortest pattern's length (every pattern has a k-prefix)
    kmask: u64,
    /// exact k-prefix value -> the patterns sharing it (the rare verify path; Map face)
    verify: std::collections::HashMap<u64, Vec<(Vec<u8>, u32)>>,
    pub npat: usize,
}

impl MemMatch {
    #[inline]
    fn slot(&self, w: u64) -> usize {
        (w.wrapping_mul(C) >> (64 - self.bits)) as usize
    }

    #[must_use]
    pub fn build(patterns: &[&[u8]]) -> MemMatch {
        let k = patterns.iter().map(|p| p.len()).min().unwrap_or(1).min(8);
        let kmask = if k >= 8 { u64::MAX } else { (1u64 << (8 * k)) - 1 };
        let bits = 22u32; // 2^22 bits = 512 KB; sparse for a real (rare-pattern) set
        let mut m = MemMatch {
            seen: vec![0u64; (1usize << bits) / 64],
            bits,
            k,
            kmask,
            verify: std::collections::HashMap::new(),
            npat: patterns.len(),
        };
        for (pid, pat) in patterns.iter().enumerate() {
            let mut pre = [0u8; 8];
            pre[..k].copy_from_slice(&pat[..k]);
            let w = u64::from_le_bytes(pre) & kmask;
            let s = m.slot(w);
            m.seen[s >> 6] |= 1u64 << (s & 63);
            m.verify.entry(w).or_default().push((pat.to_vec(), pid as u32));
        }
        m
    }

    /// Leftmost match at or after `from`: scan with the fast membership GET, return
    /// `(start, longest_len)` of the first real match. The drop-in `find_iter`'s candidate finder.
    #[must_use]
    pub fn find_at(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        let n = hay.len();
        if n < self.k {
            return None;
        }
        let kmask = self.kmask;
        let shift = 64 - self.bits;
        let seen = &self.seen;
        let p = hay.as_ptr();
        let fast = n.saturating_sub(7);
        let scan_end = n - self.k;
        let mut i = from;
        while i <= scan_end {
            let w = if i < fast {
                (unsafe { (p.add(i) as *const u64).read_unaligned() }) & kmask
            } else {
                let mut pre = [0u8; 8];
                let avail = (n - i).min(8);
                pre[..avail].copy_from_slice(&hay[i..i + avail]);
                u64::from_le_bytes(pre) & kmask
            };
            let s = (w.wrapping_mul(C) >> shift) as usize;
            if unsafe { *seen.get_unchecked(s >> 6) } & (1u64 << (s & 63)) != 0 {
                if let Some(cands) = self.verify.get(&w) {
                    let mut best = 0usize;
                    for (pat, _) in cands {
                        if pat.len() > best && i + pat.len() <= n && &hay[i..i + pat.len()] == pat.as_slice() {
                            best = pat.len();
                        }
                    }
                    if best > 0 {
                        return Some((i, best));
                    }
                }
            }
            i += 1;
        }
        None
    }

    /// Non-overlapping leftmost-longest matches as `(start, end)`, in ONE pass.
    #[must_use]
    pub fn matches_nonoverlapping(&self, hay: &[u8]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let n = hay.len();
        if n < self.k {
            return out;
        }
        let kmask = self.kmask;
        let shift = 64 - self.bits;
        let seen = &self.seen;
        let p = hay.as_ptr();
        let fast = n.saturating_sub(7);
        let scan_end = n - self.k;
        let mut i = 0usize;
        while i <= scan_end {
            let w = if i < fast {
                (unsafe { (p.add(i) as *const u64).read_unaligned() }) & kmask
            } else {
                let mut pre = [0u8; 8];
                let avail = (n - i).min(8);
                pre[..avail].copy_from_slice(&hay[i..i + avail]);
                u64::from_le_bytes(pre) & kmask
            };
            let s = (w.wrapping_mul(C) >> shift) as usize;
            if unsafe { *seen.get_unchecked(s >> 6) } & (1u64 << (s & 63)) != 0 {
                if let Some(cands) = self.verify.get(&w) {
                    let mut best = 0usize;
                    for (pat, _) in cands {
                        if pat.len() > best && i + pat.len() <= n && &hay[i..i + pat.len()] == pat.as_slice() {
                            best = pat.len();
                        }
                    }
                    if best > 0 {
                        out.push((i, i + best));
                        i += best;
                        continue;
                    }
                }
            }
            i += 1;
        }
        out
    }

    /// Count all occurrences (overlapping, by start position). The hot loop: one window load,
    /// one membership GET per position — both independent across positions, so they pipeline.
    #[must_use]
    pub fn count(&self, hay: &[u8]) -> usize {
        let n = hay.len();
        if n < self.k {
            return 0;
        }
        let kmask = self.kmask;
        let shift = 64 - self.bits;
        let seen = &self.seen;
        let mut c = 0usize;
        let fast = n.saturating_sub(7);
        let p = hay.as_ptr();
        for i in 0..fast {
            let w = unsafe { (p.add(i) as *const u64).read_unaligned() } & kmask;
            let s = (w.wrapping_mul(C) >> shift) as usize;
            if unsafe { *seen.get_unchecked(s >> 6) } & (1u64 << (s & 63)) != 0 {
                if let Some(cands) = self.verify.get(&w) {
                    for (pat, _) in cands {
                        if i + pat.len() <= n && &hay[i..i + pat.len()] == pat.as_slice() {
                            c += 1;
                        }
                    }
                }
            }
        }
        // tail (last <8 positions): assemble the window safely
        for i in fast..=n.saturating_sub(self.k) {
            let mut pre = [0u8; 8];
            let avail = (n - i).min(8);
            pre[..avail].copy_from_slice(&hay[i..i + avail]);
            let w = u64::from_le_bytes(pre) & kmask;
            let s = self.slot(w);
            if seen[s >> 6] & (1u64 << (s & 63)) != 0 {
                if let Some(cands) = self.verify.get(&w) {
                    for (pat, _) in cands {
                        if i + pat.len() <= n && &hay[i..i + pat.len()] == pat.as_slice() {
                            c += 1;
                        }
                    }
                }
            }
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlapping_and_basic() {
        let pats: &[&[u8]] = &[b"he", b"she", b"his", b"hers"];
        let dfa = Dfa::build(pats);
        let mut out = Vec::new();
        dfa.find_all(b"ushers", &mut out);
        let ids: Vec<u32> = out.iter().map(|&(_, p)| p).collect();
        assert!(ids.contains(&1));
        assert!(ids.contains(&0));
        assert!(ids.contains(&3));
    }
    #[test]
    fn membership_parity() {
        let pats: &[&[u8]] = &[b"he", b"she", b"his", b"hers", b"the"];
        let dfa = Dfa::build(pats);
        let mem = MemMatch::build(pats);
        let hay = b"ushers the cashier hisses where he hershey";
        assert_eq!(dfa.count(hay), mem.count(hay), "membership must match DFA count");
    }
}
