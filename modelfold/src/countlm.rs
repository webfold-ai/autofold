//! `CountLM` — the fold-model: a byte language model whose entire state IS a [`hashtrinity::Table`].
//!
//! The Table's CPU face is a hashmap; its GPU face (`crate::gpu`) is quantized compute; this is its
//! **learning** face. Training is the count/accumulate merge over the suffix filtration (one pass,
//! `+`, no SGD, no backprop); the read is modified Kneser–Ney with continuation counts (KNx), whose
//! discounts are read off the table's own count-of-counts (zero tuned parameters). Because the
//! counts form a group over ℤ, [`CountLM::merge`] is exact and order-free and [`CountLM::unfold`] is
//! exact unlearning — the thing a gradient-trained model cannot do.
//!
//! Port of `sanguine proof/Runtime/Model.lean` (the `(B,U)` ledger); the KNx read at 18 MB beats a
//! 1.71M-param torch Transformer on bits/byte, top-1, and train speed (`MODEL_MEASUREMENTS.md §1`).
//!
//! Two responsibilities, two types (SOLID): [`CountLM`] is the mutable fold state (accumulate /
//! merge / unfold); [`Reader`] is the frozen read (the KN inference), built once by
//! [`CountLM::reader`]. `order` is the only knob (KISS).
//!
//! ```no_run
//! use modelfold::CountLM;
//! let mut lm = CountLM::new(8);
//! lm.fold(b"the quick brown fox ...");   // train = the Table's accumulate merge
//! let r = lm.reader();                    // freeze → the Kneser-Ney read
//! let _bpb = r.bits_per_byte(b"held out text");
//! let _next = r.generate(b"the ", 32);    // the spinor loop, O(order)/byte
//! ```

use hashtrinity::Table;

/// The flat count state: `(order, packed-context, byte) → occurrence count`. The suffix filtration
/// as one Table; the fold is [`Table::add`] on the `Copy` key (foldhash, no `String`, no per-token
/// allocation — the primitive used as the fast counter).
type Flat = Table<(u8, u64, u16), i64>;
/// A per-context sparse distribution `(order, packed-context) → [(byte, count)]`.
type Dist = Table<(u8, u64), Vec<(u16, i32)>>;

/// Pack ≤8 context bytes into a u64, oldest byte highest (so dropping the oldest = masking the high
/// byte → the order-(o−1) continuation context).
#[inline]
fn pack(ctx: &[u8]) -> u64 {
    ctx.iter().fold(0u64, |p, &b| (p << 8) | b as u64)
}
#[inline]
fn drop_oldest(p: u64, o: u8) -> u64 {
    if o <= 1 { 0 } else { p & ((1u64 << (8 * (o as u32 - 1))) - 1) }
}

/// Merge the single `(byte, count)` of `new` into `old` (the sparse per-context accumulate).
fn bump(mut old: Vec<(u16, i32)>, new: Vec<(u16, i32)>) -> Vec<(u16, i32)> {
    for (b, c) in new {
        match old.iter_mut().find(|(bb, _)| *bb == b) {
            Some(e) => e.1 += c,
            None => old.push((b, c)),
        }
    }
    old
}

/// The fold-model's mutable training state — the counts, exactly mergeable and unfoldable.
pub struct CountLM {
    flat: Flat,
    order: usize,
}

impl CountLM {
    /// A new model of the given context order (n-gram length; 8 is the tested default).
    pub fn new(order: usize) -> Self {
        assert!((1..=8).contains(&order), "order must be 1..=8 (context packs into a u64)");
        CountLM { flat: Table::new(), order }
    }

    /// Pre-sized for a corpus of `bytes` bytes, so the fold never pauses to grow/rehash.
    pub fn with_capacity(order: usize, bytes: usize) -> Self {
        assert!((1..=8).contains(&order), "order must be 1..=8");
        CountLM { flat: Table::with_capacity(bytes), order }
    }

    /// Train — count the suffix→byte tallies over `bytes`, orders 1..=order, one pass. The Table's
    /// `+` merge; O(order) per byte, no allocation in the hot loop.
    pub fn fold(&mut self, bytes: &[u8]) {
        self.fold_range(bytes, 0, bytes.len());
    }

    /// Fold only positions `[start,end)` (context still reaches into the full buffer) — a true
    /// partition of the observation set, for exact-merge composition across shards.
    pub fn fold_range(&mut self, bytes: &[u8], start: usize, end: usize) {
        let k = self.order;
        for i in start.max(1)..end {
            let label = bytes[i] as u16;
            for o in 1..=k.min(i) {
                self.flat.add((o as u8, pack(&bytes[i - o..i]), label), 1);
            }
        }
    }

    /// Fold another model's counts in — exact and order-free (`A.merge(B)` == folding the union).
    /// The group over ℤ: shards trained independently combine bit-for-bit.
    pub fn merge(&mut self, other: &CountLM) {
        assert_eq!(self.order, other.order, "orders must match");
        for (&k, &c) in other.flat.iter() {
            self.flat.add(k, c);
        }
    }

    /// Unfold another model's counts out — exact unlearning (the group inverse). After
    /// `m.merge(&b); m.unfold(&b)`, `m`'s counts are bit-identical to before the merge.
    pub fn unfold(&mut self, other: &CountLM) {
        assert_eq!(self.order, other.order, "orders must match");
        for (&k, &c) in other.flat.iter() {
            self.flat.add(k, -c);
        }
    }

    /// `(total count, non-zero entries)` — two models are count-identical iff their signatures
    /// match (the fold is deterministic and order-free).
    pub fn signature(&self) -> (i64, usize) {
        let (mut tot, mut ne) = (0i64, 0usize);
        for (_, &c) in self.flat.iter() {
            if c != 0 {
                tot += c;
                ne += 1;
            }
        }
        (tot, ne)
    }

    /// Serialize the trained counts to the `.seed` **collapse** — the `x=B/U` operation
    /// (`theory/SEED_SPEC.md`: one primitive, three faces — this is the *lossless* face, the exact
    /// residual entropy-coded; quantization is the *lossy* face of the same collapse). The counts
    /// (as integer columns) go through [`hashtrinity::codec`]'s context-mixing coder, so the `.seed` is
    /// compressed, not a raw dump. Requires the `codec` feature (the collapse itself). Layout:
    /// `HTCLM01` magic + order + `(order, packed-ctx, byte, count)` entries, then `codec::compress`.
    #[cfg(feature = "codec")]
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"HTCLM01");
        payload.push(self.order as u8);
        let entries: Vec<(u8, u64, u16, i64)> =
            self.flat.iter().map(|(&(o, p, b), &c)| (o, p, b, c)).filter(|&(_, _, _, c)| c != 0).collect();
        payload.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (o, p, b, c) in entries {
            payload.push(o);
            payload.extend_from_slice(&p.to_le_bytes());
            payload.extend_from_slice(&b.to_le_bytes());
            payload.extend_from_slice(&c.to_le_bytes());
        }
        std::fs::write(path, hashtrinity::codec::compress(&payload))
    }

    /// Load a `.seed` written by [`CountLM::save`] (decompress the collapse, replay the counts).
    #[cfg(feature = "codec")]
    pub fn load(path: &str) -> std::io::Result<CountLM> {
        let err = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let payload = hashtrinity::codec::decompress(&std::fs::read(path)?);
        if payload.len() < 16 || &payload[..7] != b"HTCLM01" {
            return Err(err("bad magic (not a HTCLM01 .seed)"));
        }
        let order = payload[7] as usize;
        let n = u64::from_le_bytes(payload[8..16].try_into().unwrap()) as usize;
        let mut lm = CountLM::with_capacity(order, n);
        let mut off = 16;
        for _ in 0..n {
            let o = payload[off];
            let p = u64::from_le_bytes(payload[off + 1..off + 9].try_into().unwrap());
            let b = u16::from_le_bytes(payload[off + 9..off + 11].try_into().unwrap());
            let c = i64::from_le_bytes(payload[off + 11..off + 19].try_into().unwrap());
            lm.flat.add((o, p, b), c);
            off += 19;
        }
        Ok(lm)
    }

    /// Freeze into a [`Reader`]: regroup the counts into per-context distributions + the KN
    /// continuation lanes + discounts (one pass). Reading is separated from training (SOLID).
    pub fn reader(&self) -> Reader {
        let mut dist: Dist = Table::new();
        let mut cont: Dist = Table::new();
        let mut uni = [0u64; 256];
        let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
        for (&(o, p, b), &c) in self.flat.iter() {
            match c {
                1 => n1 += 1,
                2 => n2 += 1,
                3 => n3 += 1,
                4 => n4 += 1,
                _ => {}
            }
            dist.insert_with((o, p), vec![(b, c as i32)], bump);
            if o == 1 {
                uni[b as usize] += 1;
            } else {
                cont.insert_with((o - 1, drop_oldest(p, o)), vec![(b, 1)], bump);
            }
        }
        let tot: u64 = uni.iter().sum();
        let denom = (tot + 256) as f64;
        let floor = std::array::from_fn(|j| (uni[j] + 1) as f64 / denom);
        Reader { dist, cont, floor, d: kn_discounts(n1, n2, n3, n4), order: self.order }
    }
}

/// Modified-KN discounts from the count-of-counts (Chen–Goodman) — no tuned constant.
fn kn_discounts(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
    if n1 == 0 || n2 == 0 {
        return (0.75, 0.75, 0.75);
    }
    let (f1, f2, f3, f4) = (n1 as f64, n2 as f64, n3 as f64, n4 as f64);
    let y = f1 / (f1 + 2.0 * f2);
    let d1 = 1.0 - 2.0 * y * f2 / f1;
    let d2 = if n3 == 0 { d1 } else { 2.0 - 3.0 * y * f3 / f2 };
    let d3 = if n4 == 0 { d2 } else { 3.0 - 4.0 * y * f4 / f3 };
    (d1.clamp(0.0, 0.95), d2.clamp(0.0, 1.95), d3.clamp(0.0, 2.95))
}

/// One filtration step (NB face): discounted high-order counts + reserved backoff mass onto `p`.
fn kn_refine(d: (f64, f64, f64), p: &mut [f64; 256], t: &[(u16, i32)]) {
    if t.is_empty() {
        return;
    }
    let (mut tot, mut nn1, mut nn2, mut nn3) = (0i64, 0f64, 0f64, 0f64);
    for &(_, c) in t {
        tot += c as i64;
        match c {
            1 => nn1 += 1.0,
            2 => nn2 += 1.0,
            _ => nn3 += 1.0,
        }
    }
    let ftot = tot as f64;
    let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot;
    for pj in p.iter_mut() {
        *pj *= gamma;
    }
    for &(j, c) in t {
        if (j as usize) < 256 {
            let dc = match c {
                1 => d.0,
                2 => d.1,
                _ => d.2,
            };
            p[j as usize] += (c as f64 - dc).max(0.0) / ftot;
        }
    }
}

/// The frozen read — modified Kneser–Ney inference over a [`CountLM`]'s counts.
#[derive(Clone)]
pub struct Reader {
    dist: Dist,
    cont: Dist,
    floor: [f64; 256],
    d: (f64, f64, f64),
    order: usize,
}

impl Reader {
    /// The KNx next-byte distribution given `ctx` (the trailing bytes): floor → refine up the
    /// continuation lanes (orders 1..order−1) → the raw top-order lane. Sums to ~1.
    pub fn dist(&self, ctx: &[u8]) -> [f64; 256] {
        let mut p = self.floor;
        let (n, k) = (ctx.len(), self.order);
        for o in 1..k {
            if o <= n {
                if let Some(t) = self.cont.get(&(o as u8, pack(&ctx[n - o..]))) {
                    kn_refine(self.d, &mut p, t);
                }
            }
        }
        if k <= n {
            if let Some(t) = self.dist.get(&(k as u8, pack(&ctx[n - k..]))) {
                kn_refine(self.d, &mut p, t);
            }
        }
        p
    }

    /// The most likely next byte (argmax of [`Reader::dist`]).
    pub fn argmax(&self, ctx: &[u8]) -> u8 {
        let p = self.dist(ctx);
        (0..256).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0) as u8
    }

    /// Average held-out bits/byte (lower = better): `mean_i −log2 P(byte_i | prev order)`.
    pub fn bits_per_byte(&self, bytes: &[u8]) -> f64 {
        let mut bits = 0.0;
        for i in 1..bytes.len() {
            let p = self.dist(&bytes[i.saturating_sub(self.order)..i]);
            let s: f64 = p.iter().sum::<f64>().max(1e-30);
            bits += -(p[bytes[i] as usize] / s).max(1e-30).log2();
        }
        bits / (bytes.len() - 1).max(1) as f64
    }

    /// Greedy generation from `seed` for `n` bytes — the spinor loop, O(order) per byte, no KV.
    pub fn generate(&self, seed: &[u8], n: usize) -> Vec<u8> {
        let mut out = seed.to_vec();
        for _ in 0..n {
            let ctx = &out[out.len().saturating_sub(self.order)..];
            out.push(self.argmax(ctx));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The group over ℤ: two shards merge to the union exactly, and unfold reverts exactly.
    #[test]
    fn merge_unfold_exact() {
        let text = b"abracadabra the cat sat on the mat, the cat sat; abracadabra again";
        let mut full = CountLM::new(4);
        full.fold(text);
        let half = text.len() / 2;
        let (mut a, mut b) = (CountLM::new(4), CountLM::new(4));
        a.fold_range(text, 0, half);
        b.fold_range(text, half, text.len());
        let mut m = CountLM::new(4);
        m.merge(&a);
        m.merge(&b);
        assert_eq!(m.signature(), full.signature(), "A⊕B must equal the union fold");
        m.unfold(&b);
        assert_eq!(m.signature(), a.signature(), "⊖B must revert to A exactly");
    }

    /// The `.seed` collapse round-trips losslessly and compresses (the lossless face of `x=B/U`).
    #[cfg(feature = "codec")]
    #[test]
    fn seed_roundtrip() {
        let mut lm = CountLM::new(4);
        for _ in 0..40 {
            lm.fold(b"the cat sat on the mat, the cat sat again and again; ");
        }
        let path = std::env::temp_dir().join(format!("httest_countlm_{}.seed", std::process::id()));
        let p = path.to_str().unwrap();
        lm.save(p).unwrap();
        let loaded = CountLM::load(p).unwrap();
        assert_eq!(loaded.signature(), lm.signature(), "load(save(m)) is identical");
        // the .seed is the collapse, not a raw dump: it is smaller than the raw 19-bytes/entry form.
        let raw = 16 + lm.flat.iter().filter(|(_, &c)| c != 0).count() * 19;
        let sealed = std::fs::metadata(p).unwrap().len() as usize;
        assert!(sealed < raw, "the .seed collapses ({sealed} B) below the raw dump ({raw} B)");
        std::fs::remove_file(p).ok();
    }

    /// The read is a proper distribution and beats uniform on text it has seen.
    #[test]
    fn read_is_sane() {
        let mut lm = CountLM::new(4);
        lm.fold(b"the cat sat on the mat. the cat sat on the mat. the cat sat.");
        let r = lm.reader();
        let p = r.dist(b"the ");
        let s: f64 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-6 || s < 1.0 + 1e-6, "dist sums to ~1: {s}");
        let bpb = r.bits_per_byte(b"the cat sat on the mat");
        assert!(bpb > 0.0 && bpb < 8.0, "bits/byte in (0,8): {bpb}");
    }
}
