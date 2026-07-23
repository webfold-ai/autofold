//! The readout face — the Being arm as a BASIS of invertible transforms, fit by readout not search.
//!
//! `encode_i64` finds a degree-≤2 generator by `exact_deg2`: one O(n) pass that CHECKS a candidate
//! closed form. That is not a search over programs — it is a READOUT of one coordinate. This face is
//! that move with a basis: a handful of invertible byte transforms (the candidate coordinates), each
//! fit by applying it ONCE and measuring the residual entropy (`Kfam` made operational — least
//! description over the basis, `proof/Substrate/KolmogorovClosure.lean`). No parameter search: the
//! coordinate is the transform that flattens the stream, found by reading each candidate, not by
//! iterating one.
//!
//! Every transform is INVERTIBLE (a unit, mod 256 with wrapping) — the coordinate round-trips, so the
//! `(coordinate, residual)` split is lossless: the same requirement as the hashmap's `PHI` fold
//! (`CoordinateReadout.SeedSizing.decode_homeSlot_residual`, `PHI` a unit ⇒ the fold is a bijection).
//! The readout IS `/`: divide out the coordinate transform; the residual is what `/` cannot invert
//! (the null cone). Then COMPOSE — the readout finds the coordinate (Being `B`), cm codes the residual
//! (Null `U`). `x = B/U`. When no transform flattens the stream (prose), the basis falls to identity
//! and cm does the whole job: the residual that survives every transform is the dark fiber
//! (`1 − coneFraction`, `SpectralFold`), the genuinely incompressible `U`.

/// A candidate coordinate — an invertible byte transform. `Stride(k)` subtracts the value `k` back
/// (periodic/tabular structure); the rest are the difference/xor floors. All wrap mod 256 and keep
/// their leading `seed` bytes verbatim so the inverse can walk forward.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Xform {
    Id,
    Delta1,
    Delta2,
    Xor1,
    Stride(u32),
}

impl Xform {
    /// The tag byte, self-delimiting with `Stride`'s `k` folded in above 4.
    fn tag(self) -> u8 {
        match self {
            Xform::Id => 0,
            Xform::Delta1 => 1,
            Xform::Delta2 => 2,
            Xform::Xor1 => 3,
            Xform::Stride(_) => 4,
        }
    }
    /// The count of leading bytes carried verbatim (the seeds the inverse starts from).
    fn seed_len(self) -> usize {
        match self {
            Xform::Id => 0,
            Xform::Delta1 | Xform::Xor1 => 1,
            Xform::Delta2 => 2,
            Xform::Stride(k) => k as usize,
        }
    }

    /// Apply the transform — `a` → residual. Leading `seed_len` bytes pass through; the rest is the
    /// difference from the transform's prediction. One pass, no allocation beyond the output.
    fn forward(self, a: &[u8]) -> Vec<u8> {
        let n = a.len();
        let s = self.seed_len().min(n);
        let mut r = Vec::with_capacity(n);
        r.extend_from_slice(&a[..s]);
        match self {
            Xform::Id => r.extend_from_slice(&a[s..]),
            Xform::Delta1 => {
                for i in s..n {
                    r.push(a[i].wrapping_sub(a[i - 1]));
                }
            }
            Xform::Delta2 => {
                for i in s..n {
                    let p = a[i - 1].wrapping_mul(2).wrapping_sub(a[i - 2]);
                    r.push(a[i].wrapping_sub(p));
                }
            }
            Xform::Xor1 => {
                for i in s..n {
                    r.push(a[i] ^ a[i - 1]);
                }
            }
            Xform::Stride(k) => {
                let k = k as usize;
                for i in s..n {
                    r.push(a[i].wrapping_sub(a[i - k]));
                }
            }
        }
        r
    }

    /// Invert the transform — residual → `a`. The `from_coord`: walk forward, re-adding the
    /// prediction the forward pass subtracted. Lossless because each step is invertible mod 256.
    fn inverse(self, r: &[u8]) -> Vec<u8> {
        let n = r.len();
        let s = self.seed_len().min(n);
        let mut a = Vec::with_capacity(n);
        a.extend_from_slice(&r[..s]);
        match self {
            Xform::Id => a.extend_from_slice(&r[s..]),
            Xform::Delta1 => {
                for i in s..n {
                    a.push(r[i].wrapping_add(a[i - 1]));
                }
            }
            Xform::Delta2 => {
                for i in s..n {
                    let p = a[i - 1].wrapping_mul(2).wrapping_sub(a[i - 2]);
                    a.push(r[i].wrapping_add(p));
                }
            }
            Xform::Xor1 => {
                for i in s..n {
                    a.push(r[i] ^ a[i - 1]);
                }
            }
            Xform::Stride(k) => {
                let k = k as usize;
                for i in s..n {
                    a.push(r[i].wrapping_add(a[i - k]));
                }
            }
        }
        a
    }
}

/// Order-0 entropy of a byte slice, in bits — the fit metric. A flatter residual (a coordinate that
/// captured the structure) has lower entropy; the readout picks the minimum. This IS the fit: apply
/// the candidate, read the entropy — no iteration.
fn entropy_bits(r: &[u8]) -> f64 {
    if r.is_empty() {
        return 0.0;
    }
    let mut hist = [0u32; 256];
    for &b in r {
        hist[b as usize] += 1;
    }
    let n = r.len() as f64;
    let mut h = 0.0;
    for &c in &hist {
        if c != 0 {
            let p = f64::from(c) / n;
            h -= p * p.log2();
        }
    }
    h * n // total bits, not per-byte — so it weighs the whole stream
}

/// Is the residual (past its seeds) a single repeated byte? Then the stream is an EXACT generator
/// under this transform — store the seed and collapse to O(1), no coder (the `const_from_almost_nothing`
/// case, `KolmogorovClosure`). Returns the constant byte if so.
fn constant_tail(r: &[u8], seed: usize) -> Option<u8> {
    let tail = r.get(seed..)?;
    match tail.first() {
        None => Some(0), // no tail: pure seed, treat as constant-0 residual
        Some(&c) => {
            if tail.iter().all(|&b| b == c) {
                Some(c)
            } else {
                None
            }
        }
    }
}

/// The basis of candidate coordinates tried on `a`. The fixed floors, plus a few strides fit by
/// readout (each applied once); the detected best stride rides in `Stride(k)`.
fn basis(n: usize) -> Vec<Xform> {
    let mut b = vec![Xform::Id, Xform::Delta1, Xform::Delta2, Xform::Xor1];
    // strides: powers of two up to the stream, plus small primes — periodic/tabular periods. Each is
    // one readout pass; no search over k, a fixed candidate set (the basis IS the freedom).
    for &k in &[2u32, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        if (k as usize) < n {
            b.push(Xform::Stride(k));
        }
    }
    b
}

const MODE_EXACT: u8 = 0; // the readout collapsed it: seed only, O(1) in N
const MODE_FLOOR: u8 = 1; // readout + cm on the residual: B (coordinate) + U (coded)

fn put_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}
fn get_uvarint(bytes: &[u8], pos: &mut usize) -> u64 {
    let (mut v, mut sh) = (0u64, 0u32);
    loop {
        let b = bytes[*pos];
        *pos += 1;
        v |= u64::from(b & 0x7f) << sh;
        if b & 0x80 == 0 {
            break;
        }
        sh += 7;
    }
    v
}

/// Compress by readout: fit every candidate coordinate (one pass each), take the flattest, and either
/// COLLAPSE to the seed (exact generator) or code the residual with cm (`B` coordinate + `U` residual).
/// Frame: `[stride k?][MODE][tag][k lo byte][ body ]`.
#[must_use]
pub fn compress(a: &[u8]) -> Vec<u8> {
    let n = a.len();
    // fit: the coordinate is the transform of least residual entropy — read each, don't search one.
    let mut best = Xform::Id;
    let mut best_bits = f64::INFINITY;
    let mut best_r = a.to_vec();
    for x in basis(n) {
        let r = x.forward(a);
        let bits = entropy_bits(&r);
        if bits < best_bits {
            best_bits = bits;
            best = x;
            best_r = r;
        }
    }
    let seed = best.seed_len().min(n);
    let mut out = Vec::new();
    let kbytes = if let Xform::Stride(k) = best { k } else { 0 };
    if let Some(c) = constant_tail(&best_r, seed) {
        // EXACT: the stream regenerates from its seeds under `best`. Store seeds + the constant.
        out.push(MODE_EXACT);
        out.push(best.tag());
        put_uvarint(&mut out, u64::from(kbytes));
        put_uvarint(&mut out, n as u64);
        out.extend_from_slice(&best_r[..seed]);
        out.push(c);
    } else {
        // FLOOR: the coordinate flattened it as far as a floor can; cm codes the residual U.
        out.push(MODE_FLOOR);
        out.push(best.tag());
        put_uvarint(&mut out, u64::from(kbytes));
        out.extend_from_slice(&crate::codec::cm::compress(crate::codec::DEFAULT_ORDER, &best_r));
    }
    out
}

/// Inverse of [`compress`].
#[must_use]
pub fn decompress(bytes: &[u8]) -> Vec<u8> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let mode = bytes[0];
    let tag = bytes[1];
    let mut pos = 2usize;
    let k = get_uvarint(bytes, &mut pos) as u32;
    let x = match tag {
        1 => Xform::Delta1,
        2 => Xform::Delta2,
        3 => Xform::Xor1,
        4 => Xform::Stride(k),
        _ => Xform::Id,
    };
    if mode == MODE_EXACT {
        let n = get_uvarint(bytes, &mut pos) as usize;
        let seed = x.seed_len().min(n);
        let mut r = Vec::with_capacity(n);
        r.extend_from_slice(&bytes[pos..pos + seed]);
        pos += seed;
        let c = bytes[pos];
        r.resize(n, c); // the constant tail
        x.inverse(&r)
    } else {
        let r = crate::codec::cm::decompress(&bytes[pos..]);
        x.inverse(&r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readout_roundtrip_and_collapse() {
        // generator streams collapse; genuine residual round-trips through the floor+cm path.
        let ramp: Vec<u8> = (0..50_000u32).map(|i| (i.wrapping_mul(7)) as u8).collect(); // delta1 const
        let periodic: Vec<u8> = (0..50_000usize).map(|i| b"ABCDEFGH"[i % 8]).collect(); // stride-8 zero
        let prose = b"the meek shall inherit the earth. ".repeat(1500);
        let noise: Vec<u8> = (0..40_000u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect();
        for c in [&ramp, &periodic, &prose, &noise, &vec![], &vec![9u8; 3]] {
            assert_eq!(&decompress(&compress(c)), c, "readout round-trip, len {}", c.len());
        }
        // the ramp and the periodic stream must COLLAPSE (MODE_EXACT) — the readout found the coordinate.
        assert_eq!(compress(&ramp)[0], MODE_EXACT, "ramp should collapse under delta1");
        assert_eq!(compress(&periodic)[0], MODE_EXACT, "periodic should collapse under stride-8");
        assert!(compress(&ramp).len() < 32, "ramp collapses to O(1): {} bytes", compress(&ramp).len());
    }
}
