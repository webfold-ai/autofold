//! The generator stage — the `Kfam` basis above {copy} (`GeneratorBasis`, sanguine 4cb93bd).
//!
//! An LZ codec is `Kfam` over the copy generators alone; `basis_growth_strictly_wins` proves that
//! basis floors an unbounded distance above K on affine-shaped streams (the ramp: every copy lag
//! leaves the WHOLE stream as residual, one affine coordinate leaves none). This module is the
//! first coordinate past copy: the byte-lane subtraction delta at lag `k` — `r[i] = x[i] − x[i−k]`
//! (mod 256). Lane-structured data (f32 tensors at k=4, stereo PCM at k=4/8, counters) collapses
//! toward its residual entropy; the residual stream feeds the ordinary faces, whose copy basis
//! then works ON TOP of the new coordinate. Choice of `k` is the `Kfam` min, computed on a
//! sample by MEASURED coded size — never a dial.
//!
//! `Kfam_cons_le` proves composing coordinates is free ALGEBRAICALLY (lossless, never worse than
//! the shorter basis). It is NOT free INFORMATIONALLY: the generator stage and the copy face
//! compete for the same redundancy. Measured (2026-07-11, `_genprobe`): stacking `delta1` on
//! `planes4` cuts audio's order-0 entropy but WORSENS coded size — delta whitens the symbols and
//! shatters the matches the copy face was harvesting (the byte-BPE lesson). The router applies
//! ONE gated coordinate; a second pays only where the confirm gate (coded, not order-0) still
//! shrinks — audio +0.8% via a gated 2nd pass, weights/prose/code decline it. Never stack on the
//! order-0 metric alone: it lies for a codec with a copy face.

/// Forward: `r[i] = x[i] − x[i−k]` (wrapping); the first `k` bytes are the seed, kept verbatim.
/// `k = 0` is the identity (the empty transform — `Kfam`'s raw arm).
#[must_use]
pub fn delta_encode(data: &[u8], k: usize) -> Vec<u8> {
    if k == 0 || data.len() <= k {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&data[..k]);
    for i in k..data.len() {
        out.push(data[i].wrapping_sub(data[i - k]));
    }
    out
}

/// Inverse: the lag-`k` prefix sum per lane — the REGROW (each value is generator-predicted from
/// `k` back plus its residual; `genDecode` in silicon).
#[must_use]
pub fn delta_decode(res: &[u8], k: usize) -> Vec<u8> {
    if k == 0 || res.len() <= k {
        return res.to_vec();
    }
    let mut out = Vec::with_capacity(res.len());
    out.extend_from_slice(&res[..k]);
    for i in k..res.len() {
        let v = out[i - k].wrapping_add(res[i]);
        out.push(v);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn haar_roundtrip() {
        let mut st = 0xFACE_FEEDu64;
        for n in [0usize, 1, 2, 5, 9, 100_003] {
            let data: Vec<u8> = (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    st as u8
                })
                .collect();
            for k in [0usize, 1, 2, 4, 8] {
                assert_eq!(haar_decode(&haar_encode(&data, k), k), data, "n {n} lag {k}");
            }
        }
        // the monad witness: a constant lane decorrelates to (x, 0) pairs — the d channel
        // lands on the cone (haar_decorrelates's byte reading)
        let smooth = vec![100u8; 1000];
        let t = haar_encode(&smooth, 1);
        assert!(t.iter().skip(1).step_by(2).all(|&d| d == 0), "smooth d-channel must be zero");
    }

    #[test]
    fn planes_roundtrip() {
        let mut s = 0xABCD_EF01_2345_6789u64;
        for n in [0usize, 1, 5, 8, 9, 100_003] {
            let data: Vec<u8> = (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s as u8
                })
                .collect();
            for k in [0usize, 1, 2, 3, 4, 8] {
                assert_eq!(planes_decode(&planes_encode(&data, k), k), data, "n {n} stride {k}");
            }
        }
    }

    #[test]
    fn delta_roundtrip() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let data: Vec<u8> = (0..100_000)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            })
            .collect();
        for k in [0usize, 1, 2, 3, 4, 8, 16] {
            assert_eq!(delta_decode(&delta_encode(&data, k), k), data, "lag {k}");
        }
        // the ramp witness: an LE u32 counter's lag-4 residual is almost all zeros + carries
        let ramp: Vec<u8> = (0..50_000u32).flat_map(|i| i.to_le_bytes()).collect();
        let r = delta_encode(&ramp, 4);
        let zeros = r.iter().filter(|&&b| b == 0).count();
        assert!(zeros * 10 > r.len() * 7, "ramp lag-4 residual should be mostly zeros");
        assert_eq!(delta_decode(&r, 4), ramp);
    }
}

/// The byte-exact Being rotor at lag `k` — the LIFTING realization of `BeingCellTransform`'s
/// haar (`lift_lossless`, sanguine e0aaedc): the rotation as two shears, each invertible over
/// ℤ/256 for any half-map. Within each stride-`k` lane, consecutive pairs `(x, y)` become
/// `(s, d)` with `d = y − x` (mod 256) and `s = x + (d as i8 >> 1)` — the signed half, so `s`
/// approximates the pair's average exactly where the data is smooth (the monad point, where
/// the quarter-turn decorrelates maximally: `haar_decorrelates`, `MonadMixing`). Odd lane
/// tails pass through.
///
/// NOT a router arm (removed 2026-07-11 after briefly landing as one): the KLT probe measured
/// θ* = 45°±1° wherever byte-pair correlation exists — stationary streams never leave the
/// monad, and at the byte grain delta dominates the level-1 lift (the s-channel is a midpoint
/// at full amplitude). On every bench corpus the router's gate rejected it; an arm that cannot
/// fire is inventory, not capability. The primitive stays (licensed by
/// `BeingCellTransform.lift_lossless`, roundtrip-tested) for the data classes whose geometry
/// is variance-asymmetric — 2D/multichannel — where the rotor family genuinely pays.
#[must_use]
pub fn haar_encode(data: &[u8], k: usize) -> Vec<u8> {
    if k == 0 {
        return data.to_vec();
    }
    let mut out = data.to_vec();
    let n = data.len();
    for lane in 0..k {
        let mut i = lane;
        while i + k < n {
            let (x, y) = (data[i], data[i + k]);
            let d = y.wrapping_sub(x);
            out[i] = x.wrapping_add(((d as i8) >> 1) as u8);
            out[i + k] = d;
            i += 2 * k;
        }
    }
    out
}

/// Inverse of [`haar_encode`] — un-shear, then un-difference (`unlift`).
#[must_use]
pub fn haar_decode(t: &[u8], k: usize) -> Vec<u8> {
    if k == 0 {
        return t.to_vec();
    }
    let mut out = t.to_vec();
    let n = t.len();
    for lane in 0..k {
        let mut i = lane;
        while i + k < n {
            let (s, d) = (t[i], t[i + k]);
            let x = s.wrapping_sub(((d as i8) >> 1) as u8);
            out[i] = x;
            out[i + k] = d.wrapping_add(x);
            i += 2 * k;
        }
    }
    out
}

/// Byte-plane transpose at stride `s`: plane `p` = bytes at positions ≡ `p` (mod `s`),
/// planes concatenated — a pure PERMUTATION (`GeneratorBasis.planes4_lossless`: three
/// applications of the proven stride-2 bijection). Exposes per-lane structure the row-major
/// interleave hides: an f32 stream's exponent plane is skewed (H₀ ≈ 2.9 b/B) while its
/// mantissa planes are uniform — mixed, every coder sees only the 7.4 blend.
#[must_use]
pub fn planes_encode(data: &[u8], s: usize) -> Vec<u8> {
    if s <= 1 {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len());
    for p in 0..s {
        out.extend(data[p.min(data.len())..].iter().step_by(s));
    }
    out
}

/// Inverse of [`planes_encode`] — scatter the planes back to row-major.
#[must_use]
pub fn planes_decode(t: &[u8], s: usize) -> Vec<u8> {
    if s <= 1 {
        return t.to_vec();
    }
    let n = t.len();
    let mut out = vec![0u8; n];
    let mut idx = 0;
    for p in 0..s {
        let mut i = p;
        while i < n {
            out[i] = t[idx];
            idx += 1;
            i += s;
        }
    }
    out
}
