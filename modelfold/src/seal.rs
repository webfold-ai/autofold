//! `Seal` — activation-aware weight quantization: the proven core of `spinor-ttl seal.py`.
//!
//! The forward error a quantized weight actually causes is not `‖W−Wq‖²` but the *function
//! distortion* `‖X(W−Wq)‖² = Σ_j τ_j r_j²`, where `τ_j` is the energy of input channel `j` (the
//! DUAL of the weight, read from a calibration forward). Proven (sanguine `Numerics.lean §N5`:
//! `output_error_is_function_distortion`, `aware_scale_is_the_chart`, `weight_only_is_dual_blind`):
//! the per-channel scale `s_j = √τ_j` is the exact change of chart that turns the distortion into a
//! plain residual — so minimizing MSE in the scaled chart minimizes the true forward error, and
//! `α = ½` is forced, not tuned. A weight-only floor cannot read `τ` (W carries no information
//! about X), which is why it loses to NF4. Measured (Qwen2.5-0.5B): seal 4.27 vs NF4 4.30 bits/token
//! at fewer bits/weight.
//!
//! This module ports the proven core — `aware_scale` + the importance-weighted affine block fit
//! (`fit_blocks`) — producing the (code, d, m) chart the GPU gemv already consumes
//! ([`crate::simt::Carrier`]). The further refinements in `seal.py` (the Hadamard rotor, the
//! water-fill bit dials, recursive scale quantization) are follow-ons, not yet ported.
//!
//! **Quantization is one face of the `.seed` collapse `x = B/U`** (`theory/SEED_SPEC.md`: one
//! primitive, three faces). The affine chart `w ≈ d·q + m` is the Being floor `B`; the *lossy*
//! face drops the residual to that bounded floor (the codes `q`) — an *executable* layout the GPU
//! reads directly. The *lossless* face keeps the exact residual and entropy-codes it (that is
//! [`hashtrinity::codec`], the compressing `.seed` used by [`crate::CountLM::save`]). Same collapse; the
//! residual-treatment knob picks quantize-to-run vs compress-to-store.
//!
//! ```
//! use modelfold::seal::{Seal, aware_scale, function_distortion};
//! # let (m, k) = (8usize, 32usize);
//! # let w: Vec<f32> = (0..m*k).map(|i| ((i*7 % 13) as f32 - 6.0) * 0.1).collect();
//! # let act: Vec<f32> = (0..k).map(|j| 1.0 + (j % 4) as f32).collect();
//! let seal = Seal::new(4, 32);            // 4-bit codes, block 32 along the contraction dim
//! let wq = seal.quantize(&w, m, k, Some(&act)); // activation-aware dequantized weights
//! ```

/// The function-aware per-input-channel scale: `s_j = (mean_t |X[t,j]|)^α`, unit-mean normalized
/// (`α = ½` forced). `act` is the per-channel mean-abs activation from a calibration forward.
pub fn aware_scale(act: &[f32], alpha: f32) -> Vec<f32> {
    let s: Vec<f32> = act.iter().map(|&a| a.max(1e-6).powf(alpha)).collect();
    let mean = s.iter().sum::<f32>() / s.len().max(1) as f32;
    s.iter().map(|&v| v / mean.max(1e-30)).collect()
}

/// The relative function distortion `‖X(W−Wq)‖² / ‖XW‖²` — the error the forward actually feels.
/// `x` is `t×k` row-major (t tokens), `w`/`wq` are `m×k` row-major.
pub fn function_distortion(x: &[f32], w: &[f32], wq: &[f32], t: usize, m: usize, k: usize) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for ti in 0..t {
        for r in 0..m {
            let (mut yb, mut yq) = (0f64, 0f64);
            for j in 0..k {
                let xv = x[ti * k + j] as f64;
                yb += xv * w[r * k + j] as f64;
                yq += xv * wq[r * k + j] as f64;
            }
            num += (yb - yq) * (yb - yq);
            den += yb * yb;
        }
    }
    num / den.max(1e-30)
}

/// f32 → nearest f16 (IEEE 754 half, round-to-nearest-even) — the block scale's STORAGE width.
/// The scale is itself quantized (task: recursive scale quant): an f16 scale has 11 mantissa bits,
/// a relative grid ≤ 2⁻¹¹ ≈ 0.05% — two orders under the s/2 code error it multiplies, so the
/// floor's error bound is unmoved while the store drops 2 bytes/block. Exhaustively tested
/// (`f16_exhaustive_roundtrip`: all 63488 non-NaN halves survive both directions bit-exactly).
fn f16_bits(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xFF) as i32;
    let m = x & 0x007F_FFFF;
    if e == 255 {
        return sign | 0x7C00 | u16::from(m != 0); // inf / NaN (payload collapsed)
    }
    let he = e - 112; // half exponent (bias 15 vs 127)
    if he >= 31 {
        return sign | 0x7C00; // overflow → inf
    }
    if he <= 0 {
        // subnormal half: value·2²⁴ ≤ 1024 here; round-ties-even in the integer grid.
        // (A carry to exactly 1024 = 0x0400 is the smallest NORMAL half — correct by encoding.)
        let r = (f32::from_bits(x & 0x7FFF_FFFF) * 16_777_216.0).round_ties_even() as u32;
        return sign | r as u16;
    }
    let half = ((he as u32) << 10) | (m >> 13);
    let rem = m & 0x1FFF;
    // round to nearest even; a mantissa carry correctly bumps the exponent (and may reach inf)
    sign | (half + u32::from(rem > 0x1000 || (rem == 0x1000 && half & 1 == 1))) as u16
}

/// The inverse of [`f16_bits`] — exact (every half is an f32).
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = (h >> 10) & 0x1F;
    let m = u32::from(h & 0x3FF);
    match (e, m) {
        (0, 0) => f32::from_bits(sign),
        (0, _) => {
            let v = m as f32 * 5.960_464_5e-8; // m·2⁻²⁴, exact
            if sign != 0 { -v } else { v }
        }
        (0x1F, 0) => f32::from_bits(sign | 0x7F80_0000),
        (0x1F, _) => f32::from_bits(sign | 0x7FC0_0000),
        _ => f32::from_bits(sign | ((u32::from(e) + 112) << 23) | (m << 13)),
    }
}

/// Round an f32 through the f16 grid — what a stored scale reads back as.
#[inline]
fn f16_round(v: f32) -> f32 {
    f16_to_f32(f16_bits(v))
}

/// The importance-weighted affine fit of one block `vals` to `w ≈ d·q + m`, codes in `0..=nmax`.
/// Weight `wt_i = rms(vals) + |vals_i|` (emphasize the large magnitudes); a 5-candidate offset grid
/// over the round baseline, weighted least-squares for `(d, m)` per candidate, best by weighted
/// error. Port of `fit_blocks` (one block). Returns `(d, m, codes)`.
fn fit_block(vals: &[f32], nmax: u32) -> (f32, f32, Vec<u32>) {
    const FIT_CAND: usize = 5;
    let n = vals.len();
    let mn = vals.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
    let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let rng = (mx - mn).max(1e-30);
    let avx = (vals.iter().map(|&v| v * v).sum::<f32>() / n as f32).sqrt();
    let wt: Vec<f32> = vals.iter().map(|&v| avx + v.abs()).collect();
    let sw: f32 = wt.iter().sum();
    let sx: f32 = wt.iter().zip(vals).map(|(&w, &v)| w * v).sum();
    let codes = |isc: f32| -> Vec<u32> {
        vals.iter().map(|&v| (isc * (v - mn)).round().clamp(0.0, nmax as f32) as u32).collect()
    };
    let werr = |d: f32, m: f32, q: &[u32]| -> f32 {
        wt.iter().zip(q).zip(vals).map(|((&w, &qq), &v)| { let e = d * qq as f32 + m - v; w * e * e }).sum()
    };
    let (mut d_b, mut m_b) = (rng / nmax as f32, mn);
    let mut q_b = codes(nmax as f32 / rng);
    let mut e_b = werr(d_b, m_b, &q_b);
    for i in 0..FIT_CAND {
        let delta = -0.9 + 1.8 / (FIT_CAND - 1) as f32 * i as f32;
        let q = codes((delta + nmax as f32) / rng);
        let sl: f32 = wt.iter().zip(&q).map(|(&w, &qq)| w * qq as f32).sum();
        let sl2: f32 = wt.iter().zip(&q).map(|(&w, &qq)| w * (qq * qq) as f32).sum();
        let sxl: f32 = wt.iter().zip(&q).zip(vals).map(|((&w, &qq), &v)| w * qq as f32 * v).sum();
        let dd = sw * sl2 - sl * sl;
        if dd <= 0.0 {
            continue;
        }
        let ts0 = (sw * sxl - sx * sl) / dd.max(1e-30);
        let tm0 = (sl2 * sx - sl * sxl) / dd.max(1e-30);
        // constrain min ≤ 0 (the `loadSeed` law stores the min negative); if the free fit pushes it
        // positive, pin m=0 and refit d = sxl/sl2.
        let (ts, tm) = if tm0 > 0.0 {
            (if sl2 > 0.0 { sxl / sl2.max(1e-30) } else { ts0 }, 0.0)
        } else {
            (ts0, tm0)
        };
        let e = werr(ts, tm, &q);
        if e < e_b {
            d_b = ts;
            m_b = tm;
            e_b = e;
            q_b = q;
        }
    }
    if mx <= mn {
        return (0.0, f16_round(-mn), vec![0u32; n]); // dead block
    }
    // the scales live on the f16 grid (their storage width) — quantize and the packed store
    // share ONE floor, so `unpack ∘ pack ≡ quantize` stays bit-exact
    (f16_round(d_b), f16_round(m_b), q_b)
}

/// The activation-aware block quantizer.
pub struct Seal {
    /// Code width in bits (e.g. 4 → codes in 0..=15).
    pub bits: u32,
    /// Block length along the contraction dim `k` (e.g. 32, matching the GPU chart).
    pub blk: usize,
}

impl Seal {
    /// A new seal at `bits`-bit codes and `blk`-length blocks.
    pub fn new(bits: u32, blk: usize) -> Self {
        assert!((1..=8).contains(&bits) && blk > 0);
        Seal { bits, blk }
    }

    /// Quantize `w` (m rows × k cols, row-major) and return the dequantized `W'` (same shape).
    /// With `act` (per-input-channel mean-abs, length k), the weights are scaled by `√τ` before the
    /// fit and un-scaled after — the activation-aware chart. Blocks run along `k`; `k % blk == 0`.
    pub fn quantize(&self, w: &[f32], m: usize, k: usize, act: Option<&[f32]>) -> Vec<f32> {
        assert_eq!(k % self.blk, 0, "k must divide the block length");
        let nmax = (1u32 << self.bits) - 1;
        let s = act.map(|a| aware_scale(a, 0.5));
        let mut wq = vec![0f32; m * k];
        let mut block = vec![0f32; self.blk];
        for r in 0..m {
            for b in 0..(k / self.blk) {
                for (i, bi) in block.iter_mut().enumerate() {
                    let j = b * self.blk + i;
                    *bi = w[r * k + j] * s.as_ref().map_or(1.0, |s| s[j]);
                }
                let (d, mm, q) = fit_block(&block, nmax);
                for (i, &qq) in q.iter().enumerate() {
                    let j = b * self.blk + i;
                    let dq = d * qq as f32 + mm; // dequantized (scaled) weight
                    wq[r * k + j] = dq / s.as_ref().map_or(1.0, |s| s[j]); // un-scale
                }
            }
        }
        wq
    }
}

// ── the seal's `.seed` — SEED_SPEC §5.1 realized: entropy-code the streams GGUF stores raw ──
// The seal's fit is `(codes, d, m)` per block plus the aware chart `s`; GGUF's treaty stores the
// codes raw (bit-packed) for mmap-dequant and pays the full 4.5–5.0 bits/weight. The `.seed` face
// keeps the SAME fit losslessly and routes each stream through the seq coder (`hashtrinity::codec::lz`,
// the router picks each stream's own generator): the codes stream is peaked (the fit centers mass),
// the d/m planes are f32-lane-shaped — both below their raw width. This is the "entropy coder on
// the index/residue stream" SEED_SPEC names as the one addition that turns competitive into ahead;
// the store is the LOSSLESS face of the collapse (the quantize was the lossy step — the knob in the
// module doc above).

/// One packed seal: `HTSEAL1 | bits | blk | m | k | hasS | 4×[len | seq-frame]` (codes, d, m, s).
#[cfg(feature = "codec")]
impl Seal {
    /// Quantize and PACK: the `.seed` store of the seal — the exact `(codes, d, m, s)` fit,
    /// each stream entropy-coded by the routed seq face. `unpack` reproduces [`Seal::quantize`]'s
    /// output bit-exactly (same arithmetic, same order).
    pub fn pack(&self, w: &[f32], m: usize, k: usize, act: Option<&[f32]>) -> Vec<u8> {
        assert_eq!(k % self.blk, 0, "k must divide the block length");
        let nmax = (1u32 << self.bits) - 1;
        let s = act.map(|a| aware_scale(a, 0.5));
        let nblocks = m * (k / self.blk);
        let mut codes = Vec::with_capacity(m * k);
        let mut ds = Vec::with_capacity(nblocks * 4);
        let mut ms = Vec::with_capacity(nblocks * 4);
        let mut block = vec![0f32; self.blk];
        for r in 0..m {
            for b in 0..(k / self.blk) {
                for (i, bi) in block.iter_mut().enumerate() {
                    let j = b * self.blk + i;
                    *bi = w[r * k + j] * s.as_ref().map_or(1.0, |sv| sv[j]);
                }
                let (d, mm, q) = fit_block(&block, nmax);
                ds.extend_from_slice(&f16_bits(d).to_le_bytes()); // scales live on the f16 grid
                ms.extend_from_slice(&f16_bits(mm).to_le_bytes());
                codes.extend(q.iter().map(|&qq| qq as u8));
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"HTSEAL1");
        out.push(self.bits as u8);
        out.extend_from_slice(&(self.blk as u32).to_le_bytes());
        out.extend_from_slice(&(m as u64).to_le_bytes());
        out.extend_from_slice(&(k as u64).to_le_bytes());
        out.push(u8::from(s.is_some()));
        let sbytes: Vec<u8> =
            s.map_or_else(Vec::new, |sv| sv.iter().flat_map(|v| v.to_le_bytes()).collect());
        for stream in [&codes, &ds, &ms, &sbytes] {
            let z = hashtrinity::codec::lz::compress(stream);
            out.extend_from_slice(&(z.len() as u64).to_le_bytes());
            out.extend_from_slice(&z);
        }
        out
    }

    /// Unpack a [`Seal::pack`] store to the dequantized weights — bit-identical to what
    /// [`Seal::quantize`] returned for the same inputs.
    pub fn unpack(bytes: &[u8]) -> (Vec<f32>, usize, usize) {
        assert_eq!(&bytes[..7], b"HTSEAL1", "bad magic (not a HTSEAL1 .seed)");
        let blk = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let m = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
        let k = u64::from_le_bytes(bytes[20..28].try_into().unwrap()) as usize;
        let has_s = bytes[28] != 0;
        let mut p = 29usize;
        let mut streams: [Vec<u8>; 4] = Default::default();
        for st in &mut streams {
            let zl = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap()) as usize;
            p += 8;
            *st = hashtrinity::codec::lz::decompress(&bytes[p..p + zl]);
            p += zl;
        }
        let [codes, ds, ms, sbytes] = streams;
        let f16s = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect()
        };
        let (ds, ms) = (f16s(&ds), f16s(&ms));
        let s = has_s.then(|| {
            sbytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()
        });
        let mut wq = vec![0f32; m * k];
        for r in 0..m {
            for b in 0..(k / blk) {
                let bi = r * (k / blk) + b;
                let (d, mm) = (ds[bi], ms[bi]);
                for i in 0..blk {
                    let j = b * blk + i;
                    let dq = d * f32::from(codes[bi * blk + i]) + mm;
                    wq[r * k + j] = dq / s.as_ref().map_or(1.0, |sv| sv[j]);
                }
            }
        }
        (wq, m, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Activation-aware quantization causes strictly less forward error than a weight-only
    /// (activation-blind) fit, when the input channels have unequal energy — the whole thesis.
    #[test]
    fn aware_beats_blind() {
        let (t, m, k) = (64usize, 16usize, 64usize);
        // deterministic pseudo-random W and X; give X strongly unequal per-channel energy.
        let mut s = 0x1234_5678u64;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / 16_777_216.0 - 0.5
        };
        let w: Vec<f32> = (0..m * k).map(|_| rng()).collect();
        let chan_gain: Vec<f32> = (0..k).map(|j| if j % 4 == 0 { 8.0 } else { 0.2 }).collect();
        let x: Vec<f32> = (0..t * k).map(|i| rng() * chan_gain[i % k]).collect();
        // the per-channel mean-abs activation (the dual τ, from the "calibration" X)
        let act: Vec<f32> = (0..k)
            .map(|j| (0..t).map(|ti| x[ti * k + j].abs()).sum::<f32>() / t as f32)
            .collect();

        let seal = Seal::new(4, 32);
        let blind = seal.quantize(&w, m, k, None);
        let aware = seal.quantize(&w, m, k, Some(&act));
        let d_blind = function_distortion(&x, &w, &blind, t, m, k);
        let d_aware = function_distortion(&x, &w, &aware, t, m, k);
        assert!(d_aware < d_blind, "aware {d_aware:.3e} must beat blind {d_blind:.3e}");
    }

    /// Every non-NaN half survives f32 and back bit-exactly, and the f32→f16 rounding is
    /// idempotent — the hand-rolled conversion pair is exhaustively correct.
    #[test]
    fn f16_exhaustive_roundtrip() {
        for h in 0..=u16::MAX {
            if (h >> 10) & 0x1F == 0x1F && h & 0x3FF != 0 {
                continue; // NaN payloads collapse by design
            }
            let v = f16_to_f32(h);
            assert_eq!(f16_bits(v), h, "half {h:#06x} did not survive");
        }
    }

    /// The `.seed` store is a LOSSLESS store of the lossy floor: `unpack(pack(w))` is bit-identical
    /// to `quantize(w)` — same fit, same arithmetic, through the entropy-coded streams and back.
    #[cfg(feature = "codec")]
    #[test]
    fn pack_roundtrip_is_quantize() {
        let (m, k) = (24usize, 128usize);
        let mut s = 0xBEEF_CAFEu64;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / 16_777_216.0 - 0.5
        };
        let w: Vec<f32> = (0..m * k).map(|_| rng()).collect();
        let act: Vec<f32> = (0..k).map(|j| 0.1 + (j % 5) as f32).collect();
        for (bits, a) in [(4u32, None), (8u32, Some(&act))] {
            let seal = Seal::new(bits, 32);
            let wq = seal.quantize(&w, m, k, a.map(|v| &v[..]));
            let packed = seal.pack(&w, m, k, a.map(|v| &v[..]));
            let (back, m2, k2) = Seal::unpack(&packed);
            assert_eq!((m2, k2), (m, k));
            assert!(wq.iter().zip(&back).all(|(a, b)| a.to_bits() == b.to_bits()),
                "unpack must reproduce quantize bit-exactly (bits {bits})");
        }
    }
}
