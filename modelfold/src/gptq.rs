//! GPTQ-ternary — error-feedback quantization of an *existing* model to balanced trits.
//!
//! A weight quantizer that minimizes `‖W − Ŵ‖²` minimizes the wrong thing: the model feels the
//! OUTPUT distortion `‖(W − Ŵ)Xᵀ‖²`. GPTQ compensates — quantize a column, then push its residual
//! onto the not-yet-quantized columns through the inverse Hessian `H⁻¹` (`H = XᵀX + damping`). It is
//! the closed-form training fold ([`crate::foldtrain`]) turned on quantization: this module reuses
//! [`crate::foldtrain::solve_spd`] to form `H⁻¹` (one jitter-guarded factorization, `Train.drag_posDef`)
//! rather than carry a second one.
//!
//! **Why ternary, and why post-hoc.** `levels = L` balanced trits give `maxlev = (3^L − 1)/2` codes
//! `c ∈ {−maxlev, …, +maxlev}`. `L = 3` (27 levels) covers the 4-bit dynamic range and lands within
//! ~1% of fp16 on real weights (`spinor-ttl/bench/ternary_descent.py`) — while quantizing a model
//! that already exists, which a from-scratch ternary basis (BitNet, Bonsai) structurally cannot do.
//! `L = 1` (a single trit, true 1.58-bit) is the ¼-transport multiply-free floor, but it is a
//! *training* property (`ternary_lossless_iff`) — only reachable from a ternary basis, not by
//! quantizing fp16 — so it is out of scope here.
//!
//! **Two consumptions of the one code set** (a library supports both):
//! - **Path A — the affine code chart.** [`Quant::codes`] + [`Quant::scale`] IS the `(code, d, m)`
//!   chart the DP4A carriers read (`w ≈ d·c`, the same shape as [`crate::seal`] / [`crate::simt::Carrier`]);
//!   the 27 levels ride a wide carrier and the dot is an integer multiply-accumulate.
//! - **Path B — the balanced-trit planes.** [`Quant::trit_planes`] splits each code
//!   `c = Σ_k tₖ·3ᵏ`, `tₖ ∈ {−1,0,+1}` (`TernaryDP4A.balanced_ternary_lossless`), into `L` planes. Each plane is
//!   a [`crate::simt::Carrier::Q2`] chart (`{0,1,2}` codes, `w = place·s·(q−1)`), so the dot is the
//!   multiply-free `Σ₊ − Σ₋` (`TernaryDP4A.ternary_dot_two_mask`) and the planes recombine by place value
//!   (`TernaryDP4A.dot_plane_sum`). Same numbers as Path A; the multiply-free win is realized on multiplier-poor /
//!   energy-bound substrates (`InstructionEnergy.transport_is_majority`) and the transport floor is
//!   `TernaryDP4A.ternary_transport_floor`.
//!
//! Port of `spinor-ttl/bench/ternary_descent.py::gptq_ternary`. The round-to-trit projection is exact
//! on trits (`TernaryDP4A.sgn_fixes_ternary`) and the dropped residual is bounded (`TernaryDP4A.residual_bound`).

use crate::foldtrain::solve_spd;

/// A GPTQ result: integer trit codes, per-row/per-group scales, and the dequantized golden.
/// `codes`/`scale` are Path A (the affine chart); [`Quant::trit_planes`] is Path B.
pub struct Quant {
    /// Balanced integer codes `c ∈ [−maxlev, maxlev]`, row-major `[out, n]`.
    pub codes: Vec<i8>,
    /// Per-row, per-group scale `s` (`w ≈ s·c`), row-major `[out, groups]`.
    pub scale: Vec<f32>,
    /// The dequantized weights `Ŵ = s·c`, row-major `[out, n]` — the CPU golden the kernel matches.
    pub wq: Vec<f32>,
    /// Output rows.
    pub out: usize,
    /// Contraction width (columns).
    pub n: usize,
    /// Group (block) length along `n` — the scale granularity, and the Q2 block for Path B.
    pub group: usize,
    /// Trits per weight (`L`).
    pub levels: u32,
}

impl Quant {
    /// The largest code magnitude, `(3^L − 1)/2`.
    #[must_use]
    pub fn maxlev(&self) -> i64 {
        (3i64.pow(self.levels) - 1) / 2
    }

    /// Number of groups (blocks) along `n`.
    #[must_use]
    pub fn groups(&self) -> usize {
        self.n.div_ceil(self.group)
    }
}

/// One balanced-ternary plane in the [`crate::simt::Carrier::Q2`] chart: `{0,1,2}` codes with
/// per-(row, group) `(d, m) = (place·s, −place·s)`, so `d·q + m = place·s·(q−1) = place·s·t`.
pub struct Q2Plane {
    /// Place value `3ᵏ` for plane `k` — how this plane's ternary dot recombines with the others.
    pub place: i64,
    /// Per-(row, group) scale `d = place·s`, row-major `[out, groups]`.
    pub d: Vec<f32>,
    /// Per-(row, group) offset `m = −place·s`, row-major `[out, groups]`.
    pub m: Vec<f32>,
    /// The `{0,1,2}` trit codes (`q = t + 1`), row-major `[out, n]`.
    pub code: Vec<u8>,
}

/// Quantize `w` (`[out, n]`, row-major) to `levels` balanced trits with GPTQ error-feedback over
/// the calibration Gram `gram` (`[n, n]`, `= XᵀX`). `group` is the scale/block granularity along `n`.
///
/// Reuses [`crate::foldtrain::solve_spd`] to form `H⁻¹` (single source of truth, jitter-guarded).
#[must_use]
pub fn gptq_ternary(w: &[f32], out: usize, n: usize, gram: &[f64], levels: u32, group: usize) -> Quant {
    assert_eq!(w.len(), out * n);
    assert_eq!(gram.len(), n * n);
    assert!(group > 0 && levels >= 1);
    let maxlev = ((3i64.pow(levels) - 1) / 2) as f64;
    let groups = n.div_ceil(group);
    let hi = feedback_hi(gram, n);

    let mut wk: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
    let mut codes = vec![0i8; out * n];
    let mut scale = vec![0f32; out * groups];
    let mut wq = vec![0f32; out * n];
    let mut g0 = 0;
    let mut gi = 0;
    while g0 < n {
        let g1 = (g0 + group).min(n);
        // per-row scale over this group of the CURRENT (error-fed) W — max-abs / maxlev.
        for o in 0..out {
            let mx = (g0..g1).map(|j| wk[o * n + j].abs()).fold(0.0f64, f64::max);
            let s = (mx / maxlev).max(1e-12);
            scale[o * groups + gi] = s as f32;
            for j in g0..g1 {
                let hijj = hi[j * n + j];
                let wv = wk[o * n + j];
                let c = (wv / s).round().clamp(-maxlev, maxlev);
                let qv = c * s;
                codes[o * n + j] = c as i8;
                wq[o * n + j] = qv as f32;
                // push the residual onto columns j.. through row j of U.
                let err = (wv - qv) / hijj;
                for k in j..n {
                    wk[o * n + k] -= err * hi[j * n + k];
                }
            }
        }
        g0 = g1;
        gi += 1;
    }
    Quant { codes, scale, wq, out, n, group, levels }
}

/// Naive round-to-trit — the same per-group scale, NO error-feedback. The baseline GPTQ beats;
/// the gap between this and [`gptq_ternary`] is exactly the error-feedback's worth.
#[must_use]
pub fn round_ternary(w: &[f32], out: usize, n: usize, levels: u32, group: usize) -> Quant {
    assert_eq!(w.len(), out * n);
    let maxlev = ((3i64.pow(levels) - 1) / 2) as f64;
    let groups = n.div_ceil(group);
    let mut codes = vec![0i8; out * n];
    let mut scale = vec![0f32; out * groups];
    let mut wq = vec![0f32; out * n];
    for o in 0..out {
        let mut g0 = 0;
        let mut gi = 0;
        while g0 < n {
            let g1 = (g0 + group).min(n);
            let mx = (g0..g1).map(|j| f64::from(w[o * n + j]).abs()).fold(0.0f64, f64::max);
            let s = (mx / maxlev).max(1e-12);
            scale[o * groups + gi] = s as f32;
            for j in g0..g1 {
                let c = (f64::from(w[o * n + j]) / s).round().clamp(-maxlev, maxlev);
                codes[o * n + j] = c as i8;
                wq[o * n + j] = (c * s) as f32;
            }
            g0 = g1;
            gi += 1;
        }
    }
    Quant { codes, scale, wq, out, n, group, levels }
}

impl Quant {
    /// Path B: split each code `c = Σ_k tₖ·3ᵏ` into `levels` balanced-ternary planes, each a Q2
    /// chart. Recombining the plane dots by place value reproduces the affine dot exactly
    /// (`TernaryDP4A.dot_plane_sum`, `TernaryDP4A.balanced_ternary_lossless`).
    #[must_use]
    pub fn trit_planes(&self) -> Vec<Q2Plane> {
        let groups = self.groups();
        let mut planes: Vec<Q2Plane> = (0..self.levels)
            .map(|k| Q2Plane {
                place: 3i64.pow(k),
                d: vec![0f32; self.out * groups],
                m: vec![0f32; self.out * groups],
                code: vec![0u8; self.out * self.n],
            })
            .collect();
        for (bg, plane) in planes.iter_mut().enumerate() {
            let place = plane.place as f32;
            for o in 0..self.out {
                for gi in 0..groups {
                    let s = self.scale[o * groups + gi] * place;
                    plane.d[o * groups + gi] = s; // d = place·s
                    plane.m[o * groups + gi] = -s; // m = −place·s  ⇒ d·q+m = place·s·(q−1)
                }
            }
            let _ = bg;
        }
        for o in 0..self.out {
            for j in 0..self.n {
                let trits = balanced_trits(i32::from(self.codes[o * self.n + j]), self.levels as usize);
                for (k, plane) in planes.iter_mut().enumerate() {
                    plane.code[o * self.n + j] = (trits[k] + 1) as u8; // t ∈ {−1,0,1} → q ∈ {0,1,2}
                }
            }
        }
        planes
    }

    /// Dequantize Path B: sum every plane's `place·s·(q−1)` — bit-parity target is [`Quant::wq`]
    /// (Path A), the two consumptions agree by construction.
    #[must_use]
    pub fn dequant_planes(&self, planes: &[Q2Plane]) -> Vec<f32> {
        let groups = self.groups();
        let mut w = vec![0f32; self.out * self.n];
        for plane in planes {
            for o in 0..self.out {
                for j in 0..self.n {
                    let gi = (j / self.group).min(groups - 1);
                    let d = plane.d[o * groups + gi];
                    let m = plane.m[o * groups + gi];
                    w[o * self.n + j] += d * f32::from(plane.code[o * self.n + j]) + m;
                }
            }
        }
        w
    }
}

/// Relative output distortion `tr[(W−Ŵ) G (W−Ŵ)ᵀ] / tr[W G Wᵀ]` — the τ-metric the forward feels.
#[must_use]
pub fn output_error(w: &[f32], wq: &[f32], out: usize, n: usize, gram: &[f64]) -> f64 {
    let quad = |a: &[f32]| -> f64 {
        let mut tot = 0.0f64;
        for o in 0..out {
            let row = &a[o * n..(o + 1) * n];
            for i in 0..n {
                let ri = f64::from(row[i]);
                if ri == 0.0 {
                    continue;
                }
                let mut s = 0.0f64;
                for j in 0..n {
                    s += gram[i * n + j] * f64::from(row[j]);
                }
                tot += ri * s;
            }
        }
        tot
    };
    let r: Vec<f32> = w.iter().zip(wq).map(|(a, b)| a - b).collect();
    quad(&r) / quad(w).max(1e-30)
}

/// The balanced-ternary digits of `c` (`c = Σ_k t[k]·3ᵏ`, each `t[k] ∈ {−1,0,+1}`), `l` digits.
/// Exact and unique for `|c| ≤ (3^l − 1)/2` (`TernaryDP4A.balanced_ternary_lossless`).
fn balanced_trits(mut c: i32, l: usize) -> Vec<i8> {
    let mut t = vec![0i8; l];
    for tk in t.iter_mut() {
        let mut r = c % 3;
        c /= 3;
        if r == 2 {
            r = -1;
            c += 1;
        } else if r == -2 {
            r = 1;
            c -= 1;
        }
        *tk = r as i8;
    }
    t
}

/// The error-feedback factor `U` (`Uᵀ U = H⁻¹`, upper-triangular `[n, n]`) from the calibration
/// Gram: `H = G + 0.01·mean(diag)·I` (damped, dead-column guarded), `H⁻¹` via the shared SPD solve
/// ([`crate::foldtrain::solve_spd`], one jitter-guarded factorization, `Train.drag_posDef`), then
/// its upper Cholesky. Row `j` of `U` drives the column-`j` error-feedback (`u[j,j]` = the
/// restricted-inverse pivot, `u[j, j..]` the spread onto the not-yet-quantized columns).
///
/// A prior version of this function tried to shortcut the dense `H⁻¹` entirely, claiming
/// `U = L⁻ᵀ` (`H = L·Lᵀ`) satisfies `Uᵀ·U = H⁻¹` directly. **That was wrong, verified numerically**
/// (`Mᵀ·M = H⁻¹` does hold for `M = L⁻¹`, but `M` is lower triangular, and the *specific*
/// upper-triangular factor GPTQ's column-by-column algorithm needs -- the one this function's own
/// name promises -- is a DIFFERENT matrix: a 2×2 hand check gave `[[0.612,-0.408],[0,0.577]]` for
/// the real `cholesky_upper(H⁻¹)` vs `[[0.5,-0.354],[0,0.707]]` for the shortcut's `L⁻ᵀ` -- not
/// equal). Running the shortcut measurably made quantization WORSE (relative deviation 1.94 vs the
/// naive scheme's 1.06, when calibration is supposed to reduce error below naive, not double it) --
/// caught by that regression, not by the math alone. Reverted to the original two-Cholesky route;
/// `solve_spd`'s own forward/backward substitution stays parallelized (`solve_spd` in
/// `foldtrain.rs`), which is a real, verified speedup with no algorithmic change.
fn feedback_hi(gram: &[f64], n: usize) -> Vec<f64> {
    let mean_diag: f64 = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / n as f64;
    let damp = 0.01 * mean_diag;
    let mut h = gram.to_vec();
    for i in 0..n {
        h[i * n + i] += damp;
        if h[i * n + i] == 0.0 {
            h[i * n + i] = 1.0; // a dead input channel ⇒ pin its pivot (no column to feed)
        }
    }
    let mut ident = vec![0.0f64; n * n];
    for i in 0..n {
        ident[i * n + i] = 1.0;
    }
    let hinv = solve_spd(&h, &ident, n, n);
    cholesky_upper(&hinv, n)
}

/// Upper Cholesky `U` (`Uᵀ U = a`, `U` upper-triangular row-major `[d, d]`) of symmetric PD `a`.
/// GPTQ-specific: [`crate::foldtrain::cholesky`] is the LOWER factor of `H`; the error-feedback
/// needs the UPPER factor of `H⁻¹` (column-elimination order), so this small factor stays local.
fn cholesky_upper(a: &[f64], d: usize) -> Vec<f64> {
    let mut u = vec![0.0f64; d * d];
    for j in 0..d {
        let mut s = a[j * d + j];
        for k in 0..j {
            s -= u[k * d + j] * u[k * d + j];
        }
        let ujj = s.max(1e-30).sqrt();
        u[j * d + j] = ujj;
        for i in (j + 1)..d {
            let mut s = a[j * d + i];
            for k in 0..j {
                s -= u[k * d + j] * u[k * d + i];
            }
            u[j * d + i] = s / ujj;
        }
    }
    u
}

/// The carrier's asymmetric affine chart — codes `q ∈ 0..=levels`, per-(row, group) `(d, lo)`,
/// dequant `w ≈ d·q + lo`. Exactly [`crate::simt::Carrier`]'s DP4A chart, but the codes carry
/// GPTQ error-feedback instead of a naive per-block min/max fit.
pub struct AffineChart {
    /// Codes `q ∈ 0..=levels`, row-major `[out, n]`.
    pub codes: Vec<u8>,
    /// Per-(row, group) step `d`, row-major `[out, groups]`.
    pub d: Vec<f32>,
    /// Per-(row, group) offset `lo`, row-major `[out, groups]`.
    pub lo: Vec<f32>,
    /// Dequantized `Ŵ = d·q + lo`, row-major `[out, n]` — the CPU golden the GPU chart matches.
    pub wq: Vec<f32>,
    /// Output rows / contraction width / group length / code ceiling.
    pub out: usize,
    pub n: usize,
    pub group: usize,
    pub levels: u32,
}

/// GPTQ error-feedback into the carrier's asymmetric affine chart (`w ≈ d·q + lo`, `q ∈ 0..=levels`),
/// over the calibration Gram `gram` (`[n, n]`). The per-group `(lo, d)` is a min/max fit of the
/// CURRENT (error-fed) block — the SAME chart the naive pack builds, but each column's residual is
/// pushed onto the remaining columns through `H⁻¹`, so the codes minimize the OUTPUT distortion.
///
/// `levels = carrier.qmask()` (Q8→255, Q4→15, Q2→3). Reuses [`feedback_hi`] (shared with
/// [`gptq_ternary`]). `TernaryDP4A.residual_bound` bounds the per-code drop.
#[must_use]
pub fn gptq_affine(w: &[f32], out: usize, n: usize, gram: &[f64], levels: u32, group: usize) -> AffineChart {
    assert_eq!(w.len(), out * n);
    assert_eq!(gram.len(), n * n);
    assert!(group > 0 && levels >= 1);
    let lvl = f64::from(levels);
    let groups = n.div_ceil(group);
    let hi = feedback_hi(gram, n);

    let mut wk: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
    let mut codes = vec![0u8; out * n];
    let mut ds = vec![0f32; out * groups];
    let mut los = vec![0f32; out * groups];
    let mut wq = vec![0f32; out * n];
    let mut g0 = 0;
    let mut gi = 0;
    while g0 < n {
        let g1 = (g0 + group).min(n);
        for o in 0..out {
            // (lo, d) = asymmetric fit of THIS block of the current (error-fed) row.
            let lo = (g0..g1).map(|j| wk[o * n + j]).fold(f64::INFINITY, f64::min);
            let hg = (g0..g1).map(|j| wk[o * n + j]).fold(f64::NEG_INFINITY, f64::max);
            let d = if hg > lo { (hg - lo) / lvl } else { 1.0 };
            ds[o * groups + gi] = d as f32;
            los[o * groups + gi] = lo as f32;
            for j in g0..g1 {
                let hijj = hi[j * n + j];
                let wv = wk[o * n + j];
                let q = ((wv - lo) / d).round().clamp(0.0, lvl);
                let qv = d * q + lo;
                codes[o * n + j] = q as u8;
                wq[o * n + j] = qv as f32;
                let err = (wv - qv) / hijj;
                for k in j..n {
                    wk[o * n + k] -= err * hi[j * n + k];
                }
            }
        }
        g0 = g1;
        gi += 1;
    }
    AffineChart { codes, d: ds, lo: los, wq, out, n, group, levels }
}

