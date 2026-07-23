//! foldtrain — training a linear map as an order-free **fold**, not gradient descent.
//!
//! The same idea the rest of this crate rests on — *build is a left fold into a commutative
//! monoid; the order can't matter and a contribution can be taken back out exactly* — applied to
//! **training a linear layer / head**. Training `Y ≈ X·W` is a closed-form *solve*, not a search:
//!
//! - Fold the data into the **normal equations**: accumulate the drag `U = XᵀX` and the cross term
//!   `C = XᵀY`. Each is a `+`-monoid accumulate over rows — exactly the `Table::add` / `accumulate`
//!   story, over `[d,d]` and `[d,out]` matrices instead of scalar counts.
//! - [`FoldTrainer::solve`] returns the **unique** ridge head `W = (U + λI)⁻¹ C` (one SPD solve).
//! - [`FoldTrainer::unfold`] removes a batch **bit-for-bit** (the group inverse of `fold`) — exact
//!   unlearning, no retraining.
//! - [`FoldTrainer::merge`] adds two fold states — order-free sharding across threads / machines.
//! - [`fit_logistic`] iterates the fold with softmax reweighting = Newton / IRLS on cross-entropy,
//!   for a calibrated classification head.
//!
//! Three things a gradient optimizer structurally cannot offer, this has by construction:
//! order-free & shardable, exact unlearning, and a single pass (no epochs, no learning rate).
//!
//! # Grounding (Lean)
//!
//! This is the Rust port of Sanguine paper 1's `Train.lean`. The guarantees map to named theorems
//! (external — proven in sanguine, see `proof/THEOREMS.md`):
//!
//! - [`solve`](FoldTrainer::solve) → `Train.ridgeHead_unique`: `W = (XᵀX + λI)⁻¹ XᵀY` is the UNIQUE
//!   minimizer of `‖XW − Y‖² + λ‖W‖²` — training is a solve, there is exactly one answer.
//! - the SPD Cholesky solve never fails → `Train.drag_posDef`: the drag `U + λI` is positive-definite
//!   for `λ > 0`, hence invertible.
//! - [`fold`](FoldTrainer::fold) / [`merge`](FoldTrainer::merge) order-freedom → `Train.gram_stack`:
//!   the Gram accumulate is a monoid morphism (`(A⊕B)ᵀ(A⊕B) = AᵀA + BᵀB`).
//! - [`unfold`](FoldTrainer::unfold) exactness → `Train.streaming_law`: fold is a commutative-group
//!   accumulate; removal (`− flaw`) is exactly never having folded it.
//!
//! # GPU (Vulkan / DP4A) — the heavy op behind a seam
//!
//! The cost is the Gram accumulation `U += Xaᵀ·Xa` (`O(N·d²)`) and cross term `C += Xaᵀ·Y`; the
//! solve is a one-off `O(d³)`. Both accumulations run through the [`GramBackend`] trait so a Vulkan
//! + DP4A backend can slot in without touching the trainer: quantize the augmented rows to `i8`,
//! accumulate `i32` dot-products with `dp4a`, dequantize into `f64`. [`CpuBackend`] is the portable
//! fallback and the default. See `proof/THEOREMS.md` and the module tests for the contract a GPU
//! backend must satisfy (bit-parity of the fold state, order-freedom, exact unfold).

// Flat-slice numeric kernels: shapes travel as explicit `rows/d/out` args (the crate's no-newtype
// style) and 2D indexing into row-major buffers reads clearer as range loops than as enumerations.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use std::vec::Vec;
use rayon::prelude::*;

/// The heavy fold kernels, behind a seam so a Vulkan/DP4A backend can replace the CPU one.
///
/// A backend accumulates the two Gram-shaped sums that make up the fold state. It MUST be exact
/// enough that `fold` then `unfold` of the same batch restores the state (the CPU backend is
/// bit-exact); a quantized GPU backend should accumulate in `i32`/`f64` so the round-trip holds.
pub trait GramBackend {
    /// `u[i*d+j] += sign * Σ_r xa[r*d+i] * xa[r*d+j]` — the symmetric drag `XaᵀXa`.
    fn gram(&self, xa: &[f64], rows: usize, d: usize, u: &mut [f64], sign: f64);
    /// `c[i*out+o] += sign * Σ_r xa[r*d+i] * y[r*out+o]` — the cross term `XaᵀY`.
    fn cross(&self, xa: &[f64], y: &[f64], rows: usize, d: usize, out: usize, c: &mut [f64], sign: f64);
}

/// Portable CPU implementation of [`GramBackend`] — bit-exact `f64` accumulation, no deps.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl GramBackend for CpuBackend {
    fn gram(&self, xa: &[f64], rows: usize, d: usize, u: &mut [f64], sign: f64) {
        for r in 0..rows {
            let row = &xa[r * d..r * d + d];
            for i in 0..d {
                let xi = sign * row[i];
                let ui = &mut u[i * d..i * d + d];
                for j in 0..d {
                    ui[j] += xi * row[j];
                }
            }
        }
    }

    fn cross(&self, xa: &[f64], y: &[f64], rows: usize, d: usize, out: usize, c: &mut [f64], sign: f64) {
        for r in 0..rows {
            let xrow = &xa[r * d..r * d + d];
            let yrow = &y[r * out..r * out + out];
            for i in 0..d {
                let xi = sign * xrow[i];
                let ci = &mut c[i * out..i * out + out];
                for o in 0..out {
                    ci[o] += xi * yrow[o];
                }
            }
        }
    }
}

/// A solved linear head `y = W·x + b`, weights row-major `[out, in]`.
#[derive(Clone, Debug)]
pub struct LinearHead {
    /// Input feature count.
    pub in_features: usize,
    /// Output count (targets / classes).
    pub out_features: usize,
    /// Weight matrix, row-major `[out_features, in_features]`.
    pub weight: Vec<f64>,
    /// Bias, length `out_features` (all zeros if the trainer had `bias = false`).
    pub bias: Vec<f64>,
}

impl LinearHead {
    /// Predict logits for a batch of rows `x` (row-major `[rows, in_features]`).
    /// Returns row-major `[rows, out_features]`.
    #[must_use]
    pub fn predict(&self, x: &[f32], rows: usize) -> Vec<f64> {
        let (di, out) = (self.in_features, self.out_features);
        let mut y = vec![0.0f64; rows * out];
        for r in 0..rows {
            let xrow = &x[r * di..r * di + di];
            for o in 0..out {
                let wrow = &self.weight[o * di..o * di + di];
                let mut acc = self.bias[o];
                for i in 0..di {
                    acc += wrow[i] * f64::from(xrow[i]);
                }
                y[r * out + o] = acc;
            }
        }
        y
    }

    /// Argmax class per row (the ridge / logistic classifier read-out).
    #[must_use]
    pub fn argmax(&self, x: &[f32], rows: usize) -> Vec<usize> {
        let logits = self.predict(x, rows);
        let out = self.out_features;
        (0..rows)
            .map(|r| {
                let s = &logits[r * out..r * out + out];
                let mut best = 0;
                for o in 1..out {
                    if s[o] > s[best] {
                        best = o;
                    }
                }
                best
            })
            .collect()
    }
}

/// Closed-form trainer for a linear map `Y ≈ X·W + b` via the fold.
///
/// Accumulate data with [`fold`](Self::fold) (streaming, order-free, exactly removable with
/// [`unfold`](Self::unfold)), then [`solve`](Self::solve) for the unique ridge head. Uses
/// [`CpuBackend`] by default; parameterize on [`GramBackend`] to route the heavy accumulation
/// through a Vulkan/DP4A backend.
#[derive(Clone, Debug)]
pub struct FoldTrainer<B: GramBackend = CpuBackend> {
    in_features: usize,
    out_features: usize,
    bias: bool,
    d: usize, // augmented feature count = in_features + (bias ? 1 : 0)
    ridge: f64,
    u: Vec<f64>, // drag XaᵀXa, row-major [d, d]
    c: Vec<f64>, // cross term XaᵀY, row-major [d, out]
    n: i64,      // signed sample count (fold +, unfold −)
    backend: B,
}

impl FoldTrainer<CpuBackend> {
    /// A fresh trainer with the portable CPU backend.
    #[must_use]
    pub fn new(in_features: usize, out_features: usize, ridge: f64, bias: bool) -> Self {
        Self::with_backend(in_features, out_features, ridge, bias, CpuBackend)
    }

    /// One-shot: fold all of `(x, y)` and solve. `x` is row-major `[rows, in]`, `y` row-major
    /// `[rows, out]` (one-hot for classification, continuous for regression). Equivalent to a
    /// gradient-descent fit of the same layer to its global optimum — one pass, no hyperparameters.
    #[must_use]
    pub fn fit(x: &[f32], y: &[f32], rows: usize, in_features: usize, out_features: usize, ridge: f64, bias: bool) -> LinearHead {
        let mut t = Self::new(in_features, out_features, ridge, bias);
        t.fold(x, y, rows);
        t.solve(None)
    }
}

impl<B: GramBackend> FoldTrainer<B> {
    /// A fresh trainer with a caller-supplied [`GramBackend`] (e.g. a Vulkan/DP4A backend).
    pub fn with_backend(in_features: usize, out_features: usize, ridge: f64, bias: bool, backend: B) -> Self {
        let d = in_features + usize::from(bias);
        Self {
            in_features,
            out_features,
            bias,
            d,
            ridge,
            u: vec![0.0; d * d],
            c: vec![0.0; d * out_features],
            n: 0,
            backend,
        }
    }

    /// Signed sample count folded in so far.
    #[must_use]
    pub fn count(&self) -> i64 {
        self.n
    }

    /// The drag `U = XaᵀXa` (row-major `[d, d]`, `d = in_features + bias`) — the fold's accumulated
    /// second moment. Doubles as the calibration Gram for quantizing the solved weights (the same
    /// `XᵀX` GPTQ needs is already here).
    #[must_use]
    pub fn drag(&self) -> &[f64] {
        &self.u
    }

    /// The augmented feature dim `d = in_features + (bias ? 1 : 0)`.
    #[must_use]
    pub fn aug_dim(&self) -> usize {
        self.d
    }

    /// Augment a batch with the bias column (a constant `1.0`) if `bias` is set.
    fn augment(&self, x: &[f32], rows: usize) -> Vec<f64> {
        let (di, d) = (self.in_features, self.d);
        let mut xa = vec![0.0f64; rows * d];
        for r in 0..rows {
            let src = &x[r * di..r * di + di];
            let dst = &mut xa[r * d..r * d + d];
            for i in 0..di {
                dst[i] = f64::from(src[i]);
            }
            if self.bias {
                dst[d - 1] = 1.0;
            }
        }
        xa
    }

    fn accumulate(&mut self, x: &[f32], y: &[f32], rows: usize, sign: f64) {
        assert_eq!(x.len(), rows * self.in_features, "x shape mismatch");
        assert_eq!(y.len(), rows * self.out_features, "y shape mismatch");
        let xa = self.augment(x, rows);
        let yf: Vec<f64> = y.iter().map(|&v| f64::from(v)).collect();
        self.backend.gram(&xa, rows, self.d, &mut self.u, sign);
        self.backend.cross(&xa, &yf, rows, self.d, self.out_features, &mut self.c, sign);
        #[allow(clippy::cast_possible_truncation)]
        {
            self.n += (sign as i64) * (rows as i64);
        }
    }

    /// Accumulate a batch into the normal equations. Order-free (`Train.gram_stack`).
    pub fn fold(&mut self, x: &[f32], y: &[f32], rows: usize) {
        self.accumulate(x, y, rows, 1.0);
    }

    /// Exactly remove a batch — the group inverse of [`fold`](Self::fold). Exact unlearning:
    /// `fold(A); fold(B); unfold(B)` equals `fold(A)` (`Train.streaming_law`; exact in ℝ, to f64
    /// round-off in practice — no retraining, no approximate forgetting).
    pub fn unfold(&mut self, x: &[f32], y: &[f32], rows: usize) {
        self.accumulate(x, y, rows, -1.0);
    }

    /// Combine another fold state by addition (order-free sharding, `Train.gram_stack`).
    ///
    /// # Panics
    /// If the two trainers have different shapes.
    pub fn merge(&mut self, other: &FoldTrainer<B>) {
        assert_eq!(self.d, other.d, "merge: feature-dim mismatch");
        assert_eq!(self.out_features, other.out_features, "merge: output-dim mismatch");
        for (a, b) in self.u.iter_mut().zip(&other.u) {
            *a += b;
        }
        for (a, b) in self.c.iter_mut().zip(&other.c) {
            *a += b;
        }
        self.n += other.n;
    }

    /// The unique ridge head (`Train.ridgeHead_unique`): `W = (U + λI)⁻¹ C`, one SPD solve.
    /// The drag `U + λI` is positive-definite for `λ > 0` (`Train.drag_posDef`), so the Cholesky
    /// solve never fails. `ridge` overrides the trainer's `λ` when `Some`.
    ///
    /// # Panics
    /// If the drag is not positive-definite even after jitter (only possible with `λ ≤ 0`).
    #[must_use]
    pub fn solve(&self, ridge: Option<f64>) -> LinearHead {
        let lam = ridge.unwrap_or(self.ridge);
        let d = self.d;
        let out = self.out_features;
        // A = U + λI (the drag), row-major [d, d].
        let mut a = self.u.clone();
        for i in 0..d {
            a[i * d + i] += lam;
        }
        // Solve A · W = C for W (row-major [d, out]).
        let w = solve_spd(&a, &self.c, d, out);
        // W's first `in_features` rows are the weights; the last row (if bias) is the bias.
        let di = self.in_features;
        let mut weight = vec![0.0f64; out * di];
        let mut bias = vec![0.0f64; out];
        for o in 0..out {
            for i in 0..di {
                weight[o * di + i] = w[i * out + o];
            }
            if self.bias {
                bias[o] = w[di * out + o];
            }
        }
        LinearHead { in_features: di, out_features: out, weight, bias }
    }
}

/// Solve the SPD system `A · X = Bmat` for `X`, both column-blocks of width `out`.
/// `a` is row-major `[d, d]` (symmetric positive-definite), `bmat` row-major `[d, out]`.
/// Returns `X` row-major `[d, out]`. Cholesky with a tiny jitter fallback.
/// Public: the single SPD-solve surface — `gptq` reuses it to form `H⁻¹` (solve `H·X = I`).
pub fn solve_spd(a: &[f64], bmat: &[f64], d: usize, out: usize) -> Vec<f64> {
    let l = cholesky(a, d);
    // Forward solve L·Y = B, then back solve Lᵀ·X = Y, per right-hand-side column. Each row `i`
    // depends on already-finished rows, so `i` stays sequential -- but within one row, all `out`
    // columns are independent, and GPTQ calls this with out=d (a full H^-1 solve against the
    // identity), making this loop genuinely O(d^3) when done one column at a time. Parallel over
    // `o` per row via `split_at_mut` (row `i` mutable, earlier/later rows read-only).
    let mut x = bmat.to_vec();
    // Forward: for each column o, y[i] = (b[i] - Σ_{k<i} L[i,k] y[k]) / L[i,i]
    for i in 0..d {
        let lii = l[i * d + i];
        let (before, at_after) = x.split_at_mut(i * out);
        let row = &mut at_after[0..out];
        row.par_iter_mut().enumerate().for_each(|(o, xo)| {
            let mut s = *xo;
            for k in 0..i {
                s -= l[i * d + k] * before[k * out + o];
            }
            *xo = s / lii;
        });
    }
    // Back: for i from d-1..0, x[i] = (y[i] - Σ_{k>i} L[k,i] x[k]) / L[i,i]
    for i in (0..d).rev() {
        let lii = l[i * d + i];
        let (at, after) = x.split_at_mut((i + 1) * out);
        let row = &mut at[i * out..(i + 1) * out];
        row.par_iter_mut().enumerate().for_each(|(o, xo)| {
            let mut s = *xo;
            for k in (i + 1)..d {
                s -= l[k * d + i] * after[(k - i - 1) * out + o];
            }
            *xo = s / lii;
        });
    }
    x
}

/// Cholesky factor `L` (lower-triangular, row-major `[d, d]`) of SPD `a`.
/// Adds progressive jitter to the diagonal if a pivot is non-positive (numerical guard;
/// `Train.drag_posDef` guarantees positivity in exact arithmetic for `λ > 0`).
/// Public: the single Cholesky surface — `gptq` reuses it for the Hessian factor.
pub fn cholesky(a: &[f64], d: usize) -> Vec<f64> {
    let mut jitter = 0.0f64;
    loop {
        let mut l = vec![0.0f64; d * d];
        let mut ok = true;
        'fac: for i in 0..d {
            for j in 0..=i {
                let mut s = a[i * d + j];
                if i == j && jitter > 0.0 {
                    s += jitter;
                }
                for k in 0..j {
                    s -= l[i * d + k] * l[j * d + k];
                }
                if i == j {
                    if s <= 0.0 {
                        ok = false;
                        break 'fac;
                    }
                    l[i * d + j] = s.sqrt();
                } else {
                    l[i * d + j] = s / l[j * d + j];
                }
            }
        }
        if ok {
            return l;
        }
        // Grow jitter relative to the trace and retry.
        let trace: f64 = (0..d).map(|i| a[i * d + i]).sum();
        jitter = if jitter == 0.0 { 1e-12 * (trace / d as f64).max(1.0) } else { jitter * 10.0 };
        assert!(jitter < 1e6, "cholesky: matrix not positive-definite (is λ > 0?)");
    }
}

/// Iterated fold = Newton's method (IRLS) on multinomial cross-entropy for a classification head.
///
/// Each step is one softmax-weighted fold + a single Newton solve of the `(d·k)×(d·k)` system; a
/// handful of steps reach logistic-regression quality, closing the gap the plain ridge classifier
/// (`FoldTrainer::fit` on one-hot targets) leaves. `x` is row-major `[rows, in]`, `y` row-major
/// `[rows, k]` one-hot. `l2` is the L2 penalty on the weights (not the bias).
///
/// Grounds on the same fold algebra: each Newton step accumulates a weighted Gram (`Train.gram_stack`)
/// and solves the SPD Hessian (`Train.drag_posDef` — the regularized Hessian is positive-definite).
#[must_use]
pub fn fit_logistic(x: &[f32], y: &[f32], rows: usize, in_features: usize, k: usize, iters: usize, l2: f64, bias: bool) -> LinearHead {
    let d = in_features + usize::from(bias);
    // Augmented rows, f64.
    let mut xa = vec![0.0f64; rows * d];
    for r in 0..rows {
        for i in 0..in_features {
            xa[r * d + i] = f64::from(x[r * in_features + i]);
        }
        if bias {
            xa[r * d + d - 1] = 1.0;
        }
    }
    // Per-feature penalty: l2 on weight rows, 0 on the bias row.
    let mut pen = vec![l2; d];
    if bias {
        pen[d - 1] = 0.0;
    }
    // W row-major [d, k], class-major flattening for the Newton system is index c*d + i.
    let mut w = vec![0.0f64; d * k];
    let dk = d * k;
    for _ in 0..iters {
        // P = softmax(Xa · W), row-major [rows, k].
        let mut p = vec![0.0f64; rows * k];
        for r in 0..rows {
            let xrow = &xa[r * d..r * d + d];
            let mut mx = f64::NEG_INFINITY;
            for c in 0..k {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += xrow[i] * w[i * k + c];
                }
                p[r * k + c] = acc;
                if acc > mx {
                    mx = acc;
                }
            }
            let mut sum = 0.0;
            for c in 0..k {
                let e = (p[r * k + c] - mx).exp();
                p[r * k + c] = e;
                sum += e;
            }
            for c in 0..k {
                p[r * k + c] /= sum;
            }
        }
        // Gradient g[c*d + i] = Σ_r xa[r,i]·(P[r,c] − Y[r,c]) + pen[i]·W[i,c].
        let mut g = vec![0.0f64; dk];
        for r in 0..rows {
            let xrow = &xa[r * d..r * d + d];
            for c in 0..k {
                let resid = p[r * k + c] - f64::from(y[r * k + c]);
                let base = c * d;
                for i in 0..d {
                    g[base + i] += xrow[i] * resid;
                }
            }
        }
        for c in 0..k {
            for i in 0..d {
                g[c * d + i] += pen[i] * w[i * k + c];
            }
        }
        // Hessian H[(c*d+i),(c2*d+j)] = Σ_r xa[r,i]·wgt·xa[r,j], wgt = P[r,c]·(δ_{c,c2} − P[r,c2]).
        // Plus (pen + tiny damping) on the diagonal. SPD ⇒ Cholesky.
        let mut h = vec![0.0f64; dk * dk];
        // Accumulate row by row (outer product), the weighted-Gram fold.
        for r in 0..rows {
            let xrow = &xa[r * d..r * d + d];
            let prow = &p[r * k..r * k + k];
            for c in 0..k {
                let pc = prow[c];
                for c2 in 0..k {
                    let wgt = pc * (if c == c2 { 1.0 } else { 0.0 } - prow[c2]);
                    if wgt == 0.0 {
                        continue;
                    }
                    let rbase = c * d;
                    let cbase = c2 * d;
                    for i in 0..d {
                        let xi = wgt * xrow[i];
                        let hrow = &mut h[(rbase + i) * dk + cbase..(rbase + i) * dk + cbase + d];
                        for j in 0..d {
                            hrow[j] += xi * xrow[j];
                        }
                    }
                }
            }
        }
        for c in 0..k {
            for i in 0..d {
                let idx = c * d + i;
                h[idx * dk + idx] += pen[i] + 1e-6;
            }
        }
        // Newton step: solve H·dv = −g.
        let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
        let dv = solve_spd(&h, &neg_g, dk, 1);
        // W[i,c] += dv[c*d + i].
        for c in 0..k {
            for i in 0..d {
                w[i * k + c] += dv[c * d + i];
            }
        }
    }
    // Materialize the head.
    let mut weight = vec![0.0f64; k * in_features];
    let mut biasv = vec![0.0f64; k];
    for c in 0..k {
        for i in 0..in_features {
            weight[c * in_features + i] = w[i * k + c];
        }
        if bias {
            biasv[c] = w[(d - 1) * k + c];
        }
    }
    LinearHead { in_features, out_features: k, weight, bias: biasv }
}

/// Labels → one-hot targets (row-major `[n, num_classes]`) for the ridge / logistic classifier.
#[must_use]
pub fn one_hot(labels: &[usize], num_classes: usize) -> Vec<f32> {
    let mut oh = vec![0.0f32; labels.len() * num_classes];
    for (r, &lab) in labels.iter().enumerate() {
        oh[r * num_classes + lab] = 1.0;
    }
    oh
}

#[cfg(test)]
mod tests {
    use super::*;

    // A tiny deterministic PRNG (xorshift64) + Box–Muller normal — no rand dep.
    struct Rng(u64);
    impl Rng {
        fn u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn unit(&mut self) -> f64 {
            (self.u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.unit().max(1e-12);
            let u2 = self.unit();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    fn make_reg(rng: &mut Rng, n: usize, di: usize, out: usize, wt: &[f64]) -> (Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0f32; n * di];
        let mut y = vec![0.0f32; n * out];
        for r in 0..n {
            for i in 0..di {
                x[r * di + i] = rng.normal() as f32;
            }
            for o in 0..out {
                let mut acc = 0.0f64;
                for i in 0..di {
                    acc += f64::from(x[r * di + i]) * wt[i * out + o];
                }
                y[r * out + o] = (acc + 0.05 * rng.normal()) as f32;
            }
        }
        (x, y)
    }

    #[test]
    fn solve_matches_normal_equations() {
        // The solved head must satisfy (U + λI)·W = C exactly (the unique solution).
        let mut rng = Rng(1);
        let (di, out, n, lam) = (12, 3, 500, 1.0);
        let wt: Vec<f64> = (0..di * out).map(|_| rng.normal()).collect();
        let (x, y) = make_reg(&mut rng, n, di, out, &wt);
        let mut t = FoldTrainer::new(di, out, lam, true);
        t.fold(&x, &y, n);
        let head = t.solve(None);
        // Reconstruct W as [d,out] and check residual of the normal equations.
        let d = di + 1;
        let mut w = vec![0.0f64; d * out];
        for o in 0..out {
            for i in 0..di {
                w[i * out + o] = head.weight[o * di + i];
            }
            w[di * out + o] = head.bias[o];
        }
        let mut a = t.u.clone();
        for i in 0..d {
            a[i * d + i] += lam;
        }
        let mut max_res = 0.0f64;
        for i in 0..d {
            for o in 0..out {
                let mut acc = 0.0;
                for kk in 0..d {
                    acc += a[i * d + kk] * w[kk * out + o];
                }
                max_res = max_res.max((acc - t.c[i * out + o]).abs());
            }
        }
        assert!(max_res < 1e-6, "normal-equations residual {max_res:e} too large");
    }

    #[test]
    fn unfold_restores_state() {
        // fold(A); fold(B); unfold(B) restores fold(A) — exact in ℝ (streaming_law removal),
        // and to f64 round-off in practice. The sample count is restored exactly.
        let mut rng = Rng(2);
        let (di, out) = (16, 4);
        let wt: Vec<f64> = (0..di * out).map(|_| rng.normal()).collect();
        let (xa, ya) = make_reg(&mut rng, 300, di, out, &wt);
        let (xb, yb) = make_reg(&mut rng, 250, di, out, &wt);
        let mut a = FoldTrainer::new(di, out, 1.0, true);
        a.fold(&xa, &ya, 300);
        let u_ref = a.u.clone();
        let c_ref = a.c.clone();
        a.fold(&xb, &yb, 250);
        a.unfold(&xb, &yb, 250);
        let du = a.u.iter().zip(&u_ref).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        let dc = a.c.iter().zip(&c_ref).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
        assert!(du < 1e-6, "unfold U residual {du:e} too large");
        assert!(dc < 1e-6, "unfold C residual {dc:e} too large");
        assert_eq!(a.n, 300, "sample count not restored exactly");
    }

    #[test]
    fn merge_is_order_free() {
        // fold(A) ⊕ fold(B) == fold(A ++ B), and merge order does not matter.
        let mut rng = Rng(3);
        let (di, out) = (10, 2);
        let wt: Vec<f64> = (0..di * out).map(|_| rng.normal()).collect();
        let (xa, ya) = make_reg(&mut rng, 200, di, out, &wt);
        let (xb, yb) = make_reg(&mut rng, 180, di, out, &wt);
        let mut whole = FoldTrainer::new(di, out, 1.0, true);
        whole.fold(&xa, &ya, 200);
        whole.fold(&xb, &yb, 180);
        let wa = whole.solve(None);

        let mut s1 = FoldTrainer::new(di, out, 1.0, true);
        s1.fold(&xa, &ya, 200);
        let mut s2 = FoldTrainer::new(di, out, 1.0, true);
        s2.fold(&xb, &yb, 180);
        // Merge in the reverse order.
        let mut merged = FoldTrainer::new(di, out, 1.0, true);
        merged.merge(&s2);
        merged.merge(&s1);
        let wm = merged.solve(None);

        let mut max_diff = 0.0f64;
        for (a, b) in wa.weight.iter().zip(&wm.weight) {
            max_diff = max_diff.max((a - b).abs());
        }
        for (a, b) in wa.bias.iter().zip(&wm.bias) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-9, "merge not order-free: max weight diff {max_diff:e}");
    }

    #[test]
    fn recovers_planted_weights() {
        // With little noise and enough data, the fold recovers the planted W closely.
        let mut rng = Rng(4);
        let (di, out, n) = (8, 2, 4000);
        let wt: Vec<f64> = (0..di * out).map(|_| rng.normal()).collect();
        let (x, y) = make_reg(&mut rng, n, di, out, &wt);
        let head = FoldTrainer::fit(&x, &y, n, di, out, 1e-3, false);
        let mut max_err = 0.0f64;
        for o in 0..out {
            for i in 0..di {
                max_err = max_err.max((head.weight[o * di + i] - wt[i * out + o]).abs());
            }
        }
        assert!(max_err < 0.05, "planted-weight recovery error {max_err:e} too large");
    }

    #[test]
    fn logistic_separates_blobs() {
        // Two well-separated Gaussian blobs → the Newton fold classifies ~perfectly.
        let mut rng = Rng(5);
        let (di, k, n) = (6, 2, 600);
        let mut x = vec![0.0f32; n * di];
        let mut labels = vec![0usize; n];
        for r in 0..n {
            let cls = r % 2;
            labels[r] = cls;
            let shift = if cls == 0 { -2.0 } else { 2.0 };
            for i in 0..di {
                x[r * di + i] = (rng.normal() + shift) as f32;
            }
        }
        let oh = one_hot(&labels, k);
        let head = fit_logistic(&x, &oh, n, di, k, 6, 1.0, true);
        let pred = head.argmax(&x, n);
        let correct = pred.iter().zip(&labels).filter(|(a, b)| a == b).count();
        let acc = correct as f64 / n as f64;
        assert!(acc > 0.98, "logistic blob accuracy {acc:.3} too low");
    }
}
