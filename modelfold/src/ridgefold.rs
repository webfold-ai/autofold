//! `RidgeFold` — closed-form base-anchored head adapter: the *weight-update* finetune (the other
//! mode beside [`crate::FoldAdapter`]'s inference-time refine).
//!
//! LoRA's frozen-base + additive delta IS ridge regression re-centered at `W0`
//! (`TrainingCollapse.lean §11`, `anchoredHead_minimizes`). Accumulate the normal equations over a
//! domain — `U = XᵀX + λI`, `B = Xᵀ·onehot(next)` — where `X` is the model's last-layer hidden
//! states; the anchored adapter is `ΔW = β·U⁻¹·B`, one streaming pass, gradient-free. `U` is SPD
//! (`Train.lean` `drag_posDef`), the solve is unique (`ridgeHead_unique`), and unfold is exact:
//! subtract a stage's `(XᵀX, Xᵀonehot)` and re-solve (`stage_removal_exact`).
//!
//! Model-agnostic (folds `(hidden, next)` pairs — the model just supplies them) and memory-light:
//! rather than materialize the `hidden×vocab` `ΔW`, [`RidgeFold::solve`] returns `U⁻¹` and
//! [`RidgeFold::logit_delta`] applies `β·Bᵀ·(U⁻¹·x)` per token — `O(hidden² + hidden·vocab)`, no big
//! matrix.
//!
//! ```
//! use modelfold::RidgeFold;
//! let mut rf = RidgeFold::new(4, 3, 1.0, 6.0);   // hidden=4, vocab=3
//! rf.fold(&[1.0, 0.0, 0.0, 0.0], 2);             // this hidden state was followed by token 2
//! let u_inv = rf.solve();
//! let delta = rf.logit_delta(&u_inv, &[1.0, 0.0, 0.0, 0.0]); // add to the base logits
//! ```

/// The `(B,U)` ledger for the head adapter — the sufficient statistics, exactly mergeable.
pub struct RidgeFold {
    hidden: usize,
    vocab: usize,
    lam: f32,
    beta: f32,
    xtx: Vec<f32>, // hidden×hidden (row-major)
    b: Vec<f32>,   // hidden×vocab (row-major, b[h*vocab + v])
    n: usize,
}

impl RidgeFold {
    /// A new adapter. `lam` is the anchor strength (ridge λ), `beta` the target boost onto the
    /// evidenced next token.
    pub fn new(hidden: usize, vocab: usize, lam: f32, beta: f32) -> Self {
        RidgeFold { hidden, vocab, lam, beta, xtx: vec![0.0; hidden * hidden], b: vec![0.0; hidden * vocab], n: 0 }
    }

    fn accumulate(&mut self, x: &[f32], next: u32, sign: f32) {
        debug_assert_eq!(x.len(), self.hidden);
        let (h, v) = (self.hidden, self.vocab);
        for i in 0..h {
            let xi = x[i] * sign;
            let row = &mut self.xtx[i * h..i * h + h];
            for j in 0..h {
                row[j] += xi * x[j];
            }
            self.b[i * v + next as usize] += xi;
        }
    }

    /// Fold one `(hidden state, next token)` observation: `XtX += xxᵀ`, `B[:,next] += x`.
    pub fn fold(&mut self, hidden_state: &[f32], next: u32) {
        self.accumulate(hidden_state, next, 1.0);
        self.n += 1;
    }

    /// Exact unlearning — subtract the same observation (the group inverse).
    pub fn unfold(&mut self, hidden_state: &[f32], next: u32) {
        self.accumulate(hidden_state, next, -1.0);
        self.n = self.n.saturating_sub(1);
    }

    /// Solve `U⁻¹` where `U = XᵀX + λI` (SPD ⇒ invertible), via Gauss–Jordan. `hidden×hidden`.
    pub fn solve(&self) -> Vec<f32> {
        let h = self.hidden;
        // augment [U | I]
        let mut a = vec![0.0f32; h * 2 * h];
        for i in 0..h {
            for j in 0..h {
                a[i * 2 * h + j] = self.xtx[i * h + j] + if i == j { self.lam } else { 0.0 };
            }
            a[i * 2 * h + h + i] = 1.0;
        }
        for col in 0..h {
            // partial pivot
            let mut piv = col;
            for r in col + 1..h {
                if a[r * 2 * h + col].abs() > a[piv * 2 * h + col].abs() {
                    piv = r;
                }
            }
            if piv != col {
                for k in 0..2 * h {
                    a.swap(col * 2 * h + k, piv * 2 * h + k);
                }
            }
            let d = a[col * 2 * h + col];
            let inv = if d.abs() < 1e-30 { 0.0 } else { 1.0 / d };
            for k in 0..2 * h {
                a[col * 2 * h + k] *= inv;
            }
            for r in 0..h {
                if r != col {
                    let f = a[r * 2 * h + col];
                    if f != 0.0 {
                        for k in 0..2 * h {
                            a[r * 2 * h + k] -= f * a[col * 2 * h + k];
                        }
                    }
                }
            }
        }
        // extract the right half (U⁻¹)
        let mut u_inv = vec![0.0f32; h * h];
        for i in 0..h {
            for j in 0..h {
                u_inv[i * h + j] = a[i * 2 * h + h + j];
            }
        }
        u_inv
    }

    /// The per-token logit adjustment `β·Bᵀ·(U⁻¹·x)` to add to the base logits (length `vocab`).
    /// `u_inv` is from [`RidgeFold::solve`] (computed once, reused across tokens).
    pub fn logit_delta(&self, u_inv: &[f32], x: &[f32]) -> Vec<f32> {
        let (h, v) = (self.hidden, self.vocab);
        let ux: Vec<f32> = (0..h).map(|i| (0..h).map(|j| u_inv[i * h + j] * x[j]).sum::<f32>()).collect();
        let mut delta = vec![0.0f32; v];
        for hi in 0..h {
            let uh = ux[hi] * self.beta;
            if uh == 0.0 {
                continue;
            }
            let brow = &self.b[hi * v..hi * v + v];
            for (d, &bv) in delta.iter_mut().zip(brow) {
                *d += bv * uh;
            }
        }
        delta
    }

    /// `(observations, ‖XtX‖₁ · 1e0 signature)` — exactness check for merge/unfold.
    pub fn signature(&self) -> (usize, f64) {
        (self.n, self.xtx.iter().map(|&v| v as f64).sum::<f64>() + self.b.iter().map(|&v| v as f64).sum::<f64>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_boosts_evidenced_token() {
        // hidden basis vectors e0..e3 each folded to a distinct next token → the adapted head must
        // raise that token's logit for that hidden state.
        let mut rf = RidgeFold::new(4, 4, 1.0, 6.0);
        for _ in 0..3 {
            for i in 0..4u32 {
                let mut x = vec![0.0f32; 4];
                x[i as usize] = 1.0;
                rf.fold(&x, i); // e_i → token i
            }
        }
        let u_inv = rf.solve();
        for i in 0..4usize {
            let mut x = vec![0.0f32; 4];
            x[i] = 1.0;
            let d = rf.logit_delta(&u_inv, &x);
            let best = (0..4).max_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap();
            assert_eq!(best, i, "hidden e{i} must boost token {i}, got {best}: {d:?}");
        }
    }

    #[test]
    fn fold_unfold_exact() {
        let mut rf = RidgeFold::new(4, 4, 1.0, 6.0);
        rf.fold(&[1.0, 2.0, -1.0, 0.5], 1);
        let before = rf.signature();
        rf.fold(&[0.3, -0.7, 2.0, 1.0], 3);
        rf.unfold(&[0.3, -0.7, 2.0, 1.0], 3);
        let after = rf.signature();
        assert_eq!(after.0, before.0);
        assert!((after.1 - before.1).abs() < 1e-4, "unfold reverts the ledger: {} vs {}", after.1, before.1);
    }
}
