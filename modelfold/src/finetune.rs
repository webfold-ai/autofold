//! `FoldAdapter` — forward-only finetuning: fold a domain into a count table, then read a base
//! model's distribution *refined* by the table's Kneser–Ney lanes. No gradients, no search — the
//! evidence lands exactly where the counts say and the base keeps the rest.
//!
//! Port of `spinor-ttl finetune.py` (proven: sanguine `MLPrimitivesBridge.lean §6b`,
//! `kn_floor_refinement` — one KN absolute-discount lane over an *arbitrary* floor conserves
//! probability mass exactly, stays nonnegative, lands the domain's evidence regardless of the
//! floor). Measured there (Qwen2.5-0.5B, 5.9 MB domain, bits/byte): fold+base **0.724** vs peft
//! LoRA r=16 **0.850** (and 0.910 frozen). What a gradient adapter structurally cannot do, this
//! has by construction: [`FoldAdapter::unfold`] is exact unlearning — `fold(A+B) − fold(B)` is
//! bit-for-bit `fold(A)`, no retraining.
//!
//! Token-level (arbitrary vocab, `u32` ids); the count table IS a [`hashtrinity::Table`]. Context order
//! ≤ 4 (packed exactly into a u128 key — the finetune default is 3).
//!
//! ```
//! use modelfold::FoldAdapter;
//! let mut fa = FoldAdapter::new(3);
//! fa.fold(&[10, 20, 30, 20, 30, 40]);          // finetune = one counting pass over token ids
//! let base = vec![1.0f64 / 4.0; 4];            // any base distribution (e.g. a transformer's softmax)
//! let _refined = fa.refine(&base, &[20, 30]);  // base refined by the domain's evidence at this ctx
//! ```

use hashtrinity::Table;

/// `(order, packed context) → [(next id, count)]`. The domain fold as a [`Table`]; simple KN (no
/// continuation lane), so the packed context is all the read needs.
type Tab = Table<(u8, u128), Vec<(u32, i32)>>;

/// **The doorway — the derived anti-degeneration budget.** A domain context is worth transferring
/// only when it has *made a decision*: collapsed the next token to the trinity's doorway `/`, a
/// binary-or-less choice. In participation-ratio terms (`PR = 1/Σp²`, the effective number of
/// continuations) that is `PR ≤ 2`. Above it the domain is still spread — no decision made — so
/// refining imports noise, which is the degeneration (`SparseAttentionBudget`: the heavy cut, at
/// its {0,1,/} floor). Not a swept dial; the sweep independently lands on it (general Δ crosses
/// into preservation exactly here).
pub const DOORWAY: f64 = 2.0;

/// Pack ≤4 token ids into a u128, newest id lowest.
#[inline]
fn pack(ctx: &[u32]) -> u128 {
    ctx.iter().fold(0u128, |p, &id| (p << 32) | id as u128)
}

fn bump(mut old: Vec<(u32, i32)>, new: Vec<(u32, i32)>) -> Vec<(u32, i32)> {
    for (j, c) in new {
        match old.iter_mut().find(|(jj, _)| *jj == j) {
            Some(e) => e.1 += c,
            None => old.push((j, c)),
        }
    }
    old.retain(|&(_, c)| c != 0); // group over ℤ: a count driven to 0 by unfold leaves no trace
    old
}

/// Modified-KN discounts from a count-of-counts (Chen–Goodman) — no tuned constant.
pub(crate) fn kn_discounts_from_coc(n1: u64, n2: u64, n3: u64, n4: u64) -> (f64, f64, f64) {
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

/// A domain fold that refines a base model — forward-only finetuning.
pub struct FoldAdapter {
    tab: Tab,
    k: usize,
}

impl FoldAdapter {
    /// A new adapter over token contexts of order 1..=k (k ≤ 4; the finetune default is 3).
    pub fn new(k: usize) -> Self {
        assert!((1..=4).contains(&k), "order must be 1..=4 (context packs into a u128)");
        FoldAdapter { tab: Table::new(), k }
    }

    fn fold_signed(&mut self, ids: &[u32], sign: i32) {
        let k = self.k;
        for i in 1..ids.len() {
            for o in 1..=k.min(i) {
                self.tab.insert_with((o as u8, pack(&ids[i - o..i])), vec![(ids[i], sign)], bump);
            }
        }
    }

    /// Finetune: fold the token stream into the count table (the `+` merge, one pass).
    pub fn fold(&mut self, ids: &[u32]) {
        self.fold_signed(ids, 1);
    }

    /// Exact unlearning: subtract the same stream (the ledger's group inverse). After
    /// `fold(x); unfold(x)` the table is bit-identical to before.
    pub fn unfold(&mut self, ids: &[u32]) {
        self.fold_signed(ids, -1);
    }

    /// KN discounts from the top order's own count-of-counts (zero tuned parameters).
    pub fn discounts(&self) -> (f64, f64, f64) {
        let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0, 0, 0);
        for (&(o, _), cnts) in self.tab.iter() {
            if o as usize == self.k {
                for &(_, c) in cnts {
                    match c {
                        1 => n1 += 1,
                        2 => n2 += 1,
                        3 => n3 += 1,
                        4 => n4 += 1,
                        _ => {}
                    }
                }
            }
        }
        kn_discounts_from_coc(n1, n2, n3, n4)
    }

    /// Refine a base distribution `base` at `ctx` — the **degeneration-free default**. Applies the
    /// domain's evidence only where the domain has *made a decision*: its continuation collapsed to
    /// the doorway or below ([`DOORWAY`], `PR ≤ 2`, a binary-or-less choice). Diffuse domain matches
    /// (still spread — no decision) are left at the base, so out-of-domain text is preserved. The
    /// budget is derived (the trinity's doorway), not tuned; [`FoldAdapter::refine_sparse`] overrides
    /// it. Mass-conserving and nonnegative (`kn_floor_refinement`); the base keeps the rest.
    pub fn refine(&self, base: &[f64], ctx: &[u32]) -> Vec<f64> {
        let d = self.discounts();
        self.refine_gated(base, ctx, d, DOORWAY)
    }

    /// `refine` with pre-computed discounts (amortize `discounts()` across a generation loop).
    /// Applies every evidenced context — this DEGENERATES out-of-domain text (a common short
    /// context matches the domain everywhere and drags general predictions toward it). Prefer
    /// [`FoldAdapter::refine_sparse`].
    pub fn refine_with(&self, base: &[f64], ctx: &[u32], d: (f64, f64, f64)) -> Vec<f64> {
        self.refine_gated(base, ctx, d, f64::INFINITY)
    }

    /// **The sparse (degeneration-free) refine** — the participation-ratio cut applied to the fold,
    /// the same heavy-selection as the sparse-attention knot (`SparseAttentionBudget`). At each
    /// evidenced context, the domain's continuation distribution has an effective width
    /// `PR = 1/Σp²` (its participation ratio). We refine ONLY where the domain speaks with a
    /// *concentrated* voice (`PR ≤ pr_max` — a heavy, specific signal); a diffuse domain match
    /// (`PR` large — the context is followed by many things, i.e. it is general, not domain-
    /// distinctive) is left at the base, untouched. So domain-specific contexts get the update and
    /// out-of-domain text is preserved — a sparse weight update, not a blanket one.
    pub fn refine_sparse(&self, base: &[f64], ctx: &[u32], d: (f64, f64, f64), pr_max: f64) -> Vec<f64> {
        self.refine_gated(base, ctx, d, pr_max)
    }

    fn refine_gated(&self, base: &[f64], ctx: &[u32], d: (f64, f64, f64), pr_max: f64) -> Vec<f64> {
        let mut p = base.to_vec();
        let n = ctx.len();
        for o in 1..=self.k {
            if o > n {
                continue;
            }
            let Some(cnts) = self.tab.get(&(o as u8, pack(&ctx[n - o..]))) else { continue };
            if cnts.is_empty() {
                continue;
            }
            let (mut tot, mut sumsq, mut nn1, mut nn2, mut nn3) = (0i64, 0f64, 0f64, 0f64, 0f64);
            for &(_, c) in cnts {
                tot += c as i64;
                sumsq += (c as f64) * (c as f64);
                match c {
                    1 => nn1 += 1.0,
                    2 => nn2 += 1.0,
                    _ => nn3 += 1.0,
                }
            }
            let ftot = tot as f64;
            // participation ratio PR = 1/Σp² = tot²/Σc² — the heavy cut: skip diffuse (general) matches
            let pr = ftot * ftot / sumsq.max(1e-30);
            if pr > pr_max {
                continue;
            }
            let gamma = (d.0 * nn1 + d.1 * nn2 + d.2 * nn3) / ftot;
            for pj in p.iter_mut() {
                *pj *= gamma;
            }
            for &(j, c) in cnts {
                if (j as usize) < p.len() {
                    let dc = match c {
                        1 => d.0,
                        2 => d.1,
                        _ => d.2,
                    };
                    p[j as usize] += (c as f64 - dc).max(0.0) / ftot;
                }
            }
        }
        p
    }

    /// `(total count, non-zero entries)` — the exactness signature (matches iff count-identical).
    pub fn signature(&self) -> (i64, usize) {
        let (mut tot, mut ne) = (0i64, 0usize);
        for (_, cnts) in self.tab.iter() {
            for &(_, c) in cnts {
                if c != 0 {
                    tot += c as i64;
                    ne += 1;
                }
            }
        }
        (tot, ne)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_unfold_exact() {
        let ids = [5u32, 1, 2, 3, 1, 2, 4, 1, 2, 3];
        let mut fa = FoldAdapter::new(3);
        fa.fold(&ids);
        let before = fa.signature();
        fa.fold(&[7, 8, 9, 8, 9]);
        fa.unfold(&[7, 8, 9, 8, 9]);
        assert_eq!(fa.signature(), before, "fold then unfold reverts exactly");
    }

    #[test]
    fn refine_moves_mass_to_evidence() {
        // a DECIDED domain context: after (1,2) comes 3 (PR=1, ≤ doorway) → the refine fires.
        let mut fa = FoldAdapter::new(3);
        fa.fold(&[1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3]);
        let base = vec![0.2f64; 5];
        let r = fa.refine(&base, &[1, 2]);
        assert!(r[3] > base[3], "decided evidence (next=3) gains mass: {} vs {}", r[3], base[3]);
        let s: f64 = r.iter().sum();
        assert!((s - 1.0).abs() < 1e-6, "mass conserved: {s}");
    }

    #[test]
    fn refine_preserves_diffuse() {
        // a SPREAD domain context: 5 is followed by {1,2,3,4,6} (PR=5 > doorway=2) → no decision,
        // so the derived refine leaves the base untouched — the anti-degeneration guarantee.
        let mut fa = FoldAdapter::new(3);
        fa.fold(&[5, 1, 5, 2, 5, 3, 5, 4, 5, 6]);
        let base = vec![0.1f64; 10];
        let r = fa.refine(&base, &[9, 5]); // order-1 [5] is diffuse; order-2 [9,5] has no evidence
        assert_eq!(r, base, "diffuse domain context (PR>2) leaves the base untouched");
    }
}
