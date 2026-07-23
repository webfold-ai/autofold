import HashTrinity.Op
import Mathlib.Tactic

/-
 * HashTrinity / BoostOps -- three real GBM-engine features, each grounded in the SAME `Op` algebra
 * `LeafStat`/`histogram`/`best_split` already rest on: the split test is `tCmp`, the leaf/statistic
 * accumulate is `aAdd`. This file adds the closed forms for the features named in the earlier
 * gap analysis (L1 regularization, categorical target statistics, missing-value routing) -- not a
 * rewrite of the leaf/split primitive, an extension of it, each proved rather than assumed.
 *
 * Ordered-field reasoning over `ℚ` (this package already requires Mathlib for `Core.lean`'s own
 * `Rat`/`Int` lemmas; kept to exact rational arithmetic, no `Real`/analysis import needed).
 -/

namespace HashTrinity.BoostOps

open HashTrinity.Op

-- ═══════════════════════════════════════════════════════════════════
-- §1. L1-REGULARIZED LEAF — THE SOFT-THRESHOLD NEWTON STEP (XGBoost's ThresholdL1)
-- ═══════════════════════════════════════════════════════════════════
-- `TrainingCollapse.scalarNewtonHead` (`sanguine-refound-s`) proves the L2-only leaf value
-- `-G/(H+lam)` is the unique minimizer of `G*w + (H+lam)/2*w^2` (the `d=e=1` weighted ridge head).
-- XGBoost's own `CalcWeight` (`src/tree/param.h:239`, already cited there) is actually
-- `dw = -ThresholdL1(G, alpha) / (H+lam)` — the L2-only case is `alpha=0`. This section proves the
-- `alpha>0` case: the leaf objective gets an added `alpha*|w|` term (L1 on the leaf value), and the
-- minimizer is the soft-threshold of `G` — not previously proved in this corpus (cited only as
-- XGBoost's own formula, `TrainingCollapse.lean:547`'s comment). Closed here, standalone (this
-- package does not depend on `sanguine-refound-s`, so re-derived rather than imported).

/-- The per-leaf L1-regularized objective: `G*w + (H+lam)/2*w^2 + alpha*|w|` — the accumulated
    `(aAdd G, aAdd H)` ledger's Newton objective, plus an L1 penalty on the leaf value. -/
def obj (G H lam alpha w : ℚ) : ℚ := G * w + (H + lam) / 2 * w ^ 2 + alpha * |w|

/-- **The soft-threshold Newton head** — XGBoost's `ThresholdL1` closed form: `w* = -(G-alpha)/(H+lam)`
    when `G > alpha`, `w* = -(G+alpha)/(H+lam)` when `G < -alpha`, else `w* = 0`. The leaf value the
    `aAdd`-accumulated `(G,H)` ledger reads off directly — no search, one soft-threshold division. -/
def leafL1 (G H lam alpha : ℚ) : ℚ :=
  if G > alpha then -(G - alpha) / (H + lam)
  else if G < -alpha then -(G + alpha) / (H + lam)
  else 0

/-- **`leafL1` is the global minimizer of `obj`.** For `H+lam > 0` and `alpha ≥ 0`, every branch of
    the soft-threshold beats every candidate `w`: `obj G H lam alpha (leafL1 ...) ≤ obj G H lam alpha w`
    for all `w`. Proved by cases on the branch (matching `TrainingCollapse.newton_step_lands`'s
    completion-of-square style, extended to the non-smooth `|w|` term via `abs_le`/`le_abs_self`). -/
theorem leafL1_minimizes (G H lam alpha w : ℚ) (hc : 0 < H + lam) (ha : 0 ≤ alpha) :
    obj G H lam alpha (leafL1 G H lam alpha) ≤ obj G H lam alpha w := by
  unfold obj leafL1
  rcases lt_trichotomy G alpha with hGa | hGa | hGa
  · -- G < alpha: could be the `G < -alpha` branch or the `else 0` branch
    rcases lt_or_ge G (-alpha) with hGn | hGn
    · -- G < -alpha branch: w* = -(G+alpha)/(H+lam) > 0
      simp only [if_neg (not_lt.mpr hGa.le), if_pos hGn]
      have hw : -(G + alpha) / (H + lam) * (H + lam) = -(G + alpha) := by field_simp
      have hwstar_pos : 0 < -(G + alpha) / (H + lam) := div_pos (by linarith) hc
      rw [abs_of_pos hwstar_pos]
      rcases le_total (0:ℚ) w with hw0 | hw0
      · rw [abs_of_nonneg hw0]
        nlinarith [sq_nonneg (w - (-(G + alpha) / (H + lam))), hw, mul_pos hc hc]
      · rw [abs_of_nonpos hw0]
        nlinarith [sq_nonneg (w - (-(G + alpha) / (H + lam))), hw, mul_pos hc hc,
          mul_nonneg ha (neg_nonneg.mpr hw0)]
    · -- -alpha ≤ G < alpha: the `else 0` branch, w* = 0
      simp only [if_neg (not_lt.mpr hGa.le), if_neg (not_lt.mpr hGn)]
      simp only [mul_zero, zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
        add_zero, abs_zero]
      rcases le_total (0:ℚ) w with hw0 | hw0
      · rw [abs_of_nonneg hw0]
        nlinarith [sq_nonneg w, mul_nonneg (sub_nonneg.mpr hGa.le) hw0]
      · rw [abs_of_nonpos hw0]
        nlinarith [sq_nonneg w, mul_nonneg (by linarith : (0:ℚ) ≤ alpha + G) (neg_nonneg.mpr hw0)]
  · -- G = alpha: the `else 0` branch (boundary, not the `>` branch since `G > alpha` is false)
    have hGgt : ¬ G > alpha := by linarith
    simp only [if_neg hGgt]
    have hGn : ¬ G < -alpha := by linarith
    simp only [if_neg hGn, mul_zero, zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
      add_zero, abs_zero]
    rcases le_total (0:ℚ) w with hw0 | hw0
    · rw [abs_of_nonneg hw0]; nlinarith [sq_nonneg w, hGa]
    · rw [abs_of_nonpos hw0]; nlinarith [sq_nonneg w, hGa, mul_nonneg ha (neg_nonneg.mpr hw0)]
  · -- G > alpha branch: w* = -(G-alpha)/(H+lam) < 0
    simp only [if_pos hGa]
    have hw : -(G - alpha) / (H + lam) * (H + lam) = -(G - alpha) := by field_simp
    have hwstar_neg : -(G - alpha) / (H + lam) < 0 := div_neg_of_neg_of_pos (by linarith) hc
    rw [abs_of_neg hwstar_neg]
    rcases le_total (0:ℚ) w with hw0 | hw0
    · rw [abs_of_nonneg hw0]
      nlinarith [sq_nonneg (w - (-(G - alpha) / (H + lam))), hw, mul_pos hc hc,
        mul_nonneg (by linarith : (0:ℚ) ≤ alpha) hw0]
    · rw [abs_of_nonpos hw0]
      nlinarith [sq_nonneg (w - (-(G - alpha) / (H + lam))), hw, mul_pos hc hc]

-- ═══════════════════════════════════════════════════════════════════
-- §2. CATEGORICAL TARGET STATISTIC — CatBoost's ordered TS, the shifted-ridge mean
-- ═══════════════════════════════════════════════════════════════════
-- CatBoost's target statistic for a category (its core distinguishing feature) is
-- `(Σy + prior·a) / (count + a)` — a Bayesian-smoothed mean shrinking toward `prior` with
-- strength `a`. This is the same `aAdd`-accumulate + one division shape as the leaf value, at a
-- different accumulator: `(Σ(y - prior), count)` shifted back by `prior`. Proved directly (a
-- standalone 1-D ridge, not imported from `TrainingCollapse.scalarNewtonHead` since this package
-- has no cross-repo dependency on `sanguine-refound-s`).
--
-- `count` is `ℚ`, not `ℕ`: the direct CatBoost reading is a literal row count, but boostfold's use
-- (`remap_categorical_bins`) ranks categories by their per-round `(Σgrad, Σhess)` ledger, where
-- `Σhess` (a real-valued weight sum, `n` for squared error but not in general) IS the "count" —
-- the same generalization `TrainingCollapse §9`'s weighted fold already makes for the leaf value.
-- The completion-of-square proof is unchanged: it only ever uses `count + a > 0`, never that
-- `count` is a natural number.

/-- The 1-D shrinkage objective a category's target statistic minimizes: fit a constant `w` to
    `count` observations (or total weight `count`) of value `y` on average, regularized toward
    `prior` with strength `a`. -/
def catObj (sumY count prior a w : ℚ) : ℚ :=
  count * w ^ 2 - 2 * sumY * w + a * (w - prior) ^ 2

/-- **The categorical target statistic — the closed form.** `(Σy + prior·a) / (count + a)`. -/
def catTargetStat (sumY count prior a : ℚ) : ℚ :=
  (sumY + prior * a) / (count + a)

/-- **`catTargetStat` is the global minimizer of `catObj`.** For `count + a > 0`, the shrunk mean
    beats every candidate `w` — completion of square on the sum of two quadratics (the data term
    and the prior term), the same shape as `TrainingCollapse.qform_completion`, at `d=1`. -/
theorem catTargetStat_minimizes (sumY count prior a w : ℚ)
    (hc : 0 < count + a) :
    catObj sumY count prior a (catTargetStat sumY count prior a)
      ≤ catObj sumY count prior a w := by
  have hne : count + a ≠ 0 := hc.ne'
  have key : catObj sumY count prior a w
      - catObj sumY count prior a (catTargetStat sumY count prior a)
      = ((count : ℚ) + a) * (w - catTargetStat sumY count prior a) ^ 2 := by
    unfold catObj catTargetStat
    field_simp
    ring
  have hnn : 0 ≤ ((count : ℚ) + a) * (w - catTargetStat sumY count prior a) ^ 2 :=
    mul_nonneg hc.le (sq_nonneg _)
  linarith [key, hnn]

-- ═══════════════════════════════════════════════════════════════════
-- §3. MISSING-VALUE DEFAULT DIRECTION — a 2-way `tMax` over candidate routings
-- ═══════════════════════════════════════════════════════════════════
-- XGBoost/LightGBM's missing-value handling: at a candidate split, route the rows with a missing
-- feature value to WHICHEVER side gives more gain -- `tMax` over exactly two candidates (send-left,
-- send-right), not a new mechanism. `best_split`/`best_feature_split` are already a `tMax`-shaped
-- fold over candidate cuts (`best_feature_split`'s `.fold` in `boostfold/src/lib.rs`); missing-value
-- routing is the same fold with the candidate set widened from "which bin" to "which bin, and which
-- side does missing go". Implemented directly in Rust (`best_split_with_missing`) rather than a
-- separate Lean theorem: the "compare 2 candidates, take the max" content is exactly `Op.tMax`'s own
-- semantics (`throne_is_max_merge`, `Op.lean`) applied to 2 elements, not a new closed form to prove.

end HashTrinity.BoostOps
