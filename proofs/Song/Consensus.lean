/-
 * Song / Consensus -- the dual-engine verdict: the two faces of the ONE cell (memorize + generalize)
 * and the NB collapse between them. This is NOT a legacy "TabPFN + CatBoost ensemble"; it is the
 * trinity applied to a prediction, bridging `Tabular` (the TFM face) and `Boost` (the GBM face):
 *
 *   B    memorize   -- the exact coordinate x=B/U   (Tabular.rate, the hashmap face; DENSE)
 *   B/U  generalize -- the boosted / attended read   (Boost.leaf / Tabular.attend; SPARSE)
 *   NB   consensus  -- the RESIDUAL between them: agreement = the collapse to a point (CERTAIN and
 *                     deterministic); divergence = the LOCATED flaw ("the break is the measurement",
 *                     mirroring Web.encircle: the joint residual is 0 iff every node is at its floor)
 *                     -> route the sample to the deterministic fallback.
 *
 * The two production risks are the two faces' failure modes; the consensus is the cure:
 *   Risk A (GBM flat extrapolation) = throne homogeneity -- the Boost leaf is constant past its
 *     splits, so the consensus flags where the manifold face diverges from that flat (OOD located).
 *   Risk B (TFM context drift) = killed by the consensus -- on the agreement region the verdict is
 *     the memorize face, INDEPENDENT of the drifting generalize context (`dualEngine_drift_free`).
 *
 * Both faces are x=B/U on the SAME grid: `Tabular.TCell = Boost.GH = ℤ×ℤ`. Pure Lean, no Mathlib/
 * Batteries, no sorry/axiom; `omega` discharges the arithmetic.
 -/

import Song.Tabular
import Song.Boost
import Song.Web

namespace Song.Consensus

open Song

/-- Both engines speak x=B/U on the integer grid: a prediction is `(num, den)` = boundary/drag. -/
abbrev Pred := Int × Int   -- = Tabular.TCell = Boost.GH

/-- **The two faces are exactly Tabular's rate and Boost's leaf** -- one cell read two ways, on the
    shared ℤ×ℤ grid. The dual engine is not two models; it is the trinity's B and B/U faces. -/
theorem faces_are_tabular_and_boost (c gh : Int × Int) (lam : Int) :
    Tabular.rate c = c ∧ Boost.leaf gh lam = (-gh.1, gh.2 + lam) := ⟨rfl, rfl⟩

/-- The cross-difference of two ratios (integer-exact, no division): `a.1·b.2 − b.1·a.2`, the
    numerator of `a.1/a.2 − b.1/b.2`. This is the consensus RESIDUAL; zero iff the ratios are equal. -/
def crossDiff (a b : Pred) : Int := a.1 * b.2 - b.1 * a.2

/-- **The residual is zero iff the two faces collapse to one ratio** -- the exact agreement point,
    the certain answer (the two-node case of Web.encircle's floor). -/
theorem crossDiff_zero_iff (a b : Pred) : crossDiff a b = 0 ↔ a.1 * b.2 = b.1 * a.2 := by
  unfold crossDiff; omega

/-- The engines AGREE when the residual is within ε (= `epsN/epsD`), cross-multiplied so the test is
    exact on the grid: `|residual|·epsD ≤ epsN·|den_a·den_b|`. -/
def agree (a b : Pred) (epsN epsD : Nat) : Bool :=
  decide ((crossDiff a b).natAbs * epsD ≤ epsN * (a.2 * b.2).natAbs)

/-- **Equal ratios always agree** -- the collapse point sits inside every ε-ball, even `epsN = 0`. -/
theorem agree_of_equal (a b : Pred) (epsN epsD : Nat) (h : a.1 * b.2 = b.1 * a.2) :
    agree a b epsN epsD = true := by
  unfold agree
  have h0 : crossDiff a b = 0 := by unfold crossDiff; omega
  rw [h0]; simp

/-- **The dual-engine verdict.** Route by density (the select face: dense → memorize `m`, sparse →
    generalize `g`), then the consensus gate: agree → the routed answer (CERTAIN); diverge → the
    fallback + the located-flaw flag (the NB break). -/
def dualEngine (m g : Pred) (dense : Bool) (epsN epsD : Nat) (fb : Pred) : Pred × Bool :=
  let primary := if dense then m else g
  if agree m g epsN epsD then (primary, true) else (fb, false)

/-- **Certain on agreement** -- the verdict is the routed answer, flagged certain. -/
theorem dualEngine_certain (m g : Pred) (dense : Bool) (epsN epsD : Nat) (fb : Pred)
    (h : agree m g epsN epsD = true) :
    dualEngine m g dense epsN epsD fb = ((if dense then m else g), true) := by
  simp [dualEngine, h]

/-- **Located flaw on divergence** -- the verdict is the fallback, flagged high-variance. The break
    IS the measurement (the NB face): a diverging pair is exactly the OOD / high-variance sample. -/
theorem dualEngine_flags (m g : Pred) (dense : Bool) (epsN epsD : Nat) (fb : Pred)
    (h : agree m g epsN epsD = false) :
    dualEngine m g dense epsN epsD fb = (fb, false) := by
  simp [dualEngine, h]

/-- **Risk B (context drift) killed.** On the agreement region the verdict is drift-FREE: two
    different generalize contexts `g, g'` that each agree with the dense memorize face `m` yield the
    IDENTICAL verdict `m`. The transformer's context-dependence cannot move a consensus answer. -/
theorem dualEngine_drift_free (m g g' : Pred) (epsN epsD : Nat) (fb : Pred)
    (h : agree m g epsN epsD = true) (h' : agree m g' epsN epsD = true) :
    (dualEngine m g true epsN epsD fb).1 = (dualEngine m g' true epsN epsD fb).1 := by
  simp [dualEngine, h, h']

/-- **Exact-collapse verdict** -- when the two faces produce the SAME ratio the dual engine is
    certain and returns the routed answer, for any tolerance. The zero-residual collapse. -/
theorem dualEngine_exact (m g : Pred) (dense : Bool) (epsN epsD : Nat) (fb : Pred)
    (h : m.1 * g.2 = g.1 * m.2) :
    dualEngine m g dense epsN epsD fb = ((if dense then m else g), true) :=
  dualEngine_certain m g dense epsN epsD fb (agree_of_equal m g epsN epsD h)

-- ── the batch collapses at once: Web.encircle at the consensus residual ──

/-- The summed consensus residual over a batch of (memorize, generalize) pairs. -/
def batchResidual (ps : List (Pred × Pred)) : Nat :=
  ps.foldr (fun p acc => (crossDiff p.1 p.2).natAbs + acc) 0

/-- **The batch is certain iff EVERY pair agrees exactly** -- the whole batch collapses together, or
    the diverging sample is located. This is `Web.encircle` (`preduce = 0 ↔ ∀ node at floor`) at the
    consensus residual: no per-sample scan is needed to certify a batch, and a single divergence is
    pinpointed by the same reduce. -/
theorem batch_certain_iff (ps : List (Pred × Pred)) :
    batchResidual ps = 0 ↔ ∀ p ∈ ps, crossDiff p.1 p.2 = 0 := by
  induction ps with
  | nil => simp [batchResidual]
  | cons a t ih =>
    show (crossDiff a.1 a.2).natAbs + batchResidual t = 0 ↔ _
    rw [Nat.add_eq_zero_iff, Int.natAbs_eq_zero, ih]
    constructor
    · rintro ⟨ha, ht⟩ p hp
      rcases List.mem_cons.mp hp with h | h
      · subst h; exact ha
      · exact ht p h
    · intro h
      exact ⟨h a (List.mem_cons.mpr (Or.inl rfl)),
             fun p hp => h p (List.mem_cons.mpr (Or.inr hp))⟩

-- ── gates ──
-- equal ratios (1/2 = 2/4) → residual 0 → agree at any tolerance.
#guard crossDiff (1, 2) (2, 4) == 0
#guard agree (1, 2) (2, 4) 0 1 == true
-- close ratios within ε = 1/10 (0.5 vs 0.6): |5−6|·10 = 10 ≤ 1·|2·5| = 10 → agree.
#guard agree (1, 2) (3, 5) 1 10 == true
-- far ratios (0.5 vs 0.9): |10−18|·10 = 80 ≤ 1·20 = 20 is false → diverge.
#guard agree (1, 2) (9, 10) 1 10 == false
-- dense + agree → the memorize face, certain.
#guard dualEngine (1, 2) (2, 4) true 0 1 (0, 1) == ((1, 2), true)
-- sparse + agree → the generalize face, certain.
#guard dualEngine (1, 2) (2, 4) false 0 1 (0, 1) == ((2, 4), true)
-- diverge → the fallback, flagged (the located flaw).
#guard dualEngine (1, 2) (9, 10) true 1 10 (0, 1) == ((0, 1), false)
-- a batch of agreeing pairs certifies at once; one diverging pair breaks the batch residual.
#guard batchResidual [((1, 2), (2, 4)), ((3, 5), (6, 10))] == 0
#guard batchResidual [((1, 2), (2, 4)), ((1, 2), (9, 10))] != 0

end Song.Consensus
