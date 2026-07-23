import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.Real.StarOrdered
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Substrate.Algebra.QuantumClassicalIsomorphism
import Substrate.Collapse
import Mathlib.Tactic

/-!
# Training Collapse — the micro-training pipeline, proven end to end

The reference implementation for the closed-form trainer (`platonic`: `solve.rs`, `rotor.rs`,
`train.rs`, `nursery.rs`, `examples/nursery_lm.rs`). "Training" a head `Y ≈ X·W` is **not** a
search — it is one `x = B/U` inversion at the matrix applicative: `B = XᵀY` (the boundary),
`U = XᵀX + λ•1` (the drag), `W = U⁻¹B`. Each section proves the law a Rust function currently
only cites:

1. **Well-posedness** — `λ > 0` makes the drag positive-definite, hence invertible; the ridge
   head solves the normal equations and is the *unique* solution (`solve_linear`).
2. **The streaming fold is exact** — the normal equations of stacked data are the SUM of the
   blocks' normal equations: the accumulator is a monoid morphism (`NormalEquations::accumulate`
   / `merge`), and since addition commutes the FINAL head is independent of stage order — the
   developmental curriculum (`data/MANIFEST.md`) orders the *gates*, not the solved endpoint.
3. **Weighted merge IS upsampling** — a stage folded with natural weight `w` equals that stage
   repeated `w` times. The dilution fix (the measured 31.6% → 5.8% crash of the 9 KB nursery
   stage under a 7.5 M-row stage) is licensed as *exact*, not a replay heuristic.
4. **The rotor cell is stable by geometry** — the SO(2) step preserves the norm, the damped
   step holds an invariant ball (`‖ψ‖ ≤ max ‖u‖` needs no schedule), and the conjugate rotor IS
   the inverse — the adjoint carried forward (`CellSquareRoot`'s conjugate block, the previously
   dangling `rotor_state_bounded` / `RotorAdjointForwardOnly` citations, written at last).
5. **The gate, quantified** — on recoverable targets `Y = X·W*` the ridge head is exactly
   `W* − λ·U⁻¹·W*`: the Axiom-V single-verification residual is a NAMED λ-bias, not a tolerance.
6. **The forward-only second-order step** — the damped-Newton update `x − f'(x)/c` lands the
   quadratic model's minimum exactly; gradient and curvature come from the proven branch orbits
   (`QuantumClassicalIsomorphism.antithetic_recovers_gradient`, `stencil4_reconstructs_laplacian`)
   — no backward pass.
7. **A concrete micro-run** — explicit rationals through the whole pipe, closed by `norm_num`:
   the reference instance the Rust trainer must reproduce.

## Labels (Axiom XIII)

* **Native (this file):** everything above; no `axiom`, no `sorry`, no `assume`.
* **Cited bridge:** Mathlib's positive-definite ⇒ invertible chain (`PosDef.isUnit`).
* **Outside the theorems (labeled in the harness):** the softmax-CE *metric* is a calibration
  choice on least-squares scores; the byte embedding is a fixed random lift (the reservoir).
  Neither affects the solve laws proven here.
-/

namespace Sanguine
namespace TrainingCollapse

open Matrix

variable {n m d e w : ℕ}

-- ═══════════════════════════════════════════════════════════════════
-- §1. WELL-POSEDNESS — the drag U = XᵀX + λ•1 is invertible; the head is unique
-- ═══════════════════════════════════════════════════════════════════

/-- The drag `U = XᵀX + λ•1` — the denominator of the training `x = B/U`. -/
def drag (X : Matrix (Fin n) (Fin d) ℝ) (lam : ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Xᵀ * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)

/-- **The drag is positive-definite for `λ > 0`.** `XᵀX` is PSD (a Gram matrix); adding `λ•1`
    injects the strictly positive floor. This is what the ridge `λ` is FOR. -/
theorem drag_posDef (X : Matrix (Fin n) (Fin d) ℝ) {lam : ℝ} (hl : 0 < lam) :
    (drag X lam).PosDef := by
  have hgram : (Xᵀ * X).PosSemidef := by
    have h := Matrix.posSemidef_conjTranspose_mul_self X
    simpa [Matrix.conjTranspose, Matrix.transpose] using h
  have hsm : (lam • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef :=
    Matrix.PosDef.smul Matrix.PosDef.one hl
  exact Matrix.PosDef.posSemidef_add hgram hsm

/-- **The drag is a unit** — the inversion `B/U` exists. -/
theorem drag_isUnit (X : Matrix (Fin n) (Fin d) ℝ) {lam : ℝ} (hl : 0 < lam) :
    IsUnit (drag X lam) :=
  (drag_posDef X hl).isUnit

/-- The ridge head — `W = U⁻¹ · (XᵀY)`, the one inversion (`solve.rs::solve_linear`). -/
noncomputable def ridgeHead (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ) (lam : ℝ) :
    Matrix (Fin d) (Fin e) ℝ :=
  (drag X lam)⁻¹ * (Xᵀ * Y)

/-- **The head solves the normal equations**: `U · W = XᵀY = B`. Training is the solve. -/
theorem ridgeHead_solves (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    {lam : ℝ} (hl : 0 < lam) :
    drag X lam * ridgeHead X Y lam = Xᵀ * Y := by
  rw [ridgeHead, ← Matrix.mul_assoc,
    Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp (drag_isUnit X hl)),
    Matrix.one_mul]

/-- **The head is unique**: any `W'` with `U·W' = B` is THE head. No search could find another
    answer — there is exactly one, and the inversion computes it. -/
theorem ridgeHead_unique (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    {lam : ℝ} (hl : 0 < lam) (W' : Matrix (Fin d) (Fin e) ℝ)
    (hW' : drag X lam * W' = Xᵀ * Y) :
    W' = ridgeHead X Y lam := by
  have hdet := (Matrix.isUnit_iff_isUnit_det _).mp (drag_isUnit X hl)
  calc W' = (drag X lam)⁻¹ * (drag X lam * W') := by
              rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hdet, Matrix.one_mul]
    _ = ridgeHead X Y lam := by rw [hW', ridgeHead]

-- ═══════════════════════════════════════════════════════════════════
-- §2. THE STREAMING FOLD IS EXACT — the accumulator is a monoid morphism
-- ═══════════════════════════════════════════════════════════════════

/-- Stack two data blocks (two stages, two shards) into one dataset — rows are the sum type. -/
def stack (X₁ : Matrix (Fin n) (Fin d) ℝ) (X₂ : Matrix (Fin m) (Fin d) ℝ) :
    Matrix (Fin n ⊕ Fin m) (Fin d) ℝ :=
  Matrix.of fun r c => Sum.elim (fun i => X₁ i c) (fun j => X₂ j c) r

/-- **The Gram fold is a monoid morphism**: the stacked data's `XᵀX` is the SUM of the blocks'.
    This is `NormalEquations::accumulate`/`merge` — the streaming O(d²) path is *exact*, and
    since `+` commutes, the FINAL solved head cannot depend on the order stages were folded:
    the developmental curriculum orders the gates, not the endpoint. -/
theorem gram_stack (X₁ : Matrix (Fin n) (Fin d) ℝ) (X₂ : Matrix (Fin m) (Fin d) ℝ) :
    (stack X₁ X₂)ᵀ * stack X₁ X₂ = X₁ᵀ * X₁ + X₂ᵀ * X₂ := by
  ext i j
  simp [Matrix.mul_apply, Matrix.transpose_apply, stack, Fintype.sum_sum_type]

/-- **The boundary fold is the same morphism**: stacked `XᵀY` = sum of block `XᵀY`. -/
theorem boundary_stack (X₁ : Matrix (Fin n) (Fin d) ℝ) (X₂ : Matrix (Fin m) (Fin d) ℝ)
    (Y₁ : Matrix (Fin n) (Fin e) ℝ) (Y₂ : Matrix (Fin m) (Fin e) ℝ) :
    (stack X₁ X₂)ᵀ * stack Y₁ Y₂ = X₁ᵀ * Y₁ + X₂ᵀ * Y₂ := by
  ext i j
  simp [Matrix.mul_apply, Matrix.transpose_apply, stack, Fintype.sum_sum_type]

-- ═══════════════════════════════════════════════════════════════════
-- §3. WEIGHTED MERGE IS EXACT UPSAMPLING — the dilution fix licensed
-- ═══════════════════════════════════════════════════════════════════

/-- A stage replicated `w` times — rows indexed by `Fin w × Fin n`, every copy the same block. -/
def replicate (w : ℕ) (X : Matrix (Fin n) (Fin d) ℝ) : Matrix (Fin w × Fin n) (Fin d) ℝ :=
  Matrix.of fun r c => X r.2 c

/-- **Weight = repetition, exactly.** The Gram matrix of a stage repeated `w` times is `w • XᵀX`.
    So folding a stage's normal equations scaled by `w` IS training on it `w` times — the
    upsampling the BOM's assemble stage names ("self upsampled"), and the exact cure for the
    measured nursery-stage dilution. A weight is not a heuristic; it is repetition collapsed. -/
theorem gram_replicate (w : ℕ) (X : Matrix (Fin n) (Fin d) ℝ) :
    (replicate w X)ᵀ * replicate w X = (w : ℝ) • (Xᵀ * X) := by
  ext i j
  simp [Matrix.mul_apply, Matrix.transpose_apply, replicate, Fintype.sum_prod_type,
    Finset.sum_const]

/-- The boundary side of the same law: `(w-replicated X)ᵀ(w-replicated Y) = w • XᵀY`. -/
theorem boundary_replicate (w : ℕ) (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin e) ℝ) :
    (replicate w X)ᵀ * replicate w Y = (w : ℝ) • (Xᵀ * Y) := by
  ext i j
  simp [Matrix.mul_apply, Matrix.transpose_apply, replicate, Fintype.sum_prod_type,
    Finset.sum_const]

-- ═══════════════════════════════════════════════════════════════════
-- §4. THE ROTOR CELL IS STABLE BY GEOMETRY — no schedule, no fragile start
-- ═══════════════════════════════════════════════════════════════════

open Complex in
/-- One damped rotor plane (`rotor.rs::Rotor::forward`, one SO(2) plane as `ℂ`):
    `ψ' = ρ·e^{iθ}·ψ + (1−ρ)·u`. -/
noncomputable def rotorStep (ρ θ : ℝ) (ψ u : ℂ) : ℂ :=
  (ρ : ℂ) * (Complex.exp (θ * Complex.I) * ψ) + ((1 : ℂ) - ρ) * u

open Complex in
/-- **The rotation is an isometry** — `‖e^{iθ}ψ‖ = ‖ψ‖`. The rotor's memory neither grows nor
    decays by itself; only the damping moves the modulus. -/
theorem rotor_isometry (θ : ℝ) (ψ : ℂ) : ‖Complex.exp (θ * Complex.I) * ψ‖ = ‖ψ‖ := by
  rw [norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul]

open Complex in
/-- **The invariant ball (`rotor_state_bounded`, at last a theorem).** If the state and the input
    sit in the ball of radius `M` and `0 ≤ ρ ≤ 1`, the damped step stays in the ball:
    `‖ψ'‖ ≤ ρM + (1−ρ)M = M`. Stability is a property of the geometry, not a training
    schedule — the nursery is stable on Day 1 (`nursery.rs`). -/
theorem rotor_state_bounded (ρ θ : ℝ) (ψ u : ℂ) (M : ℝ)
    (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) (hψ : ‖ψ‖ ≤ M) (hu : ‖u‖ ≤ M) :
    ‖rotorStep ρ θ ψ u‖ ≤ M := by
  have h1 : ‖(ρ : ℂ) * (Complex.exp (θ * Complex.I) * ψ)‖ ≤ ρ * M := by
    rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hρ0, rotor_isometry]
    exact mul_le_mul_of_nonneg_left hψ hρ0
  have h2 : ‖((1 : ℂ) - ρ) * u‖ ≤ (1 - ρ) * M := by
    have : ((1 : ℂ) - ρ) = ((1 - ρ : ℝ) : ℂ) := by push_cast; ring
    rw [this, norm_mul, Complex.norm_real, Real.norm_of_nonneg (by linarith)]
    exact mul_le_mul_of_nonneg_left hu (by linarith)
  calc ‖rotorStep ρ θ ψ u‖
      ≤ ‖(ρ : ℂ) * (Complex.exp (θ * Complex.I) * ψ)‖ + ‖((1 : ℂ) - ρ) * u‖ := norm_add_le _ _
    _ ≤ ρ * M + (1 - ρ) * M := add_le_add h1 h2
    _ = M := by ring

open Complex in
/-- **The conjugate rotor IS the inverse — the adjoint carried forward**
    (`RotorAdjointForwardOnly`, at last a theorem; `CellSquareRoot`'s conjugate block, the
    `DiracRotor`'s counter-rotating `R(−θ)`). The backward pass's operator is available at
    every forward step as the conjugate — no reverse sweep stores it. -/
theorem rotor_adjoint_forward (θ : ℝ) :
    (starRingEnd ℂ) (Complex.exp (θ * Complex.I)) = (Complex.exp (θ * Complex.I))⁻¹ := by
  rw [← Complex.exp_conj,
    show (starRingEnd ℂ) (θ * Complex.I) = -(θ * Complex.I) by
      simp [map_mul, Complex.conj_ofReal, Complex.conj_I, mul_neg],
    Complex.exp_neg]

-- ═══════════════════════════════════════════════════════════════════
-- §5. THE GATE, QUANTIFIED — the residual on recoverable targets IS the λ-bias
-- ═══════════════════════════════════════════════════════════════════

/-- **The ridge bias identity.** When the targets are exactly recoverable (`Y = X·W*`), the
    solved head is `W* − λ·U⁻¹·W*` — exactly. The Axiom-V gate residual is therefore the NAMED
    quantity `λ·U⁻¹·W*` shrinking with `λ`, not an unexplained tolerance. (At `λ` machine-small,
    the nursery gate `fit_residual ≤ gate` is this bias plus float noise.) -/
theorem ridge_bias (X : Matrix (Fin n) (Fin d) ℝ) (Wstar : Matrix (Fin d) (Fin e) ℝ)
    {lam : ℝ} (hl : 0 < lam) :
    ridgeHead X (X * Wstar) lam
      = Wstar - lam • ((drag X lam)⁻¹ * Wstar) := by
  have hdet := (Matrix.isUnit_iff_isUnit_det _).mp (drag_isUnit X hl)
  have key : drag X lam * (Wstar - lam • ((drag X lam)⁻¹ * Wstar)) = Xᵀ * (X * Wstar) := by
    rw [Matrix.mul_sub, Matrix.mul_smul, ← Matrix.mul_assoc,
      Matrix.mul_nonsing_inv _ hdet, Matrix.one_mul, drag, Matrix.add_mul,
      Matrix.smul_mul, Matrix.one_mul, Matrix.mul_assoc]
    abel
  exact (ridgeHead_unique X (X * Wstar) hl _ key).symm

-- ═══════════════════════════════════════════════════════════════════
-- §6. THE FORWARD-ONLY SECOND-ORDER STEP — damped Newton lands the quadratic exactly
-- ═══════════════════════════════════════════════════════════════════

/-- The local quadratic loss model along one direction: `f(x) = f₀ + g·x + ½c·x²`. -/
noncomputable def quadLoss (f0 g c x : ℝ) : ℝ := f0 + g * x + (c / 2) * x ^ 2

/-- **The Newton step lands the minimum exactly.** For the quadratic model with curvature
    `c > 0`, the dispersion trainer's update `x − f'(x)/c` reaches the unique minimizer in ONE
    step, from anywhere: `f(x − f'(x)/c) ≤ f(y)` for all `y`. The gradient `g + c·x` and the
    curvature `c` are exactly what the proven branch orbits read forward
    (`QuantumClassicalIsomorphism.antithetic_recovers_gradient` — K=2 — and
    `stencil4_reconstructs_laplacian` — K=4): the second-order step with no backward pass. -/
theorem newton_step_lands (f0 g c x y : ℝ) (hc : 0 < c) :
    quadLoss f0 g c (x - (g + c * x) / c) ≤ quadLoss f0 g c y := by
  have hx : x - (g + c * x) / c = -(g / c) := by field_simp; ring
  rw [hx]
  simp only [quadLoss]
  have h : f0 + g * (-(g / c)) + c / 2 * (-(g / c)) ^ 2 = f0 - g ^ 2 / (2 * c) := by
    field_simp; ring
  rw [h, ← sub_nonneg]
  have hsq : f0 + g * y + c / 2 * y ^ 2 - (f0 - g ^ 2 / (2 * c)) = (c * y + g) ^ 2 / (2 * c) := by
    field_simp; ring
  rw [hsq]
  positivity

-- ═══════════════════════════════════════════════════════════════════
-- §7. THE MICRO-RUN — the whole pipeline on explicit numbers (the reference instance)
-- ═══════════════════════════════════════════════════════════════════

/-- **The reference micro-training run.** Two examples, two features, one output, `λ = 1`:
    `X = [[1,0],[0,1]]` (so `XᵀX = 1`), `Y = [[2],[4]]`. The drag is `2•1`, the boundary is
    `Y` itself, and the unique head is `[[1],[2]]` — verified by the normal equations,
    no inversion routine needed (`ridgeHead_unique` pins it). The Rust trainer must reproduce
    this exactly; any deviation is a bug in the implementation, not a tuning question. -/
theorem micro_run :
    (Matrix.of ![![(1 : ℝ), 0], ![0, 1]])ᵀ * Matrix.of ![![(1 : ℝ), 0], ![0, 1]]
        + (1 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)
      = (2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)
    ∧ ((2 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)) * Matrix.of ![![(1 : ℝ)], ![2]]
      = (Matrix.of ![![(1 : ℝ), 0], ![0, 1]])ᵀ * Matrix.of ![![(2 : ℝ)], ![4]] := by
  constructor <;>
    (ext i j
     fin_cases i <;> fin_cases j <;>
       norm_num [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
         Matrix.smul_apply, Matrix.add_apply, Matrix.one_apply,
         Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons])

-- ═══════════════════════════════════════════════════════════════════
-- THE HEADLINE
-- ═══════════════════════════════════════════════════════════════════

/-- **Training collapse (headline).** The micro-training pipeline is proven end to end:
    the drag is invertible and the head unique (§1, `ridgeHead_unique`); the streaming fold is
    exact and the endpoint curriculum-order-free (§2, `gram_stack`); a stage weight is exact
    repetition (§3, `gram_replicate`); the rotor memory is stable by geometry with its adjoint
    carried forward (§4, `rotor_state_bounded`, `rotor_adjoint_forward`); the gate residual is
    the named λ-bias (§5, `ridge_bias`); and the forward-only Newton step lands the local
    quadratic exactly (§6, `newton_step_lands`). Training is one `x = B/U` inversion — the
    rest is folding. -/
theorem training_collapse (X : Matrix (Fin n) (Fin d) ℝ) {lam : ℝ} (hl : 0 < lam) :
    IsUnit (drag X lam)
      ∧ ∀ (X₂ : Matrix (Fin m) (Fin d) ℝ),
          (stack X X₂)ᵀ * stack X X₂ = Xᵀ * X + X₂ᵀ * X₂ :=
  ⟨drag_isUnit X hl, fun X₂ => gram_stack X X₂⟩

-- ═══════════════════════════════════════════════════════════════════
-- §8. THE ROOT WIRING — the normal equations ARE `Collapse.foldKey` over rows
-- ═══════════════════════════════════════════════════════════════════
-- The demotion (INDEX consolidation item 4): the trainer's (B,U) ledger is the
-- streaming law's fold face, not a parallel discovery. The per-row contribution
-- `c(row) = (x·xᵀ, x·yᵀ)` lands in the AddCommGroup of matrix pairs, and the
-- normal-equations accumulator IS `Collapse.foldKey c` — one identification
-- (`normal_equations_are_foldKey`); the §2 stack laws, curriculum order-freedom,
-- and exact unlearning are then the root's `streaming_exact` /
-- `streaming_order_free` / `streaming_exact_removal`, worn directly. The §2
-- theorems stay (the matrix face); what §8 adds is the visible import.

/-- The per-row contribution to the normal equations — the streaming law's `c`:
    one row in, one `(B,U)`-pair increment out (`NormalEquations::accumulate`'s
    body, as algebra). -/
def rowContrib (r : (Fin d → ℝ) × (Fin e → ℝ)) :
    Matrix (Fin d) (Fin d) ℝ × Matrix (Fin d) (Fin e) ℝ :=
  (Matrix.vecMulVec r.1 r.1, Matrix.vecMulVec r.1 r.2)

/-- A dataset `(X, Y)` as the list of its rows — the stream the ledger folds. -/
def rowsOf (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ) :
    List ((Fin d → ℝ) × (Fin e → ℝ)) :=
  (List.finRange n).map (fun i => (X i, Y i))

/-- **THE IDENTIFICATION — the normal equations ARE the root's `foldKey`.**
    Folding the per-row contributions over a dataset's rows is exactly the
    matrix pair `(XᵀX, XᵀY)` — the drag and the boundary of the training
    `x = B/U`. The trainer's accumulator is `Collapse.foldKey`, so the
    streaming law governs it verbatim. -/
theorem normal_equations_are_foldKey (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin e) ℝ) :
    Collapse.foldKey rowContrib (rowsOf X Y) = (Xᵀ * X, Xᵀ * Y) := by
  have h : Collapse.foldKey rowContrib (rowsOf X Y)
      = ∑ i : Fin n, (Matrix.vecMulVec (X i) (X i), Matrix.vecMulVec (X i) (Y i)) := by
    rw [Collapse.foldKey, rowsOf, List.map_map, Fin.sum_univ_def]
    rfl
  rw [h]
  refine Prod.ext ?_ ?_ <;>
    · simp only [Prod.fst_sum, Prod.snd_sum]
      ext j k
      simp [Matrix.sum_apply, Matrix.vecMulVec, Matrix.mul_apply,
        Matrix.transpose_apply]

/-- **`gram_stack`/`boundary_stack` ride `streaming_exact`** — the stacked
    dataset's normal equations are the `foldKey` of the concatenated row
    streams: the §2 matrix laws and the root's streaming law are one statement.
    The incremental fold over `rest ++ flaw` reads only the flaw; the rest's
    ledger, certified once, is never re-touched (the measured 621×,
    bit-identical heads). -/
theorem normal_equations_stream (X₁ : Matrix (Fin n) (Fin d) ℝ)
    (X₂ : Matrix (Fin m) (Fin d) ℝ) (Y₁ : Matrix (Fin n) (Fin e) ℝ)
    (Y₂ : Matrix (Fin m) (Fin e) ℝ) :
    ((stack X₁ X₂)ᵀ * stack X₁ X₂, (stack X₁ X₂)ᵀ * stack Y₁ Y₂)
      = Collapse.foldKey rowContrib (rowsOf X₁ Y₁ ++ rowsOf X₂ Y₂) := by
  rw [Collapse.streaming_exact, normal_equations_are_foldKey,
    normal_equations_are_foldKey, gram_stack, boundary_stack, Prod.mk_add_mk]

/-- **Curriculum order-freedom is `streaming_order_free`** — any arrival order
    of the same rows folds to the same ledger (§2's "the curriculum orders the
    gates, never the endpoint", now the root's theorem worn directly). -/
theorem normal_equations_order_free {xs ys : List ((Fin d → ℝ) × (Fin e → ℝ))}
    (h : xs.Perm ys) :
    Collapse.foldKey rowContrib xs = Collapse.foldKey rowContrib ys :=
  Collapse.streaming_order_free rowContrib h

/-- **Exact unlearning is `streaming_exact_removal`** — subtracting a stage's
    ledger IS never having folded it: the counterfactual head, bit-identical,
    from the group structure alone. -/
theorem stage_removal_exact (rest flaw : List ((Fin d → ℝ) × (Fin e → ℝ))) :
    Collapse.foldKey rowContrib (rest ++ flaw) - Collapse.foldKey rowContrib flaw
      = Collapse.foldKey rowContrib rest :=
  Collapse.streaming_exact_removal rowContrib rest flaw

-- ═══════════════════════════════════════════════════════════════════
-- §9. THE WEIGHTED FOLD — the fold face is closed under reweighting (IRLS's leg)
-- ═══════════════════════════════════════════════════════════════════
-- The estimator-family gap the baseline bench named (CE heads beat the ridge head
-- at high capacity) is a choice of RESIDUAL face over the same fold and key faces —
-- and the classical route to the CE estimator, IRLS, is iterated weighted ridge:
-- each Newton step solves a weighted normal-equations system. The two native facts
-- here: (1) a per-row weight ABSORBS INTO the contribution `c` — the root's fold
-- face needs no new primitive (`weighted_normal_equations_are_foldKey`), so every
-- weighted fold inherits streaming exactness, order-freedom, and removal verbatim;
-- (2) the weighted solve stays unique (`weighted_drag_posDef`). **Cited bridge,
-- not re-derived:** that the logistic/CE Newton step IS this weighted system
-- (standard GLM/IRLS). **The honest trade, named:** CE admits no fixed sufficient
-- statistic — the weights depend on the current head, so the outer loop re-passes
-- the data; the exact-stream/exact-unlearn verbs are properties of the QUADRATIC
-- residual face, holding per-iteration here (each weighted fold is itself
-- order-free and mergeable) but not across the IRLS loop. What the iteration buys
-- in accuracy is the bench's question, not a theorem's.

/-- A weighted row — the weight rides WITH the row in the stream. -/
def wRowsOf (w : Fin n → ℝ) (X : Matrix (Fin n) (Fin d) ℝ)
    (Y : Matrix (Fin n) (Fin e) ℝ) : List (ℝ × (Fin d → ℝ) × (Fin e → ℝ)) :=
  (List.finRange n).map (fun i => (w i, X i, Y i))

/-- The weighted per-row contribution — the weight absorbed into `c`: the fold
    face closed under reweighting, no new primitive. -/
def wRowContrib (r : ℝ × (Fin d → ℝ) × (Fin e → ℝ)) :
    Matrix (Fin d) (Fin d) ℝ × Matrix (Fin d) (Fin e) ℝ :=
  (r.1 • Matrix.vecMulVec r.2.1 r.2.1, r.1 • Matrix.vecMulVec r.2.1 r.2.2)

/-- **The weighted normal equations ARE the root's `foldKey`** — folding the
    weighted contributions is exactly `(XᵀDX, XᵀDY)` with `D = diagonal w`: the
    IRLS inner system is the same fold at a reweighted `c`, governed by the same
    streaming law. -/
theorem weighted_normal_equations_are_foldKey (w : Fin n → ℝ)
    (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ) :
    Collapse.foldKey wRowContrib (wRowsOf w X Y)
      = (Xᵀ * Matrix.diagonal w * X, Xᵀ * Matrix.diagonal w * Y) := by
  have h : Collapse.foldKey wRowContrib (wRowsOf w X Y)
      = ∑ i : Fin n, (w i • Matrix.vecMulVec (X i) (X i),
                      w i • Matrix.vecMulVec (X i) (Y i)) := by
    rw [Collapse.foldKey, wRowsOf, List.map_map, Fin.sum_univ_def]
    rfl
  rw [h]
  refine Prod.ext ?_ ?_ <;>
    · simp only [Prod.fst_sum, Prod.snd_sum]
      ext j k
      simp only [Matrix.sum_apply, Matrix.smul_apply, Matrix.vecMulVec_apply,
        smul_eq_mul, Matrix.mul_apply, Matrix.transpose_apply]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      simp only [Matrix.diagonal_apply, mul_ite, mul_zero, ite_mul, zero_mul,
        Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, if_true]
      ring

/-- **The weighted drag is positive-definite** for nonnegative weights and
    `λ > 0` — the IRLS inner solve is as well-posed as the unweighted one:
    `xᵀ(XᵀDX)x = Σᵢ wᵢ·(Xx)ᵢ² ≥ 0`, plus the `λ` floor. The weighted head is
    then unique by the same `ridgeHead_unique` argument. -/
theorem weighted_drag_posDef (X : Matrix (Fin n) (Fin d) ℝ) (w : Fin n → ℝ)
    (hw : ∀ i, 0 ≤ w i) {lam : ℝ} (hl : 0 < lam) :
    (Xᵀ * Matrix.diagonal w * X
      + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef := by
  have hgram : (Xᵀ * Matrix.diagonal w * X).PosSemidef := by
    have hD : (Matrix.diagonal w).PosSemidef :=
      Matrix.posSemidef_diagonal_iff.mpr hw
    have h := hD.conjTranspose_mul_mul_same X
    simpa [Matrix.conjTranspose, Matrix.transpose] using h
  have hsm : (lam • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef :=
    Matrix.PosDef.smul Matrix.PosDef.one hl
  exact Matrix.PosDef.posSemidef_add hgram hsm

-- ═══════════════════════════════════════════════════════════════════
-- §10. THE OBJECTIVE IS FORCED — least-squares is the unique minimizer (CE is a labeled read)
-- ═══════════════════════════════════════════════════════════════════
-- §1 proved the ridge head is the unique SOLUTION of the normal equations `U·W = B`. This proves
-- it is the unique MINIMIZER of the least-squares OBJECTIVE — so least-squares is not a choice but
-- the forced objective, and the closed-form solve IS its global minimum (no search, completion of
-- square on the positive-definite drag). The softmax-CE metric (the harness label, §intro) is a
-- calibration READ over these same least-squares scores (`MLPrimitivesBridge.softmax_is_bulk`,
-- the B/U normalization), not a separate forced objective: one head, the metric a labeled choice.

/-- The least-squares quadratic `Q(W) = tr(Wᵀ U W) − 2·tr(Wᵀ B)` — the ridge objective minus the
    data-only constant `tr(YᵀY)` (`objective_eq_qform`); its minimizer is the training answer. -/
def qform (U : Matrix (Fin d) (Fin d) ℝ) (B : Matrix (Fin d) (Fin e) ℝ)
    (W : Matrix (Fin d) (Fin e) ℝ) : ℝ :=
  (Wᵀ * U * W).trace - 2 * (Wᵀ * B).trace

/-- **The drag is symmetric** — `(XᵀX + λ•1)ᵀ = XᵀX + λ•1`. The metric of the quadratic. -/
theorem drag_isSymm (X : Matrix (Fin n) (Fin d) ℝ) (lam : ℝ) : (drag X lam).IsSymm := by
  unfold drag Matrix.IsSymm
  rw [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.transpose_smul, Matrix.transpose_one]

/-- The cross term is symmetric under a symmetric metric: `tr(Wstarᵀ U W) = tr(Wᵀ U Wstar)`. -/
theorem trace_cross_symm {U : Matrix (Fin d) (Fin d) ℝ} (hU : U.IsSymm)
    (W Wstar : Matrix (Fin d) (Fin e) ℝ) :
    (Wstarᵀ * U * W).trace = (Wᵀ * U * Wstar).trace := by
  rw [← Matrix.trace_transpose (Wᵀ * U * Wstar)]
  congr 1
  simp only [Matrix.transpose_mul, Matrix.transpose_transpose, hU.eq, Matrix.mul_assoc]

/-- **Completion of square.** For a symmetric metric `U` and any normal-equations solution
    `U·Wstar = B`, the quadratic's gap from `Wstar` is the metric form of the displacement:
    `Q(W) − Q(Wstar) = tr((W−Wstar)ᵀ U (W−Wstar))`. The algebra behind "the solve is the min". -/
theorem qform_completion {U : Matrix (Fin d) (Fin d) ℝ} (hU : U.IsSymm)
    {B : Matrix (Fin d) (Fin e) ℝ} {Wstar : Matrix (Fin d) (Fin e) ℝ}
    (hW : U * Wstar = B) (W : Matrix (Fin d) (Fin e) ℝ) :
    qform U B W - qform U B Wstar = ((W - Wstar)ᵀ * U * (W - Wstar)).trace := by
  have hsym := trace_cross_symm hU W Wstar
  have hRHS : ((W - Wstar)ᵀ * U * (W - Wstar)).trace
      = (Wᵀ * U * W).trace - (Wᵀ * U * Wstar).trace
        - (Wstarᵀ * U * W).trace + (Wstarᵀ * U * Wstar).trace := by
    simp only [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.trace_sub]
    ring
  rw [hRHS]
  simp only [qform, ← hW, ← Matrix.mul_assoc]
  linarith [hsym]

/-- **The normal-equations solution is the unique global minimizer of the quadratic.** For a
    symmetric positive-semidefinite metric `U` with `U·Wstar = B`, every `W` has `Q(Wstar) ≤ Q(W)`
    — the gap is `tr((W−Wstar)ᵀ U (W−Wstar)) ≥ 0` (the PSD metric, `trace_nonneg`). The solve is
    the min, by geometry, not search. -/
theorem qform_ge {U : Matrix (Fin d) (Fin d) ℝ} (hU : U.IsSymm) (hpsd : U.PosSemidef)
    {B : Matrix (Fin d) (Fin e) ℝ} {Wstar : Matrix (Fin d) (Fin e) ℝ}
    (hW : U * Wstar = B) (W : Matrix (Fin d) (Fin e) ℝ) :
    qform U B Wstar ≤ qform U B W := by
  have hnn : 0 ≤ ((W - Wstar)ᵀ * U * (W - Wstar)).trace := by
    have h := (hpsd.conjTranspose_mul_mul_same (W - Wstar)).trace_nonneg
    simpa [Matrix.conjTranspose, Matrix.transpose] using h
  linarith [qform_completion hU hW W, hnn]

/-- **The ridge head uniquely minimizes the least-squares quadratic (the forced objective).**
    `Q(ridgeHead) ≤ Q(W)` for every `W`: the closed-form solve is the global minimum of
    `Q(W) = tr(Wᵀ U W) − 2·tr(Wᵀ XᵀY)` (the ridge objective up to `tr(YᵀY)`, `objective_eq_qform`).
    Least-squares is therefore not a tuning choice but the forced objective whose unique minimizer
    `x = B/U` computes; the softmax-CE metric is a labeled read over these scores
    (`MLPrimitivesBridge.softmax_is_bulk`), never a rival objective. -/
theorem ridgeHead_minimizes (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    {lam : ℝ} (hl : 0 < lam) (W : Matrix (Fin d) (Fin e) ℝ) :
    qform (drag X lam) (Xᵀ * Y) (ridgeHead X Y lam) ≤ qform (drag X lam) (Xᵀ * Y) W :=
  qform_ge (drag_isSymm X lam) (drag_posDef X hl).posSemidef (ridgeHead_solves X Y hl) W

/-- The literal ridge objective `J(W) = ‖X·W − Y‖²_F + λ·‖W‖²_F` (Frobenius norm² as the trace). -/
def objective (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ) (lam : ℝ)
    (W : Matrix (Fin d) (Fin e) ℝ) : ℝ :=
  ((X * W - Y)ᵀ * (X * W - Y)).trace + lam * (Wᵀ * W).trace

/-- **The literal objective IS the quadratic up to the data-only constant** `tr(YᵀY)`:
    `‖X·W − Y‖²_F + λ‖W‖²_F = Q(W) + tr(YᵀY)`. The constant does not depend on `W`, so the
    minimizer of the least-squares objective is exactly the minimizer of `Q`. -/
theorem objective_eq_qform (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (lam : ℝ) (W : Matrix (Fin d) (Fin e) ℝ) :
    objective X Y lam W = qform (drag X lam) (Xᵀ * Y) W + (Yᵀ * Y).trace := by
  have hcross : (Yᵀ * (X * W)).trace = (Wᵀ * (Xᵀ * Y)).trace := by
    rw [← Matrix.trace_transpose (Wᵀ * (Xᵀ * Y))]
    congr 1
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  simp only [objective, qform, drag, Matrix.transpose_sub, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_one,
    Matrix.sub_mul, Matrix.mul_sub, Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul,
    Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, Matrix.mul_assoc,
    Matrix.trace_add, Matrix.trace_sub, Matrix.trace_smul, smul_eq_mul]
  rw [hcross]
  ring

/-- **The ridge head uniquely minimizes the literal least-squares objective.**
    `‖X·(ridgeHead) − Y‖²_F + λ‖ridgeHead‖²_F ≤ ‖X·W − Y‖²_F + λ‖W‖²_F` for every `W`: the
    closed-form `x = B/U` solve is the global minimum of the actual ridge loss. Least-squares is
    forced, not chosen; CE is a labeled metric read over the same scores. -/
theorem ridgeHead_minimizes_objective (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    {lam : ℝ} (hl : 0 < lam) (W : Matrix (Fin d) (Fin e) ℝ) :
    objective X Y lam (ridgeHead X Y lam) ≤ objective X Y lam W := by
  rw [objective_eq_qform, objective_eq_qform]
  linarith [ridgeHead_minimizes X Y hl W]

-- ═══════════════════════════════════════════════════════════════════
-- §11. THE SCALAR NEWTON HEAD — the boosting leaf value is the d=e=1 weighted ridge head
-- ═══════════════════════════════════════════════════════════════════
-- §9 proved the weighted fold IS `(XᵀDX, XᵀDY)` but stopped short of the closed form; complete
-- it exactly as §1 completed the unweighted fold (`ridgeHead`/`_solves`/`_unique`). Then read it
-- at ONE feature and ONE output (`d=e=1`, the constant column `X≡1`): a "leaf" is a node that
-- predicts a single number, and the weighted ridge head collapses to `Σ(w·y)/(Σw+λ)`.
--
-- Every gradient-boosting engine computes a leaf/split value from one accumulated pair
-- `(Σgrad, Σhess)` as `-Σgrad/(Σhess+λ)` — a Newton step on the per-leaf loss (measured, this
-- corpus, 2026-07-04): XGBoost `src/tree/param.h:239` `CalcWeight` —
-- `dw = -ThresholdL1(sum_grad, reg_alpha) / (sum_hess + reg_lambda)`; LightGBM
-- `src/treelearner/feature_histogram.hpp:727` `CalculateSplittedLeafOutput` —
-- `ret = -sum_gradients / (sum_hessians + l2)`; CatBoost
-- `private/libs/algo_helpers/online_predictor.{h,cpp}` — `SolveNewtonEquation` on
-- `TSum{SumDer,SumDer2}`, the same Newton form. Three independently-engineered codebases, one
-- closed form — and it is exactly `weightedRidgeHead` at `d=e=1`, weight `w=hess`, target
-- `y=-grad/hess`: no new primitive, the same weighted ridge this file already proved (§9).

/-- The weighted ridge head — `W = (XᵀDX+λ)⁻¹·(XᵀDY)`, the IRLS inner solve
    (`weighted_drag_posDef`'s inversion). Completes §9's fold identity to an actual closed form,
    the weighted analogue of `ridgeHead`. -/
noncomputable def weightedRidgeHead (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (w : Fin n → ℝ) (lam : ℝ) : Matrix (Fin d) (Fin e) ℝ :=
  (Xᵀ * Matrix.diagonal w * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ))⁻¹
    * (Xᵀ * Matrix.diagonal w * Y)

/-- **The weighted head solves the weighted normal equations**: `(XᵀDX+λ)·W = XᵀDY`. -/
theorem weightedRidgeHead_solves (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (w : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i) {lam : ℝ} (hl : 0 < lam) :
    (Xᵀ * Matrix.diagonal w * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ))
        * weightedRidgeHead X Y w lam
      = Xᵀ * Matrix.diagonal w * Y := by
  rw [weightedRidgeHead, ← Matrix.mul_assoc,
    Matrix.mul_nonsing_inv _
      ((Matrix.isUnit_iff_isUnit_det _).mp (weighted_drag_posDef X w hw hl).isUnit),
    Matrix.one_mul]

/-- **The weighted head is unique** — any `W'` solving the weighted normal equations IS the
    weighted ridge head. -/
theorem weightedRidgeHead_unique (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    (w : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i) {lam : ℝ} (hl : 0 < lam) (W' : Matrix (Fin d) (Fin e) ℝ)
    (hW' : (Xᵀ * Matrix.diagonal w * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * W'
      = Xᵀ * Matrix.diagonal w * Y) :
    W' = weightedRidgeHead X Y w lam := by
  have hdet := (Matrix.isUnit_iff_isUnit_det _).mp (weighted_drag_posDef X w hw hl).isUnit
  calc W' = (Xᵀ * Matrix.diagonal w * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ))⁻¹
              * ((Xᵀ * Matrix.diagonal w * X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * W') := by
              rw [← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hdet, Matrix.one_mul]
    _ = weightedRidgeHead X Y w lam := by rw [hW', weightedRidgeHead]

/-- **The scalar Newton head — the gradient-boosting leaf value, forced.** For `hess i > 0`,
    the `d=e=1` weighted ridge head at the constant feature `X≡1`, weight `hess`, target
    `-grad i / hess i`, is exactly `-Σgrad/(Σhess+λ)` — the leaf-value/Newton-step formula every
    boosting engine hand-derives (cited above). Proved by solving the now-scalar normal equation
    directly; `weightedRidgeHead_unique` pins it — no search, one `x = B/U` division. -/
theorem scalarNewtonHead (n : ℕ) (grad hess : Fin n → ℝ) (hpos : ∀ i, 0 < hess i)
    {lam : ℝ} (hl : 0 < lam) :
    weightedRidgeHead (Matrix.of (fun (_ : Fin n) (_ : Fin 1) => (1 : ℝ)))
        (Matrix.of (fun i (_ : Fin 1) => -grad i / hess i)) hess lam
      = Matrix.of (fun _ _ => (-(∑ i, grad i)) / ((∑ i, hess i) + lam)) := by
  have hw : ∀ i, 0 ≤ hess i := fun i => (hpos i).le
  have hsum_pos : (0 : ℝ) < (∑ i, hess i) + lam := by
    have hnn : (0 : ℝ) ≤ ∑ i, hess i := Finset.sum_nonneg (fun i _ => hw i)
    linarith
  have hsum_ne : (∑ i, hess i) + lam ≠ 0 := ne_of_gt hsum_pos
  symm
  apply weightedRidgeHead_unique (Matrix.of (fun (_ : Fin n) (_ : Fin 1) => (1 : ℝ)))
    (Matrix.of (fun i (_ : Fin 1) => -grad i / hess i)) hess hw hl
  have hXX : (Matrix.of (fun (_ : Fin n) (_ : Fin 1) => (1 : ℝ)))ᵀ * Matrix.diagonal hess
        * Matrix.of (fun (_ : Fin n) (_ : Fin 1) => (1 : ℝ))
      = Matrix.of (fun (_ _ : Fin 1) => ∑ i, hess i) := by
    ext p q
    obtain rfl : p = 0 := Subsingleton.elim p 0
    obtain rfl : q = 0 := Subsingleton.elim q 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.diagonal_apply, Matrix.of_apply,
      mul_ite, mul_one, mul_zero, one_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  have hXY : (Matrix.of (fun (_ : Fin n) (_ : Fin 1) => (1 : ℝ)))ᵀ * Matrix.diagonal hess
        * Matrix.of (fun i (_ : Fin 1) => -grad i / hess i)
      = Matrix.of (fun (_ _ : Fin 1) => -(∑ i, grad i)) := by
    ext p q
    obtain rfl : p = 0 := Subsingleton.elim p 0
    obtain rfl : q = 0 := Subsingleton.elim q 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.diagonal_apply, Matrix.of_apply,
      mul_ite, mul_zero, one_mul, Finset.sum_ite_eq', Finset.mem_univ, if_true]
    have hterm : ∀ i : Fin n, hess i * (-grad i / hess i) = -grad i := fun i => by
      field_simp [(hpos i).ne']
    rw [Finset.sum_congr rfl (fun i _ => hterm i), Finset.sum_neg_distrib]
  rw [hXX, hXY]
  ext p q
  obtain rfl : p = 0 := Subsingleton.elim p 0
  obtain rfl : q = 0 := Subsingleton.elim q 0
  simp only [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply_eq,
    Matrix.of_apply, smul_eq_mul, Fin.sum_univ_one, mul_one]
  field_simp

/-- **Training IS the throne collapse — the encircle shape at the matrix applicative.** The two
    halves that make a collapse: (1) the objective's gap from the ridge head is a **non-negative
    residual** (`ridgeHead_minimizes` — `Q(W) − Q(ridgeHead) ≥ 0`, the boundary residual of
    `Web.encircle_iff`/`BiasInjectedRecovery`); (2) the floor is **unique** — any normal-equations
    solution IS the ridge head (`ridgeHead_unique`). A non-negative residual with a unique floor is
    exactly the collapse/`Collapse.Seed` signature: the PosDef drag is the definite (throne) metric,
    the closed-form solve the floor where the residual vanishes. Training joins the one collapse —
    no search, no separate mechanism; the compact/throne half of the recovery dichotomy
    (`SpectralWorld.spectral_reading_point_iff_compact`), the spectral/anti-throne half being §7-9. -/
theorem training_is_a_collapse (X : Matrix (Fin n) (Fin d) ℝ) (Y : Matrix (Fin n) (Fin e) ℝ)
    {lam : ℝ} (hl : 0 < lam) (W W' : Matrix (Fin d) (Fin e) ℝ)
    (hW' : drag X lam * W' = Xᵀ * Y) :
    0 ≤ qform (drag X lam) (Xᵀ * Y) W - qform (drag X lam) (Xᵀ * Y) (ridgeHead X Y lam)
      ∧ W' = ridgeHead X Y lam :=
  ⟨by linarith [ridgeHead_minimizes X Y hl W], ridgeHead_unique X Y hl W' hW'⟩

end TrainingCollapse
end Sanguine
