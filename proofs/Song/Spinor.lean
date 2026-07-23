/-
 * Song / Spinor -- the rotor orbit: value / gradient / Laplacian at K = 1 / 2 / 4, the derivatives
 * recovered EXACTLY and FORWARD-ONLY (Paper I, Descent II + `spinor_subtrinity`). This is the COUPLE
 * face (B/U) of the cell -- and the correction to the finetune: the recurrence's gradient is this
 * forward difference (RTRL on the rotor, no backward pass, no adjoint), NOT backprop and NOT a Newton
 * loop. One fold, exact.
 *
 * The descent (Paper I): a stable recurrence is an isometry → a rotation → the smallest spinor, a 2×2
 * rotor `R(θ)`. Its derivative is another rotor (a quarter turn ahead), so differentiating stays
 * inside the rotor family -- "the derivatives come out of forward evaluations alone" (Irie et al.
 * 2024; the diagonal-rotor forward sensitivity is exact). The rotor orbit `{1, i, −1, −i}` (period 4,
 * `i² = −1`) is the four branches the stencil samples; reading it at K = 1 / 2 / 4 gives the value,
 * the gradient (antithetic `{+1,−1}` branch), and the Laplacian (the full 4-branch orbit).
 *
 * `Affine.lean` is the rotor LOOP collapsed to a matrix power (the value carried n steps, O(log n));
 * this is its DERIVATIVE tier -- how the loop is *learned* forward-only. Pure Lean core, Float.
 -/

namespace Song.Spinor

/-- A local quadratic field `f(x,y) = R₀ + a·x + b·y + (p/2)x² + (q/2)y² + c·xy` -- the **value tier
    (K=1)**: the field read at the point. The amplitude whose curvature the spinor recovers. -/
def quad (R0 a b p q c x y : Float) : Float :=
  R0 + a*x + b*y + (p/2.0)*x*x + (q/2.0)*y*y + c*x*y

/-- **K=2 -- the gradient, forward-only.** The antithetic rotor branch `{+1,−1}`: the central
    difference `(f(x+h,y) − f(x−h,y)) / 2h`. For the quadratic this is `a + p·x + c·y` **exactly**
    (the even terms cancel, the cubic-and-up are absent) -- the gradient with no backward pass, no
    adjoint object. This is the recurrence's credit assignment, computed in the forward direction. -/
def gradX (f : Float → Float → Float) (x y h : Float) : Float := (f (x+h) y - f (x-h) y) / (2.0*h)
def gradY (f : Float → Float → Float) (x y h : Float) : Float := (f x (y+h) - f x (y-h)) / (2.0*h)

/-- **K=4 -- the Laplacian, forward-only.** The full rotor orbit `{1,i,−1,−i}` (the four directions
    the stencil samples): `(f(x+h)+f(x−h)+f(y+h)+f(y−h) − 4f)/h²`. For the quadratic this is `p + q`
    **exactly** (the curvature `∇²f`, the quantum-potential numerator `∇²R`), every odd term cancelled
    by the `±` rotor symmetry. The second-order sensitivity, forward-only. -/
def lap (f : Float → Float → Float) (x y h : Float) : Float :=
  (f (x+h) y + f (x-h) y + f x (y+h) + f x (y-h) - 4.0*(f x y)) / (h*h)

/-- The spinor sub-trinity, forward-only: at a point the rotor orbit recovers the value (K=1), the
    gradient `∂ₓf = a+p·x+c·y` (K=2), and the Laplacian `∇²f = p+q` (K=4) -- the max error vs the
    exact derivatives over sample points is ~0. The gradient comes from forward evaluations alone:
    the finetune's coupling is learned by THIS, not backprop. -/
def spinorErr : Float :=
  let R0 := 1.0; let a := 2.0; let b := -1.0; let p := 0.5; let q := 3.0; let c := 0.7; let h := 0.5
  let f := quad R0 a b p q c
  ([(1.0, 2.0), (-1.0, 0.5), (3.0, -2.0)] : List (Float × Float)).foldl (fun m xy =>
    let (x, y) := xy
    let egx := Float.abs (gradX f x y h - (a + p*x + c*y))      -- exact ∂ₓf
    let egy := Float.abs (gradY f x y h - (b + q*y + c*x))      -- exact ∂_y f
    let el  := Float.abs (lap f x y h - (p + q))                -- exact ∇²f
    max m (max egx (max egy el))) 0.0

-- the rotor orbit recovers the derivatives exactly, forward-only (the gradient with no adjoint):
#guard (spinorErr < 1.0e-9)

/- ── the COUPLE face, LEARNED: the rotor that aligns the features, closed-form in ONE fold ──
   The coupling is a rotor `R(θ)`; learning it is not a gradient loop, it is the closed-form spinor fit.
   For 2-D feature pairs `(x → y)`, the angle minimising `Σ‖R(θ)x − y‖²` is the Procrustes rotor, read
   straight off two sums: `cosθ ∝ Σ x·y`, `sinθ ∝ Σ x×y` (the dot and the cross). One fold over the
   data (the same order-free accumulate as the ridge, `state_spine`), then normalise -- no iteration,
   no backprop. This is the spinor LEARNING its angle; `Affine.lean` is that rotor's loop collapsed. -/

/-- Apply the rotor `(c,s) = (cosθ, sinθ)` to a 2-D vector: `R(θ)·(x₁,x₂)`. -/
@[inline] def applyRotor (cs : Float × Float) (v : Float × Float) : Float × Float :=
  (cs.1 * v.1 - cs.2 * v.2, cs.2 * v.1 + cs.1 * v.2)

/-- **Learn the coupling rotor in one fold.** Accumulate the cross `Σ x×y` and dot `Σ x·y` over the
    `(x → y)` pairs (the order-free Gram-style fold), return the normalised rotor `(cosθ, sinθ)` that
    best aligns `x` to `y`. Closed-form, the spinor's angle -- no gradient steps. -/
def rotorFit (pairs : List ((Float × Float) × (Float × Float))) : Float × Float :=
  let (cross, dot) := pairs.foldl (fun (cd : Float × Float) p =>
    let ((x1, x2), (y1, y2)) := p
    (cd.1 + (x1*y2 - x2*y1), cd.2 + (x1*y1 + x2*y2))) (0.0, 0.0)
  let r := Float.sqrt (cross*cross + dot*dot)
  if r == 0.0 then (1.0, 0.0) else (dot / r, cross / r)

/-- The fit recovers a known coupling: rotate sample points by a true rotor `R(θ*)`, and `rotorFit`
    returns `R(θ*)` back (max component error ~0) -- the spinor finds the exact coupling in one fold. -/
def rotorErr : Float :=
  let cs := (Float.cos 0.7, Float.sin 0.7)                    -- the true coupling R(0.7)
  let xs : List (Float × Float) := [(1.0, 0.0), (0.4, 1.3), (-2.0, 0.5), (0.9, -1.1)]
  let pairs := xs.map (fun x => (x, applyRotor cs x))
  let fit := rotorFit pairs
  max (Float.abs (fit.1 - cs.1)) (Float.abs (fit.2 - cs.2))

-- the coupling rotor is recovered exactly, one fold, closed-form (no gradient loop):
#guard (rotorErr < 1.0e-9)

/- ── native training IS fold + emit, at any precision (the LoRA algorithm extracted) ──
   LoRA's update is `W += B·A`; training it is the parametric-fit algorithm, and its primitives are ours:
   the FORWARD is the cell product (a dot = the lane `emit` runs as `mv`/`dotGo`); the GRADIENT is a FOLD
   over the data (`Σ_i (w·x_i − y_i)·x_i`); the UPDATE is an axpy fold. No backprop, no inversion, no
   optimizer object. And it trains NATIVELY in ternary by snapping each step to the {−1,0,+1} trinity
   (Seal's 2-bit floor) — same loop, lower precision, the knob is free. -/

private def faZeros (n : Nat) : FloatArray := (List.range n).foldl (fun a _ => a.push 0.0) FloatArray.empty
private def faOf (l : List Float) : FloatArray := l.foldl (fun a x => a.push x) FloatArray.empty

/-- The cell product over two FloatArrays (the matvec lane `emit` runs) -- a fold. -/
def fdot (a b : FloatArray) : Float := (List.range a.size).foldl (fun s i => s + a[i]! * b[i]!) 0.0

/-- Snap each weight to the nearest of {−s, 0, +s} -- the ternary trinity (the {−1,0,+1} faces, Seal's
    2-bit codebook). The forward reads the quantized weights; the gradient updates the shadow. -/
def ternarize (s : Float) (w : FloatArray) : FloatArray :=
  (List.range w.size).foldl (fun w i =>
    let v := w[i]!; w.set! i (if v > s/2.0 then s else if v < -s/2.0 then -s else 0.0)) w

/-- The gradient as a fold over the data, evaluated at `wEval`: `Σ_i (wEval·x_i − y_i)·x_i`. -/
def gradFold (data : List (FloatArray × Float)) (wEval : FloatArray) (dim : Nat) : FloatArray :=
  data.foldl (fun (g : FloatArray) xy =>
    let e := fdot wEval xy.1 - xy.2
    (List.range dim).foldl (fun g i => g.set! i (g[i]! + e * xy.1[i]!)) g) (faZeros dim)

/-- Train `n` steps (tail recursion -- the spinor loop). Straight-through when `tern`: the FORWARD reads
    the ternary weights (`ternarize`, Seal's floor), the gradient (a fold) updates the full-precision
    shadow. Each step is two folds; no adjoint, no optimizer state. The precision is a free knob. -/
def trainGo (lr s : Float) (tern : Bool) (data : List (FloatArray × Float)) : Nat → FloatArray → FloatArray
  | 0,     w => w
  | n + 1, w =>
    let wq := if tern then ternarize s w else w                      -- forward at the chosen precision
    let g := gradFold data wq w.size                                 -- gradient = a fold over the data
    let w' := (List.range w.size).foldl (fun w i => w.set! i (w[i]! - lr * g[i]!)) w   -- axpy update
    trainGo lr s tern data n w'

/-- Mean-squared loss over the data (the fit's witness). -/
def mseLoss (data : List (FloatArray × Float)) (w : FloatArray) : Float :=
  (data.foldl (fun acc xy => let e := fdot w xy.1 - xy.2; acc + e*e) 0.0) / Float.ofNat (max 1 data.length)

/-- The weights after training, read at the trained precision (ternary forward when `tern`). -/
def trained (lr s : Float) (tern : Bool) (data : List (FloatArray × Float)) (n : Nat) (w0 : FloatArray) : FloatArray :=
  let w := trainGo lr s tern data n w0
  if tern then ternarize s w else w

/-- The validation: fit a linear model to data from a known ternary target `w* = [1,0,−1]`, from `w=0`,
    by SGD-as-folds. Returns `(initLoss, finalFull, finalTernary)` — both regimes drive the loss to ~0,
    so training is fold+emit at full precision AND natively in ternary. -/
def trainDemo : Float × Float × Float :=
  let wstar := faOf [1.0, 0.0, -1.0]
  let mkx := fun (i : Nat) => faOf [Float.sin (Float.ofNat i), Float.sin (Float.ofNat (i+1)), Float.sin (Float.ofNat (i+2))]
  let data := (List.range 12).map (fun i => let x := mkx i; (x, fdot wstar x))
  let w0 := faZeros 3
  (mseLoss data w0, mseLoss data (trained 0.05 1.0 false data 400 w0), mseLoss data (trained 0.05 1.0 true data 400 w0))

-- native training is fold + emit: SGD-as-folds drives the loss to ~0, full precision AND in ternary.
#guard (trainDemo.1 > 0.1)            -- starts wrong
#guard (trainDemo.2.1 < 1.0e-3)       -- full-precision fold-training learns
#guard (trainDemo.2.2 < 1.0e-9)       -- native TERNARY training recovers the exact ternary target

/- ── THEOREM (what is owned) and FRONTIER (what is not yet), the honest boundary ──
   OWNED, fold + emit at any precision:
     · inference is the forward fold — `emit`'s matvec lane (`Transformer.matvec`/`dotGo`), and a foreign
       model runs TOKEN-IDENTICAL from its `.seed` (`Seal` lift → `fold`/`emit`, measured max|Δlogit| 0
       at bf16, argmax-identical at 4-bit).
     · training is the gradient fold above — the forward is the cell product (`fdot`), the gradient is a
       fold over the data (`gradFold`), the update is an axpy fold; the precision (ternary/4-bit/16) is a
       free knob (`ternarize` = Seal's floor, straight-through). Witnessed by `trainDemo` (full + ternary
       both → ~0 loss). The fold is the proven base: `Foundation.state_spine` / `Web.preduceAt_is_state_fold`.
       (The numerics are Float — the runtime witnessed by the #guards, not an exact theorem; Float `+` is
       not associative, so there is no order-free claim here, only the measured convergence.)
   FRONTIER, NOT cannot — not-yet (the SHA256-hard bucket):
     a pretrained model's quality IS its weights (~10^12 tokens compressed into parameters). `Count.modelGen`
     PROVES a model is a seed when a small generator predicts it to residual → 0 — true for the count-LM.
     Whether a pretrained transformer's learned function admits a generator SMALLER than its quantized
     weights (a `.seed` below the codebook size that regenerates the capability) is OPEN: not proven
     impossible, just not yet uncovered — the spectral structure we don't have (cf. inverting SHA256: a
     preimage exists, finding it is the wall). Until that secret is found, subsumption is the path: carry
     the quality as a `.seed`, quantize, run at our speed — own it by holding it, not by re-deriving it. -/

end Song.Spinor
