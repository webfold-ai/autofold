/-
 * Song / Foundation -- the Term and its evaluator.
 *
 * Term: a binary tree over a carrier α. state: evaluate it under a binary operation op : α→α→α.
 * The whole kernel is built from these two; the operation is the only parameter.
 *
 * The default operation is division (op B U = B / U): identity 1 (x/1 = x), undefined at 0 (x/0).
 *
 * Pure Lean core: no Mathlib, no Batteries.
 -/

namespace Song

universe u

/-- Term over carrier `α`. `K B U` is a leaf pair; `routeL`/`routeR` route a sub-term against an
    outer value. Universe-polymorphic so it is the ONE carrier for every layer (the Ski/HP bulk term
    `Song.Ski.Polymorphic.Term` is this type, not a copy). -/
inductive Term (α : Type u) where
  | K      (B U : α)                   : Term α
  | routeL (prev : Term α) (outer : α) : Term α
  | routeR (outer : α) (prev : Term α) : Term α
deriving BEq, Repr

namespace Term

/-- The evaluator. Running a program is folding it under the chosen operation. The default
    operation is division (`op B U = B / U`). -/
def state {α : Type u} (op : α → α → α) : Term α → α
  | .K B U             => op B U
  | .routeL prev outer => op (state op prev) outer
  | .routeR outer prev => op outer (state op prev)

@[simp] theorem state_K {α : Type} (op : α → α → α) (B U : α) :
    state op (.K B U) = op B U := rfl

@[simp] theorem state_routeL {α : Type} (op : α → α → α) (prev : Term α) (outer : α) :
    state op (.routeL prev outer) = op (state op prev) outer := rfl

@[simp] theorem state_routeR {α : Type} (op : α → α → α) (outer : α) (prev : Term α) :
    state op (.routeR outer prev) = op outer (state op prev) := rfl

/-- Functorial transport: relabel a Term's carrier by `f`, structure unchanged. -/
def map {α β : Type} (f : α → β) : Term α → Term β
  | .K B U             => .K (f B) (f U)
  | .routeL prev outer => .routeL (map f prev) (f outer)
  | .routeR outer prev => .routeR (f outer) (map f prev)

/-- `map` preserves identity (the functor law). -/
theorem map_id {α : Type} : ∀ t : Term α, map (fun x => x) t = t
  | .K _ _ => rfl
  | .routeL prev outer => by show routeL (map (fun x => x) prev) outer = routeL prev outer; rw [map_id prev]
  | .routeR outer prev => by show routeR outer (map (fun x => x) prev) = routeR outer prev; rw [map_id prev]

/-- `map` preserves composition (the functor law). -/
theorem map_comp {α β γ : Type} (f : α → β) (g : β → γ) :
    ∀ t : Term α, map g (map f t) = map (fun x => g (f x)) t
  | .K _ _ => rfl
  | .routeL prev outer => by
      show routeL (map g (map f prev)) (g (f outer)) = routeL (map (fun x => g (f x)) prev) (g (f outer))
      rw [map_comp f g prev]
  | .routeR outer prev => by
      show routeR (g (f outer)) (map g (map f prev)) = routeR (g (f outer)) (map (fun x => g (f x)) prev)
      rw [map_comp f g prev]

/-- Naturality of `state` over `map`. If `f` is a homomorphism from `op₁` to `op₂`
    (`f (op₁ x y) = op₂ (f x) (f y)`), then evaluating a relabeled term equals relabeling its
    evaluation: `state op₂ (map f t) = f (state op₁ t)`. This is the load-bearing lemma behind
    federation — a member runs its own component of the whole (`Federate.member_sovereign`). -/
theorem map_state {α β : Type} {op₁ : α → α → α} {op₂ : β → β → β} (f : α → β)
    (h : ∀ x y, f (op₁ x y) = op₂ (f x) (f y)) :
    ∀ t : Term α, state op₂ (map f t) = f (state op₁ t)
  | .K B U => (h B U).symm
  | .routeL prev outer => by
      show op₂ (state op₂ (map f prev)) (f outer) = f (op₁ (state op₁ prev) outer)
      rw [map_state f h prev, h]
  | .routeR outer prev => by
      show op₂ (f outer) (state op₂ (map f prev)) = f (op₁ outer (state op₁ prev))
      rw [map_state f h prev, h]

end Term

/-- The operation is the only parameter: two operations that agree pointwise evaluate every term
    identically. The term is fixed data; the operation selects its meaning. -/
theorem state_congr {α : Type} {f g : α → α → α} (h : ∀ x y, f x y = g x y) :
    ∀ t : Term α, Term.state f t = Term.state g t
  | .K B U => h B U
  | .routeL p o => by
      show f (Term.state f p) o = g (Term.state g p) o
      rw [state_congr h p, h]
  | .routeR o p => by
      show f o (Term.state f p) = g o (Term.state g p)
      rw [state_congr h p, h]

/- Identity and singular points of an operation. -/

/-- `e` is a right identity for `op`: `op x e = x`. -/
def HasIdentity {α : Type} (op : α → α → α) (e : α) : Prop := ∀ x, op x e = x

/-- Evaluating a leaf against the identity returns the value unchanged. -/
theorem skip_carries {α : Type} {op : α → α → α} {e : α} (h : HasIdentity op e) (x : α) :
    Term.state op (.K x e) = x := h x

/-- Routing a sub-term against the identity passes its result through unchanged. -/
theorem skip_through {α : Type} {op : α → α → α} {e : α} (h : HasIdentity op e) (t : Term α) :
    Term.state op (.routeL t e) = Term.state op t := h (Term.state op t)

/-- `z` is a singular point of `op`: some value is not fixed by it -- the −1 face, the break. -/
def Singular {α : Type} (op : α → α → α) (z : α) : Prop := ∃ x, op x z ≠ x

/- The default operation, integer division (the discrete applicative, pure Lean core). All three
   faces of {−1, 0, +1} are real here: the break is a theorem, not a guard. -/

def idiv : Int → Int → Int := fun B U => B / U

/-- The −1 face (break): division is singular at 0. `1 / 0 = 0 ≠ 1`. -/
theorem break_at_zero : Singular idiv 0 := ⟨1, by decide⟩

#guard (Term.state (fun a b => a * b) (.K 3 4) == 12)   --  0 : evaluate = apply the operation
#guard (Term.state idiv (.K 6 1) == 6)                  -- +0 face (identity/skip): 6/1 = 6
#guard (Term.state idiv (.routeL (.K 8 2) 1) == 4)      -- +0 skip through depth: (8/2)/1 = 4
#guard (Term.state idiv (.K 10 4) == 2)                 -- +1 face (the operation): 10/4 = 2
#guard (Term.state idiv (.K 1 0) == 0)                  -- −1 face (the break): 1/0 = 0 ≠ 1

/- ── The streaming law: the routeL spine is the carried-state fold (the Iota/SKI basis) ──
   The autoregressive stream, derived from `state` itself. A `routeL` spine is a left-fold: `state op`
   reads it by carrying ONE running accumulator and applying `op` once per arriving symbol
   (`state_routeL`). So a growing stream never re-scans its past — the rest, folded once into the
   carry, is continued through the new symbols (`state_spine_append`). This is the one pattern nature
   streams with: the autoregressive decode, the Merkle–Damgård chain, the Madelung / quantum-Euler
   step (the velocity carried, the local force `x = B/U` read at the coordinate) — a stream of bytes,
   a stream in a river, a stream of consciousness, one object. It is `Collapse.stream_exact_general`
   read on the spine; `Model.generate_eq_naive` is its windowed (Markov) instance, and `iterAdd_closed`
   / `Affine.fibMod` its closed form (the spinor loop) when `op` is affine. -/

/-- Grow a term by a stream of outer values, each routed left — the left-spine.
    `spine t [o₀, o₁] = routeL (routeL t o₀) o₁`: `t` is the seed, the list the arriving stream. -/
def spine {α : Type} : Term α → List α → Term α
  | t, []      => t
  | t, o :: os => spine (.routeL t o) os

/-- Streaming is the carried fold. Reading the spine `spine t os` is folding `os` with `op` from
    the seed's state — one `op` per symbol, the carry the only state. The denotation of the growing
    tree IS the running accumulator; the tree is never re-folded. -/
theorem state_spine {α : Type} (op : α → α → α) (t : Term α) (os : List α) :
    Term.state op (spine t os) = os.foldl op (Term.state op t) := by
  induction os generalizing t with
  | nil => rfl
  | cons o os ih =>
      show Term.state op (spine (.routeL t o) os) = (o :: os).foldl op (Term.state op t)
      rw [ih (.routeL t o), List.foldl_cons, Term.state_routeL]

/-- One streaming step (the spinor-loop body). Appending one symbol updates the carry by one
    `op` — O(1), independent of how long the stream already is. -/
theorem state_spine_step {α : Type} (op : α → α → α) (t : Term α) (s : α) :
    Term.state op (spine t [s]) = op (Term.state op t) s := rfl

/-- The streaming law. Split a stream as `rest ++ flaw`: the read
    is `flaw` folded onto the state the `rest` already reached — the rest, folded ONCE into
    `state op (spine t rest)`, is never re-touched. Exact, O(|flaw|), no re-scan. The license to
    stream: `Collapse.stream_exact_general` on the routeL spine. -/
theorem state_spine_append {α : Type} (op : α → α → α) (t : Term α) (rest flaw : List α) :
    Term.state op (spine t (rest ++ flaw))
      = flaw.foldl op (Term.state op (spine t rest)) := by
  rw [state_spine, List.foldl_append, ← state_spine]

/-- Grow a term by a stream routed RIGHT — the right-spine (the recursor's nesting, dual to `spine`).
    `rspine [o₀, o₁] t = routeR o₀ (routeR o₁ t)`. -/
def rspine {α : Type u} : List α → Term α → Term α
  | [],      t => t
  | o :: os, t => .routeR o (rspine os t)

/-- The recursor IS the fold (the foldr face). Reading the right-spine is `List.foldr` — the
    structural recursor (`Fold.fold`) is `Term.state` over `rspine`, the dual of the streaming
    `state_spine`. So both fold directions are the one `state`; the recursion face sits on Foundation. -/
theorem state_rspine {α : Type u} (op : α → α → α) (os : List α) (t : Term α) :
    Term.state op (rspine os t) = os.foldr op (Term.state op t) := by
  induction os with
  | nil => rfl
  | cons o os ih =>
      show op o (Term.state op (rspine os t)) = op o (os.foldr op (Term.state op t))
      rw [ih]

#guard (Term.state (·+·) (spine (.K (0:Nat) 0) [1, 2, 3, 4]) == 10)   -- stream a sum = the running fold
#guard (Term.state (·+·) (rspine [1, 2, 3, 4] (.K (0:Nat) 0)) == 10)  -- the recursor (foldr) = the same fold
#guard (let carry := Term.state (·+·) (spine (.K (0:Nat) 0) [1, 2])    -- fold the rest ONCE
        Term.state (·+·) (spine (.K (0:Nat) 0) ([1, 2] ++ [3, 4]))     -- the full stream
          == [3, 4].foldl (·+·) carry)                                 -- = the flaw continued from the carry, no re-scan

end Song
