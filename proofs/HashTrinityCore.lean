-- Pure Lean core (zero Mathlib): the hashmap trinity — the dictionary-as-applicative and its
-- one operation `insertWith`, with the four merge faces (Set/Map/Accumulator/Graph) and the
-- four-face parity theorems. This is the NATIVE implementation the execution path stands on; the
-- Mathlib-backed `HashTrinity` (the Kalman / estimation `ℝ` instantiation) re-imports it and is the
-- parity/application layer, never under it.

/-!
# The hashmap trinity — `insertWith`, the four merges, the four faces (pure)

One structure (the table `K → V`), one operation (`insertWith f`, the merge `f` the only freedom),
four faces (Set/Map/Accumulator/Graph). The four-face theorems below ARE the parity: each merge is
proven to do its job. Native rung of `theory/THE_HASHMAP_PATH.md`.

No `axiom`, no `sorry`, no `assume`. Only theorems.
-/

namespace Sanguine.HashTrinity

/-- A hashmap **is** the dictionary-as-applicative: a total `K → V`, absence = the default. -/
abbrev HMap (K V : Type) : Type := K → V

/-- Read a key. -/
def get {K V : Type} (m : HMap K V) (k : K) : V := m k

/-- **The one operation.** Update at `k` by merging the new value with the old via `f`. The
    merge `f` (collision resolution) is the only thing that changes between the "types". -/
def insertWith {K V : Type} [DecidableEq K] (f : V → V → V) (k : K) (v : V) (m : HMap K V) :
    HMap K V := fun x => if x = k then f v (m x) else m x

variable {K V : Type} [DecidableEq K]

theorem get_insertWith_self (f : V → V → V) (k : K) (v : V) (m : HMap K V) :
    get (insertWith f k v m) k = f v (m k) := by simp [get, insertWith]

theorem get_insertWith_ne (f : V → V → V) (k : K) (v : V) (m : HMap K V) {x : K} (h : x ≠ k) :
    get (insertWith f k v m) x = get m x := by simp [get, insertWith, h]

/-- **Meaning is the only freedom.** `insertWith` depends on the merge `f` only pointwise —
    two merges agreeing everywhere give the same map. The structure is fixed; `f` is the
    meaning. This is `UniversalApplicativeLift.applicative_is_the_only_freedom`, for the
    hashmap. -/
theorem merge_is_the_only_freedom {f g : V → V → V} (h : ∀ a b, f a b = g a b)
    (k : K) (v : V) (m : HMap K V) : insertWith f k v m = insertWith g k v m := by
  funext x; by_cases hx : x = k <;> simp [insertWith, hx, h]

-- ═══════════════════════════════════════════════════════════════════
-- THE FOUR FACES — one `insertWith`, the trinity of merges (+ the loop)
-- ═══════════════════════════════════════════════════════════════════

/-- **NB (0): the idempotent merge** — presence. Merging is `∨`: once in, in. → **Set**. -/
def merge_NB : Bool → Bool → Bool := (· || ·)
/-- **B (1): replace** — take the new value (last write). → **Map**. -/
def merge_B {A : Type} : A → A → A := fun new _ => new
/-- **B/U (/): a monoid merge** — combine. Here `ℕ, +` (a counter). → **Accumulator**. -/
def merge_BU : Nat → Nat → Nat := (· + ·)
/-- **The 4th: the `/` on the keys** — `V = List K`, merge `++`. → **Graph / adjacency**. -/
def merge_loop {A : Type} : List A → List A → List A := (· ++ ·)

/-- **Set (NB).** Insert marks presence; `get` tests membership. -/
theorem set_member (k : K) :
    get (insertWith merge_NB k true (fun _ => false)) k = true := by
  simp [get, insertWith, merge_NB]

/-- **Map (B).** Insert stores a value; `get` looks it up (last write wins). -/
theorem map_lookup (k : K) (v d : V) :
    get (insertWith merge_B k v (fun _ => d)) k = v := by
  simp [get, insertWith, merge_B]

/-- **Accumulator (B/U).** Inserting `1` twice at a key counts to `2`. -/
theorem count_two (k : K) :
    get (insertWith merge_BU k 1 (insertWith merge_BU k 1 (fun _ => 0))) k = 2 := by
  simp [get, insertWith, merge_BU]

/-- **Graph (the 4th).** Inserting an edge `k → t` records `t` in `k`'s adjacency list. -/
theorem graph_edge (k t : K) :
    get (insertWith merge_loop k [t] (fun _ => [])) k = [t] := by
  simp [get, insertWith, merge_loop]

/-- **The headline — one structure, the merge is the trinity.** The hashmap is fixed (the
    dictionary-as-applicative); the merge `f` is the only freedom (`merge_is_the_only_freedom`);
    and the four standard structures are `insertWith` at the trinity of merges (+ the
    self-referential loop): Set at the idempotent `∨` (NB), Map at replace (B), Accumulator at
    a monoid (`B/U`), Graph at `++` over keys (the `/` on itself). Learn this; the rest is a
    choice of `f`. -/
theorem hashmap_trinity (k t : K) (v d : V) :
    (∀ {f g : V → V → V}, (∀ a b, f a b = g a b) → ∀ (kk : K) (vv : V) (m : HMap K V),
        insertWith f kk vv m = insertWith g kk vv m)
    ∧ get (insertWith merge_NB k true (fun _ => false)) k = true
    ∧ get (insertWith merge_B k v (fun _ => d)) k = v
    ∧ get (insertWith merge_BU k 1 (insertWith merge_BU k 1 (fun _ => 0))) k = 2
    ∧ get (insertWith merge_loop k [t] (fun _ => [])) k = [t] :=
  ⟨fun h kk vv m => merge_is_the_only_freedom h kk vv m,
   set_member k, map_lookup k v d, count_two k, graph_edge k t⟩


end Sanguine.HashTrinity
