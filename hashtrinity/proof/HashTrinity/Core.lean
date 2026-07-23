import Mathlib.Tactic

-- Pure Lean core (zero Mathlib for the table itself): the hashmap trinity — the
-- dictionary-as-applicative and its one operation `insertWith`, with the four merge faces
-- (Set/Map/Accumulator/Graph) and the four-face parity theorems. This is the NATIVE
-- implementation the execution path stands on. This file also carries the Mathlib-backed `ℝ`
-- estimation instantiation (§ Kalman below) — the parity/application layer, never under the
-- execution path.

/-!
# The hashmap trinity — `insertWith`, the four merges, the four faces (+ the Kalman parity)
@name One Table, Four Jobs, One Knob
@child A lookup table does four different jobs — a set, a dictionary, a counter, a network of links — and the *only* thing you change between them is the little rule for how two values combine.
@scientist One structure (`K → V`) and one operation (`insertWith f`) give four faces (Set/Map/Accumulator/Graph); the merge `f` is the sole freedom — `applicative_is_the_only_freedom` for the hashmap. Applied to `ℝ` estimation, the B/U accumulator face IS the (extended) Kalman filter.
@engineer `insertWith` with `merge_is_the_only_freedom`; the four merges `merge_NB`/`merge_B`/`merge_BU`/`merge_loop` and their face theorems (e.g. `set_member`) — pure Lean, the native execution path. `mean_is_bulk_ratio`/`fusion_is_commutative_monoid`/`kalman_update_from_merge` recover the textbook Kalman gain from one merge.

One structure (the table `K → V`), one operation (`insertWith f`, the merge `f` the only freedom),
four faces (Set/Map/Accumulator/Graph). The four-face theorems below ARE the parity: each merge is
proven to do its job. Native rung of `theory/THE_HASHMAP_PATH.md`.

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

-- ═══════════════════════════════════════════════════════════════════
-- THE BUILD IS GAUGE — insertion order is a coordinate choice, never the meaning
-- ═══════════════════════════════════════════════════════════════════
-- The table's meaning is the total function `K → V`. WHERE a key physically sits and IN WHAT
-- ORDER placements happen is gauge: a coordinate choice on the placement bundle that the
-- meaning is invariant under. `merge_is_the_only_freedom` fixed the fiber (the merge);
-- `build_gauge_invariance` below fixes the base (the order): for a commutative-associative
-- merge, ANY permutation of the insertion stream builds the SAME map. This is the license an
-- implementation needs to pick the CHEAP gauge — sort the stream by home address and walk the
-- table monotonically (the write face, `CoordinateReadout.blockTransitions`), shard it across
-- cores, or any other schedule — with the meaning untouched by construction.

/-- **The build**: fold `insertWith` over a stream of `(key, value)` pairs, from the constant
    default. This is `Song.Table.run` — the table's one constructor. -/
def build (f : V → V → V) (d : V) (kvs : List (K × V)) : HMap K V :=
  kvs.foldl (fun m kv => insertWith f kv.1 kv.2 m) (fun _ => d)

/-- Reading a built table at `x` is a fold of the merge over exactly the stream's values AT `x`
    (in stream order) — all other pairs are invisible (`get_insertWith_ne`). The bridge from the
    two-dimensional build to a one-dimensional fold per key. -/
theorem get_build_acc (f : V → V → V) (x : K) :
    ∀ (kvs : List (K × V)) (m : HMap K V),
      get (kvs.foldl (fun m kv => insertWith f kv.1 kv.2 m) m) x
        = ((kvs.filter (fun kv => kv.1 = x)).map Prod.snd).foldl (fun acc v => f v acc) (get m x)
  | [], _ => rfl
  | kv :: kvs, m => by
      rw [List.foldl_cons, get_build_acc f x kvs (insertWith f kv.1 kv.2 m)]
      by_cases h : kv.1 = x
      · rw [List.filter_cons_of_pos (by simpa using h), List.map_cons, List.foldl_cons]
        congr 1
        subst h
        exact get_insertWith_self f kv.1 kv.2 m
      · rw [List.filter_cons_of_neg (by simpa using h)]
        congr 1
        exact get_insertWith_ne f kv.1 kv.2 m (fun hxk => h hxk.symm)

/-- **The build is gauge-invariant (headline).** For a commutative and associative merge, any
    permutation of the insertion stream builds the SAME table — insertion order is a gauge
    choice, not part of the meaning. Per key, the build is a fold of the merge over that key's
    values (`get_build_acc`); a permutation of the stream permutes each key's value list
    (`List.Perm.filter`/`map`); and a fold of a commutative-associative operation is
    permutation-invariant (`List.Perm.foldl_eq`). So the implementation may fix ANY gauge —
    sorted-by-home (the monotone write gauge), sharded-by-core, arrival order — and the
    function it builds is identical. The build-side twin of `Web.preduce_schedule_free`. -/
theorem build_gauge_invariance {f : V → V → V}
    (hcomm : ∀ a b, f a b = f b a) (hassoc : ∀ a b c, f (f a b) c = f a (f b c))
    (d : V) {kvs₁ kvs₂ : List (K × V)} (hperm : kvs₁.Perm kvs₂) :
    build f d kvs₁ = build f d kvs₂ := by
  funext x
  show get (build f d kvs₁) x = get (build f d kvs₂) x
  unfold build
  rw [get_build_acc f x kvs₁ (fun _ => d), get_build_acc f x kvs₂ (fun _ => d)]
  exact ((hperm.filter _).map Prod.snd).foldl_eq'
    (fun a _ b _ z => by
      show f b (f a z) = f a (f b z)
      rw [← hassoc, hcomm b a, hassoc])
    _

-- ═══════════════════════════════════════════════════════════════════
-- THE ACCUMULATOR IS THE KALMAN FILTER — what the B/U merge solves (estimation)
-- ═══════════════════════════════════════════════════════════════════
/-! The B/U **accumulator** face (the monoid merge — `merge_BU` above) is, applied to estimation,
the **(extended) Kalman filter** — orbit determination, GPS/INS fusion (`theory/NAVIGATION_REDERIVATION.md`,
absorbed here from the former `KalmanMerge`). Carry an estimate in **information form** `(η, τ)` =
(information `η = τ·μ`, precision `τ = 1/σ²`); then the **estimate is `μ = η/τ = B/U`** (literally the
bulk ratio — information over precision), and **fusion is the accumulator merge** (componentwise `+`):
a commutative monoid (order-free, batchable — *why* a filter works), with the uninformative prior
`(0,0)` the unit. The textbook update `x̂ = x̄ + K(y−x̄)` (gain `K = τ₂/(τ₁+τ₂)`) is recovered from
the merge. One merge, specialised by the applicative — the hashmap path on estimation. -/

noncomputable section

/-- **The estimate (mean)** of an information-form pair — `μ = η/τ = B/U`, information over precision. -/
def mean (e : ℝ × ℝ) : ℝ := e.1 / e.2

/-- **The estimate is a bulk ratio** `μ = η/τ`. -/
theorem mean_is_bulk_ratio (η τ : ℝ) : mean (η, τ) = η / τ := rfl

/-- **The fusion merge** — componentwise addition in information form (information adds, precision
    adds). The B/U accumulator (`merge_BU`/`merge_loop`'s monoid face) on `ℝ × ℝ`. -/
def fuse (a b : ℝ × ℝ) : ℝ × ℝ := (a.1 + b.1, a.2 + b.2)

/-- **Fusion is a commutative monoid** — commutative (measurement order irrelevant), associative
    (batch = sequential), with `(0,0)` the unit. *Why* a Kalman filter is order-free: the monoid
    laws, not an accident. -/
theorem fusion_is_commutative_monoid :
    (∀ a b : ℝ × ℝ, fuse a b = fuse b a)
      ∧ (∀ a b c : ℝ × ℝ, fuse (fuse a b) c = fuse a (fuse b c))
      ∧ (∀ a : ℝ × ℝ, fuse (0, 0) a = a ∧ fuse a (0, 0) = a) :=
  ⟨fun a b => by simp only [fuse]; rw [add_comm a.1 b.1, add_comm a.2 b.2],
   fun a b c => by simp only [fuse]; rw [add_assoc a.1 b.1 c.1, add_assoc a.2 b.2 c.2],
   fun a => ⟨by simp [fuse], by simp [fuse]⟩⟩

/-- **The Kalman update IS the merge.** The fused mean equals `x̂ = x̄ + K(y − x̄)` with gain
    `K = τ₂/(τ₁+τ₂)` (variance form `σ₁²/(σ₁²+σ₂²)`): prior `x̄ = η₁/τ₁`, measurement `y = η₂/τ₂`. -/
theorem kalman_update_from_merge (η₁ τ₁ η₂ τ₂ : ℝ)
    (h1 : τ₁ ≠ 0) (h2 : τ₂ ≠ 0) (hs : τ₁ + τ₂ ≠ 0) :
    mean (fuse (η₁, τ₁) (η₂, τ₂))
      = η₁ / τ₁ + (τ₂ / (τ₁ + τ₂)) * (η₂ / τ₂ - η₁ / τ₁) := by
  simp only [mean, fuse]
  field_simp
  ring

end

end Sanguine.HashTrinity
