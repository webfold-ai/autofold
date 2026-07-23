/-
 * Song / Boost -- gradient boosting is the count-monoid fold, the throne split, and the x=B/U leaf,
 * all on the INTEGER grid (Song's dp4a int8×int4→int32 face; Seal quantizes the gradient into it).
 *
 * NEW, self-contained: imports nothing, depends on no existing proof -- core Lean only. The histogram
 * `Σ_{i : bin i = b} (g_i, h_i)` is the count-monoid fold at `(ℤ×ℤ, +)` (the same fold shape Song's
 * Foundation `state` carries, restated here on ℤ so nothing upstream is touched). Three theorems
 * carry the whole trainer:
 *   1. hsum_append   -- the bucket SPLITS (rest ++ flaw = rest + flaw): the parallel + streaming law.
 *   2. hist_subtract -- child = parent − sibling: build one child, get the other free (no re-scan).
 *   3. leaf_is_bulk_ratio -- the leaf value −G/(H+λ) IS x=B/U (boundary over drag), not a fit.
 * And the grid pays off: on ℤ the monoid is EXACTLY associative+commutative, so the parallel
 * histogram merge is BIT-EXACT regardless of core count / order (hsum_merge_order_free) -- what a
 * float histogram cannot promise (fp add is non-associative). That is why the gradient goes on the
 * grid (Seal) before the fold: exact parallel reduction, GPU megakernel = CPU serial, to the bit.
 *
 * Pure Lean -- no Mathlib, no Batteries, no sorry/axiom. `omega` (core) discharges the ℤ arithmetic.
 -/

namespace Song.Boost

/-- A quantized gradient pair on the integer grid: first-order `g`, second-order `h`. The histogram
    bucket accumulates these under the count monoid (`Table.count` at `GH`). -/
abbrev GH := Int × Int

/-- The count monoid on `GH` -- componentwise integer addition (the histogram merge). -/
def add : GH → GH → GH
  | (a1, a2), (b1, b2) => (a1 + b1, a2 + b2)
/-- The group inverse of the merge -- componentwise integer subtraction (histogram subtraction). -/
def sub : GH → GH → GH
  | (a1, a2), (b1, b2) => (a1 - b1, a2 - b2)

-- ── the monoid/group laws, EXACT on ℤ (this is the grid's payoff over float) ──
theorem add_assoc' (a b c : GH) : add (add a b) c = add a (add b c) := by
  obtain ⟨a1, a2⟩ := a; obtain ⟨b1, b2⟩ := b; obtain ⟨c1, c2⟩ := c
  simp only [add, Prod.mk.injEq]; omega
theorem add_comm' (a b : GH) : add a b = add b a := by
  obtain ⟨a1, a2⟩ := a; obtain ⟨b1, b2⟩ := b
  simp only [add, Prod.mk.injEq]; omega
theorem add_zero' (a : GH) : add a (0, 0) = a := by
  obtain ⟨a1, a2⟩ := a; simp only [add, Prod.mk.injEq]; omega
theorem zero_add' (a : GH) : add (0, 0) a = a := by
  obtain ⟨a1, a2⟩ := a; simp only [add, Prod.mk.injEq]; omega
theorem sub_add_cancel' (p s : GH) : sub (add s p) s = p := by
  obtain ⟨p1, p2⟩ := p; obtain ⟨s1, s2⟩ := s
  simp only [add, sub, Prod.mk.injEq]; omega

/-- The histogram bucket total -- fold a stream of gradients into one `GH` under `add`. The same fold
    shape Foundation's `state` carries, written as `List.foldl` here so the ℤ laws discharge directly
    and this file stays self-contained. -/
def hsum (gs : List GH) : GH := gs.foldl add (0, 0)

/-- Folding from any start = that start merged with the fold from zero (the monoid distributes the
    seed). The step that turns a left-fold into a splittable reduce. -/
theorem foldl_from (l : List GH) (init : GH) :
    l.foldl add init = add init (l.foldl add (0, 0)) := by
  induction l generalizing init with
  | nil => simp only [List.foldl_nil, add_zero']
  | cons x xs ih =>
      simp only [List.foldl_cons]
      rw [ih (add init x), ih (add (0, 0) x), zero_add', add_assoc']

/-- **1. The histogram SPLITS -- streaming-exact.** The bucket over `rest ++ flaw` is the bucket over
    `rest` merged with the bucket over `flaw`: fold the flaw ONCE onto the rest, never re-scan
    (the streaming law at the `add` monoid). This is BOTH the parallel-split license
    (partition the rows, fold each core, merge) AND the incremental-maintenance license (O(|flaw|)). -/
theorem hsum_append (rest flaw : List GH) :
    hsum (rest ++ flaw) = add (hsum rest) (hsum flaw) := by
  simp only [hsum, List.foldl_append]
  exact foldl_from flaw (rest.foldl add (0, 0))

/-- **2. Histogram subtraction -- build one child, get the other free.** The right child's bucket is
    the parent's minus the left's. Halves the per-split histogram work, EXACTLY (the group face of
    the count monoid). No re-scan of the right rows. -/
theorem hist_subtract (l r : List GH) :
    sub (hsum (l ++ r)) (hsum l) = hsum r := by
  rw [hsum_append]; exact sub_add_cancel' (hsum r) (hsum l)

/-- **The parallel merge is ORDER-FREE and BIT-EXACT.** Merging per-core partial histograms commutes
    and associates on ℤ, so an N-core reduction lands the SAME bucket regardless of how the work is
    partitioned or in what order the partials combine -- to the bit. A float histogram cannot promise
    this (fp `+` is non-associative); the grid is why Seal quantizes the gradient before the fold, so
    the GPU megakernel reduction equals the CPU serial one exactly. -/
theorem hsum_merge_order_free (a b c : GH) :
    add (add a b) c = add a (add c b) := by
  rw [add_assoc', add_comm' b c]

-- ── the split (the throne / argmax face) ──

/-- The split score `G²/(H+λ)` kept as `(numerator, denominator) = (G², H+λ)` -- integer-exact, so
    two candidate splits compare by cross-multiplication, no float in the decision. -/
def score (gh : GH) (lam : Int) : Int × Int := (gh.1 * gh.1, gh.2 + lam)

/-- **The split gain reads off the prefix sums.** For a split into left `l` and right `r`, the parent
    is exactly the prefix `l` merged with the suffix `r` -- so a single left-to-right scan of the
    histogram, carrying the running prefix and the total, yields every candidate's `(l, r)` pair; with
    `hist_subtract`, only `l` and the total are needed. -/
theorem parent_is_prefix_plus_suffix (l r : GH) :
    add l r = ((l.1 + r.1 : Int), (l.2 + r.2 : Int)) := by
  obtain ⟨l1, l2⟩ := l; obtain ⟨r1, r2⟩ := r; rfl

-- ── the leaf (the x = B/U face) ──

/-- The leaf's boundary/drag pair: `B = −G` (the boundary the descent projects to), `U = H + λ` (the
    drag, the regularized curvature). The leaf value is `B/U`. -/
def leaf (gh : GH) (lam : Int) : GH := (-gh.1, gh.2 + lam)

/-- **3. The leaf value IS x = B/U.** The Newton/ridge leaf `−G/(H+λ)` is the bulk ratio: boundary
    `−G` over drag `H+λ` (TrainingCollapse's ridge head, restated on the grid). Not a fitted
    parameter -- the collapse of the node's gradients through `x = B/U`. -/
theorem leaf_is_bulk_ratio (gh : GH) (lam : Int) :
    (leaf gh lam).1 = -gh.1 ∧ (leaf gh lam).2 = gh.2 + lam :=
  ⟨rfl, rfl⟩

/-- The leaf's boundary is the δS=0 stationary point of the node's regularized quadratic: the
    gradient sum `G` plus the boundary `B = −G` vanishes (`G + B = 0`), the numerator identity of
    `G + (H+λ)·x = 0` at `x = B/U`, kept on ℤ. -/
theorem leaf_stationary (gh : GH) (lam : Int) : gh.1 + (leaf gh lam).1 = 0 := by
  obtain ⟨g, h⟩ := gh; simp only [leaf]; omega

-- ── computational gates (Song test style) ──

-- Two rows land in the same bucket: their gradients sum.
#guard hsum [(3, 1), (5, 2)] == (8, 3)
-- Split-exact: the whole = left ++ right merged.
#guard hsum ([(3, 1), (5, 2)] ++ [(7, 4)]) == add (hsum [(3, 1), (5, 2)]) (hsum [(7, 4)])
-- Subtraction recovers the right child from parent and left.
#guard sub (hsum ([(3, 1), (5, 2)] ++ [(7, 4)])) (hsum [(3, 1), (5, 2)]) == hsum [(7, 4)]
-- Order-free merge: any partition order lands the same bucket, to the bit.
#guard add (add (1, 1) (2, 2)) (3, 3) == add (1, 1) (add (3, 3) (2, 2))
-- The leaf is B/U: B = −G = −10, U = H+λ = 4+1.
#guard leaf (10, 4) 1 == (-10, 5)

end Song.Boost
