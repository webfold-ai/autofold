import Substrate.CollapseCore
import Mathlib.Tactic

/-!
# Collapse — the streaming law (the fold face, Mathlib)

The `Seed` canonical-key primitive (the discrete face, pure) lives in `Substrate.CollapseCore`.
This file re-imports it and adds the **streaming law**: when the key is a fold of per-item
contributions into a commutative monoid (`foldKey`), the incremental read equals the full re-scan
(`streaming_exact`), order is irrelevant (`streaming_order_free`), and removal is exact
(`streaming_exact_removal`). The license to never re-scan -- the algebraic parity behind the three
lanes' agreement columns.

No `axiom`, no `sorry`, no `assume`. Only theorems.
-/

namespace Sanguine.Collapse

-- ═══════════════════════════════════════════════════════════════════
-- THE STREAMING LAW — the fold face: never re-touch the rest
-- ═══════════════════════════════════════════════════════════════════
-- Three lanes found this law independently in one week, each through its own
-- measured failure (the cold benchmark, three times): the kernel check (the Dict's
-- global memo — 134,120 decls, a new decl pays only its un-cached coordinates), the
-- market field (`Opportunity`: rest certified once by `dragfield_sterile`, each swap
-- read `δ − drag` at its edge), and the trainer (`TrainingCollapse.gram_stack`: the
-- (B,U) ledger folds a batch without re-touching N). They are ONE statement: when
-- the key is a FOLD of per-item contributions, the incremental read equals the full
-- re-scan exactly — so the rest state, certified once, is never re-scanned, and the
-- per-flaw cost is the flaw's alone. **The proof IS the performance**: legacy
-- re-scans precisely because it holds no such theorem for its incremental state;
-- every lane's "agreement" column is this law verified live.

/-- **The streaming key** — the canonical key of a *dataset* is the sum of its items'
    contributions `c` into a commutative monoid. The `(B,U)` normal-equations pair,
    the histogram, the field's per-edge weights, the Dict's per-coordinate verdicts
    are all this shape. -/
def foldKey {δ κ : Type} [AddCommMonoid κ] (c : δ → κ) (xs : List δ) : κ :=
  (xs.map c).sum

variable {δ : Type} {κ : Type}

/-- **Streaming is exact** — the key of `rest ++ flaw` is `key rest + key flaw`: the
    update reads ONLY the flaw; the rest, certified once, is never re-touched. The
    O(N·full) → O(seed + critical) collapse, as algebra. -/
theorem streaming_exact [AddCommMonoid κ] (c : δ → κ) (rest flaw : List δ) :
    foldKey c (rest ++ flaw) = foldKey c rest + foldKey c flaw := by
  simp [foldKey]

/-- **Streaming is order-free** — any arrival order of the same data lands the same
    key (the curriculum orders the gates, never the endpoint). -/
theorem streaming_order_free [AddCommMonoid κ] (c : δ → κ) {xs ys : List δ}
    (h : xs.Perm ys) : foldKey c xs = foldKey c ys :=
  List.Perm.sum_eq (h.map c)

/-- **Removal is exact** (the group case) — subtracting a stage's key IS never having
    folded it: provable unlearning, bit-identical to the counterfactual. -/
theorem streaming_exact_removal [AddCommGroup κ] (c : δ → κ) (rest flaw : List δ) :
    foldKey c (rest ++ flaw) - foldKey c flaw = foldKey c rest := by
  simp [foldKey]

/-- **The streaming law (headline).** Over any fold-shaped key: the incremental read
    equals the full re-scan (never re-touch the rest), arrival order is irrelevant,
    and removal is exact. The one theorem behind the three lanes' agreement columns —
    the license to never re-scan. -/
theorem streaming_law [AddCommGroup κ] (c : δ → κ) (rest flaw : List δ)
    {xs ys : List δ} (h : xs.Perm ys) :
    (foldKey c (rest ++ flaw) = foldKey c rest + foldKey c flaw)
      ∧ (foldKey c xs = foldKey c ys)
      ∧ (foldKey c (rest ++ flaw) - foldKey c flaw = foldKey c rest) :=
  ⟨streaming_exact c rest flaw, streaming_order_free c h, streaming_exact_removal c rest flaw⟩

-- ═══════════════════════════════════════════════════════════════════
-- THE STREAMING LAW, GENERALIZED — the fold is the fold (append-only)
-- ═══════════════════════════════════════════════════════════════════
-- `streaming_exact` above takes a COMMUTATIVE key. That commutativity is what
-- `streaming_order_free` buys; it is NOT what the "never re-touch the rest"
-- license needs. The prefix-decomposition holds for ANY state-dependent fold
-- `foldl f` — no commutativity, no associativity, no monoid: the rest, folded
-- once into the running state, is never re-scanned; a new chunk continues from
-- that state. This IS Merkle–Damgård / online hashing. So SHA-256's block
-- compression and the model's accumulate are the SAME object — one `foldl` —
-- and the commutative `foldKey` is the special case that ADDITIONALLY drops
-- order. What separates SHA is not the fold (shared) but (a) order-dependence
-- (the step monoid is non-commutative — a generalization, not a wall) and
-- (b) its step map carries Null cells, which blocks INVERSION (a *different*
-- operation than this forward law). The "different regime" was an artifact of
-- formalizing only the commutative case.

/-- **The general streaming key** — fold each item into the running state with a
    state-dependent step `f`. No commutativity, no monoid: the bare `foldl`. The
    histogram/`(B,U)` ledger is the special case `f s x = s + c x`; SHA's block
    chain is the case `f = compress`, the model accumulate is `f = mixAt`. -/
def streamFold {σ α : Type} (f : σ → α → σ) (init : σ) (xs : List α) : σ :=
  xs.foldl f init

/-- **The streaming law, non-commutative (the append-only optimum).** The state
    after `rest ++ flaw` is the state after `rest`, *continued* through `flaw`:
    the prefix is folded once and never re-touched. Needs neither commutativity
    nor associativity — it is the bare fold's `foldl_append`. Merkle–Damgård
    (SHA's block chain) and the model accumulate are both this; incremental
    hashing IS this theorem. -/
theorem stream_exact_general {σ α : Type} (f : σ → α → σ) (init : σ)
    (rest flaw : List α) :
    streamFold f init (rest ++ flaw)
      = streamFold f (streamFold f init rest) flaw := by
  simp [streamFold, List.foldl_append]

/-- The order-free key `foldKey` is `streamFold` over the add-step, with `0`.
    (Generalized over the accumulator so the induction goes through.) -/
theorem add_streamFold_eq {κ : Type} [AddCommMonoid κ] (c : δ → κ) :
    ∀ (xs : List δ) (a : κ), a + foldKey c xs = streamFold (fun s x => s + c x) a xs := by
  intro xs
  induction xs with
  | nil => intro a; simp [foldKey, streamFold]
  | cons x t ih =>
    intro a
    simp only [foldKey, streamFold, List.map_cons, List.sum_cons, List.foldl_cons]
    have := ih (a + c x)
    simp only [foldKey, streamFold] at this
    rw [← this, ← add_assoc]

/-- **The commutative law is the special case.** `foldKey` (the order-free key)
    is exactly `streamFold` over the add-step — the same `foldl`, plus the
    order-freedom `streaming_order_free` that SHA's non-commutative chain drops.
    The fold is shared; only commutativity is special. -/
theorem foldKey_is_streamFold {κ : Type} [AddCommMonoid κ] (c : δ → κ) (xs : List δ) :
    foldKey c xs = streamFold (fun s x => s + c x) 0 xs := by
  have := add_streamFold_eq c xs 0
  simpa using this

-- ══════════════════════════════════════════════════════════════════════════════════════════════
-- THE FUSION — one representation, no inter-stage decode (the seam-elimination).
--
-- A column is STORED as a codebook `cb : ι → δ` (index → value) + a coordinate/index vector
-- `idx : List ι` (the compressed form); the materialized column is `decode cb idx = idx.map cb`.
-- A legacy pipeline DECODES to `decode cb idx` (an O(N) materialization) between storage and every
-- stage — query, then ML training — paying that conversion at each seam. The fusion law shows the
-- decode is FREE: folding any stage's contribution `c` over the decoded column equals folding the
-- fused contribution `c ∘ cb` over the STORED indices, and the intermediate N-length decoded column
-- is never built (deforestation) — the codebook collapses into a per-key precompute (K entries).
--
-- Because `foldKey` IS the query group-by (Iotadb.state_is_fold) AND the ML training normal
-- equations (TrainingCollapse.normal_equations_are_foldKey), a SINGLE fusion law removes the decode
-- for BOTH stages: storage → query and storage → training run directly on the one stored
-- representation, zero re-encoding between them. This is the operational content of
-- `applicative_is_the_only_freedom` on the coordinate representation — one Term (the index vector),
-- the stage's `c` the only freedom — cashed as the deleted conversion tax.
-- ══════════════════════════════════════════════════════════════════════════════════════════════

/-- Materialize a stored column: the coordinate/index vector through the codebook. -/
def decode {ι δ : Type} (cb : ι → δ) (idx : List ι) : List δ := idx.map cb

/-- **THE FUSION — the decode is free (deforestation).** Any `foldKey` stage over the DECODED column
    equals folding the fused contribution `c ∘ cb` over the STORED index vector: the O(N) decode
    never materializes. Since `foldKey` is *both* the query group-by and the training normal
    equations, this one law makes both stages read the stored representation with no re-encode. -/
theorem foldKey_fuses_decode {ι δ κ : Type} [AddCommMonoid κ]
    (cb : ι → δ) (c : δ → κ) (idx : List ι) :
    foldKey c (decode cb idx) = foldKey (c ∘ cb) idx := by
  simp [foldKey, decode, List.map_map]

/-- **The fused fold is STILL streaming** — the seam-elimination composes with the streaming law:
    the fused contribution `c ∘ cb` obeys `streaming_exact`, so a pipeline is compressed (no decode)
    AND incremental (O(Δ) updates) at once, on the one representation. -/
theorem fused_is_streaming {ι δ κ : Type} [AddCommMonoid κ]
    (cb : ι → δ) (c : δ → κ) (rest flaw : List ι) :
    foldKey c (decode cb (rest ++ flaw))
      = foldKey (c ∘ cb) rest + foldKey (c ∘ cb) flaw := by
  rw [foldKey_fuses_decode, streaming_exact]

/-- **THE SEAM COUNT — zero inter-stage decodes.** The unified statement: for the SAME stored
    representation `(cb, idx)`, the query stage (`cq`) and the training stage (`ct`) each equal the
    fused fold over the stored indices — neither materializes `decode cb idx`. One representation
    feeds storage → query → training with no conversion between them. -/
theorem one_representation_no_reencode {ι δ κ : Type} [AddCommMonoid κ]
    (cb : ι → δ) (cq ct : δ → κ) (idx : List ι) :
    (foldKey cq (decode cb idx) = foldKey (cq ∘ cb) idx)
    ∧ (foldKey ct (decode cb idx) = foldKey (ct ∘ cb) idx) :=
  ⟨foldKey_fuses_decode cb cq idx, foldKey_fuses_decode cb ct idx⟩

end Sanguine.Collapse
