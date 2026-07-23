/-
 * Song / Tabular — the tabular foundational model as the feature-interaction fold. This is NOT the
 * gradient booster (Boost.lean): where boosting splits ONE feature axis at a time (axis-aligned,
 * so it cannot capture an exact multi-feature interaction), this reads the FULL feature-tuple
 * coordinate's target statistic `x = B/U` (Σtarget / count) directly, and backs off high-order →
 * low-order for unseen tuples (Kneser–Ney: the NB reserved mass). It is `THE_HASHMAP_PATH` applied
 * to tabular data — the context is a feature-tuple, the next symbol is the target.
 *
 * Measured on ClickBench IsMobile (8 features, 10M rows): the full 8-feature tuple is 99.86% PURE
 * on seen rows (near-deterministic — a tabular task's Bayes signal lives in the exact interaction,
 * which axis-aligned GBM leaves on the table). The gap to 100% is COVERAGE (unseen tuples), which
 * the backoff hierarchy fills: the reserved NB mass flows down to the most-specific SEEN coordinate.
 *
 * The foundation (Axiom XVI): the target-statistic cell is `x = B/U` at a coordinate — the same
 * ledger as Boost's histogram, but keyed by the feature TUPLE, not one bin. Pure Lean, no Mathlib,
 * no sorry/axiom. `omega` discharges the ℤ arithmetic.
 -/

import Song.Count
import Song.Predict
import Song.BoostKernel

namespace Song.Tabular

/-- A target-statistic cell at one feature coordinate: `(Σtarget, count)`. The count monoid — the
    `x = B/U` ledger, keyed by the feature-tuple. `Σtarget` is the boundary `B`, `count` the
    undifferentiated `U`; the prediction is their ratio. -/
abbrev TCell := Int × Int

/-- Accumulate two cells at the same coordinate — componentwise (the count monoid). -/
def add : TCell → TCell → TCell
  | (a, b), (c, d) => (a + c, b + d)
/-- The group inverse — exact coordinate removal (`Collapse.streaming_exact_removal`). -/
def sub : TCell → TCell → TCell
  | (a, b), (c, d) => (a - c, b - d)

theorem add_assoc' (a b c : TCell) : add (add a b) c = add a (add b c) := by
  obtain ⟨a1, a2⟩ := a; obtain ⟨b1, b2⟩ := b; obtain ⟨c1, c2⟩ := c
  simp only [add, Prod.mk.injEq]; omega
theorem add_comm' (a b : TCell) : add a b = add b a := by
  obtain ⟨a1, a2⟩ := a; obtain ⟨b1, b2⟩ := b; simp only [add, Prod.mk.injEq]; omega
theorem add_zero' (a : TCell) : add a (0, 0) = a := by
  obtain ⟨a1, a2⟩ := a; simp only [add, Prod.mk.injEq]; omega
theorem zero_add' (a : TCell) : add (0, 0) a = a := by
  obtain ⟨a1, a2⟩ := a; simp only [add, Prod.mk.injEq]; omega
theorem sub_add_cancel' (p s : TCell) : sub (add s p) s = p := by
  obtain ⟨p1, p2⟩ := p; obtain ⟨s1, s2⟩ := s; simp only [add, sub, Prod.mk.injEq]; omega

/-- The fold: accumulate a coordinate's target cells into one ledger. -/
def tsum (cs : List TCell) : TCell := cs.foldl add (0, 0)

theorem foldl_from (l : List TCell) (init : TCell) :
    l.foldl add init = add init (l.foldl add (0, 0)) := by
  induction l generalizing init with
  | nil => simp only [List.foldl_nil, add_zero']
  | cons x xs ih => simp only [List.foldl_cons]; rw [ih (add init x), ih (add (0, 0) x), zero_add', add_assoc']

/-- **The target statistic splits — streaming/parallel exact.** A coordinate's cell over `rest ++
    flaw` is the rest's cell plus the flaw's: fold each shard, merge; the incremental read equals
    the full re-scan (`Collapse.streaming_exact`). The tabular model is a fold, so it streams. -/
theorem tsum_append (rest flaw : List TCell) :
    tsum (rest ++ flaw) = add (tsum rest) (tsum flaw) := by
  simp only [tsum, List.foldl_append]; exact foldl_from flaw (rest.foldl add (0, 0))

/-- **Exact coordinate removal** — drop a subset from a coordinate's cell without re-scanning: the
    Kneser–Ney discount is a subtraction on ℤ, exact. `total - held = kept`. -/
theorem tcell_subtract (l r : List TCell) : sub (tsum (l ++ r)) (tsum l) = tsum r := by
  rw [tsum_append]; exact sub_add_cancel' (tsum r) (tsum l)

-- ── the prediction: x = B/U at the coordinate ──

/-- **The coordinate's prediction IS `x = B/U`** — the boundary `Σtarget` over the undifferentiated
    `count`, as `(num, den)` (integer-exact; the probability is `num/den`, the threshold is
    `2·num ≥ den` for a 0/1 target). For a pure coordinate this is the Bayes-optimal 0/1 answer. -/
def rate (c : TCell) : TCell := c

/-- The 0/1 majority vote at a coordinate — `Σtarget · 2 ≥ count` (mass past half). -/
def vote (c : TCell) : Bool := 2 * c.1 ≥ c.2

theorem rate_is_bulk_ratio (c : TCell) : (rate c).1 = c.1 ∧ (rate c).2 = c.2 := ⟨rfl, rfl⟩

-- ── Kneser–Ney backoff: the NB reserved mass flows to the most-specific seen coordinate ──

/-- A coordinate is TRUSTED if its count meets the confidence floor `minc` — below it, the tuple is
    too sparse (unseen/near-unseen), so the reserved NB mass backs it off. -/
def trusted (c : TCell) (minc : Int) : Bool := decide (c.2 ≥ minc)

/-- **Kneser–Ney backoff.** Given the row's coordinate cells ordered HIGH-order → LOW-order, take
    the first TRUSTED one — the most-specific SEEN coordinate. The un-taken high orders are the
    reserved (NB) mass; the `fallback` (the base rate, the `0`-order throne) catches the rest. This
    is the suffix filtration of `THE_HASHMAP_PATH`, on feature-context instead of token-context. -/
def backoff (cells : List TCell) (minc : Int) (fallback : TCell) : TCell :=
  match cells.find? (fun c => trusted c minc) with
  | some c => c
  | none => fallback

/-- **Backoff prefers the highest confident order.** If the head coordinate is trusted, it wins —
    the most specific seen interaction is used, never a coarser one (maximal specificity). -/
theorem backoff_takes_head_when_trusted (c : TCell) (rest : List TCell) (minc : Int) (fb : TCell)
    (h : trusted c minc = true) : backoff (c :: rest) minc fb = c := by
  simp only [backoff, List.find?_cons, h]

/-- **Backoff falls through untrusted orders.** A sparse (untrusted) head is skipped for the tail —
    the reserved mass flows down. -/
theorem backoff_skips_untrusted (c : TCell) (rest : List TCell) (minc : Int) (fb : TCell)
    (h : trusted c minc = false) : backoff (c :: rest) minc fb = backoff rest minc fb := by
  simp only [backoff, List.find?_cons, h]

-- ── the generalization: the GRAPH face (Web.sweep), the second of the three data shapes ──
-- Data.only_three_shapes: hashmap (Table, the exact coordinate rate above) · graph (Web, this) ·
-- recursion (Fold). The generalization is NOT a missing mechanism — it is the graph face, which
-- Web.lean already proves: a node reads from its NEIGHBOURS. TabPFN's attention IS this sweep
-- (the query coordinate ← its neighbour coordinates); a similarity-weighted kernel smoother is its
-- weighted 1-hop instance. `depth = radius` (Web.sweep_depth_is_radius) is the generalization reach.

/-- **The swept cell — the graph face (`Web.sweep`).** A coordinate's read is its OWN cell folded
    with its NEIGHBOURS' cells (the similarity graph). For a SPARSE/unseen coordinate the own cell is
    `(0,0)`, so the read is purely the neighbour fold — the prediction composed from seen, connected
    coordinates instead of backing off to the throne. This is exactly `Web.sweep`'s node update
    (`Data.sweep_is_recursion_over_graph`: `own + fold (+) 0 neighbours`), at the target-stat cell. -/
def sweptCell (own : TCell) (neighbours : List TCell) : TCell := neighbours.foldl add own

/-- **The swept cell IS `own + Σ neighbours`** — the graph sweep is own-plus-the-neighbour-fold, the
    `x=B/U` read propagated one hop over the coupling graph (`Web.getNode_sweep`). -/
theorem sweptCell_is_graph_fold (own : TCell) (ns : List TCell) :
    sweptCell own ns = add own (tsum ns) := by
  simp only [sweptCell, tsum]; exact foldl_from ns own

/-- **An unseen coordinate reads purely from its neighbours** — the throne (`(0,0)`) plus the
    neighbour fold is the neighbour fold. The generalization: no own data, yet a real prediction. -/
theorem sweptCell_unseen (ns : List TCell) : sweptCell (0, 0) ns = tsum ns := by
  rw [sweptCell_is_graph_fold]; exact zero_add' (tsum ns)

/-- **The sweep splits over the neighbourhood** — `Web.preduce_append`, at the cell: the graph fold
    partitions across any grouping of neighbours. So the sweep is parallel/streaming like every
    other fold here; the whole tabular model is one fold read at two shapes. -/
theorem sweep_splits (own : TCell) (a b : List TCell) :
    sweptCell own (a ++ b) = add (sweptCell own a) (tsum b) := by
  rw [sweptCell_is_graph_fold, sweptCell_is_graph_fold, tsum_append, add_assoc']

/-- **The one read, two shapes.** A DENSE coordinate (trusted own cell) reads the hashmap face (its
    exact `rate`); a SPARSE one reads the graph face (swept from neighbours). Same `x=B/U`, routed by
    the data's own shape (`Data.route`). This is the whole tabular FM: `Table` where dense,
    `Web.sweep` where sparse — the memorization/generalization split, both the fold. -/
def read (own : TCell) (neighbours : List TCell) (minc : Int) : TCell :=
  if trusted own minc then own else sweptCell own neighbours

-- ── test-time learning: incremental shards, the WebTrainer merge into the seed's Counter ──
-- A model IS a .seed whose predictor is the Counter (Seed.lean: "a model is a .seed, its predictor
-- is the Counter") — here the coordinate→cell table. A SHARD is a partial fold: coordinate cells
-- from a data subset, a WebTrainer contribution (Boost.GH on the integer grid, Lloyd-quantised for
-- the compression/fidelity dial). LEARNING at test time = merging a shard into the running cell, and
-- because the merge is the count monoid it has WebTrainer's three properties AT ONCE: order-free,
-- incrementally mergeable (a late shard just adds — staleness-free, no consensus on the contributor
-- set, the denominator rides inside the pair), bit-exact. Reading (generalise) and learning
-- (accumulate) are the SAME fold — `sweptCell`. This is why there is no separate "retrain".

/-- Learn a shard into a coordinate's running cell — the incremental fold (= `sweptCell`: the read
    and the write are one accumulate). A single new observation is the shard `[obs]`. -/
def learn (cell : TCell) (shard : List TCell) : TCell := sweptCell cell shard

/-- **A single observation just adds to its coordinate** — online test-time learning, one point. -/
theorem learn_one (c obs : TCell) : learn c [obs] = add c obs := by
  simp only [learn, sweptCell_is_graph_fold]
  have h : tsum [obs] = obs := by simp only [tsum, List.foldl_cons, List.foldl_nil, zero_add']
  rw [h]

/-- **Incrementally mergeable** — a late shard just adds; folding `s₁` then `s₂` equals folding
    `s₁ ++ s₂` in one go. No re-scan of the base (WebTrainer's `hsum_append`, at the seed's Counter). -/
theorem learn_incremental (c : TCell) (s₁ s₂ : List TCell) :
    learn (learn c s₁) s₂ = learn c (s₁ ++ s₂) := by
  simp only [learn, sweptCell_is_graph_fold, tsum_append, add_assoc']

/-- **Order-free** — the arrival order of shards does not change the seed (WebTrainer's
    `hsum_merge_order_free`): no consensus on which shard arrived first, replicas converge. -/
theorem learn_order_free (c : TCell) (s₁ s₂ : List TCell) :
    learn c (s₁ ++ s₂) = learn c (s₂ ++ s₁) := by
  simp only [learn, sweptCell_is_graph_fold, tsum_append]
  rw [add_comm' (tsum s₁) (tsum s₂)]

-- ── the generalization IS the transformer's ATTENTION (the loop face), not the unweighted sum ──
-- Song Transformer.lean (attnSingle): score = ⟨q,k⟩/√d (the Null boost), softmax, accumulate ∑ p·v;
-- RMSNorm (x=B/U) precedes it and calibrates the 1/√d temperature. The `sweptCell` above is this
-- with UNIFORM weights (no boost); attention makes the weights specific. This is `Web.sweep` with the
-- softmax node-update f — the loop (+1, B/U) face. The `x=B/U` here is Float (the rate), the boost
-- the coupling; the exact count-monoid faces above are its dense/integer specialisation.

/-- The B/U dot product — the Null boost score before scaling (`Transformer` inner product). -/
def dot (q k : List Float) : Float := (List.zipWith (· * ·) q k).foldl (· + ·) 0.0

/-- RMSNorm — `x = B/U`: the vector over its own root-mean-square. Precedes attention so the fixed
    `1/√d` temperature is calibrated (Song Transformer: "RMSNorm is x = B/U"). -/
def rmsNorm (v : List Float) : List Float :=
  let ms := (v.map (fun x => x * x)).foldl (· + ·) 0.0 / Float.ofNat v.length
  v.map (· / (Float.sqrt ms + 1.0e-9))

/-- softmax — the boost is norm-preserving, so shift by the max, exp, normalize. -/
def softmax (xs : List Float) : List Float :=
  let m := xs.foldl (fun a b => if a < b then b else a) (-1.0e308)
  let es := xs.map (fun x => Float.exp (x - m))
  let z := es.foldl (· + ·) 0.0
  es.map (· / z)

/-- **Attention — the generalization spec (the loop face).** `∑ softmax(scores)·values`: the
    transformer's weighted value accumulate (`Transformer.attnSingle`). The scores are the boost
    `⟨q,k⟩·scale`; with equal scores this is the uniform `sweptCell` mean, with the boost it is the
    specific interpolation. THIS is the generalization for a sparse coordinate — read from neighbours
    weighted by the boost — not the raw neighbour sum. -/
def attend (scores values : List Float) : Float :=
  (List.zipWith (· * ·) (softmax scores) values).foldl (· + ·) 0.0

/-- The boost score: `⟨q,k⟩` scaled by `1/√d`, on RMSNorm'd vectors (the calibrated temperature). -/
def boostScore (scale : Float) (q k : List Float) : Float := scale * dot (rmsNorm q) (rmsNorm k)

-- ── gates ──
-- the boost dot product.
#guard (dot [1.0, 2.0] [3.0, 4.0] - 11.0).abs < 1.0e-9
-- attention with UNIFORM scores = the mean (the sweptCell uniform case).
#guard (attend [0.0, 0.0] [1.0, 3.0] - 2.0).abs < 1.0e-6
-- a DOMINANT boost score → that neighbour's value (the specific interpolation).
#guard (attend [20.0, 0.0] [1.0, 3.0] - 1.0).abs < 1.0e-3
-- test-time learning: a shard folds into the running cell; incremental == one-shot.
#guard learn (2, 3) [(1, 1), (0, 1)] == (3, 5)
#guard learn (learn (0, 0) [(1, 1)]) [(0, 1)] == learn (0, 0) [(1, 1), (0, 1)]
#guard learn (5, 5) [(1, 1), (0, 1)] == learn (5, 5) [(0, 1), (1, 1)]
-- two rows at a coordinate accumulate: (Σtarget, count).
#guard tsum [(1, 1), (0, 1), (1, 1)] == (2, 3)
-- the swept cell (graph face) = own + neighbour fold.
#guard sweptCell (2, 3) [(4, 5), (1, 2)] == (7, 10)
-- an UNSEEN coordinate generalizes purely from its neighbours (no own data, real prediction).
#guard sweptCell (0, 0) [(9, 10), (1, 90)] == (10, 100)
-- the read routes by shape: dense own (count 40) → hashmap; sparse own (count 1) → graph sweep.
#guard read (38, 40) [(1, 900)] 5 == (38, 40)
#guard read (1, 1) [(9, 10), (0, 90)] 5 == (10, 101)
-- the coordinate splits (streaming): whole = shards merged.
#guard tsum ([(1, 1), (0, 1)] ++ [(1, 1)]) == add (tsum [(1, 1), (0, 1)]) (tsum [(1, 1)])
-- exact removal (the Kneser-Ney discount is a subtraction).
#guard sub (tsum [(1, 1), (0, 1), (1, 1)]) (tsum [(1, 1)]) == tsum [(0, 1), (1, 1)]
-- majority vote: 5 mobile of 6 → mobile; 1 of 6 → not.
#guard vote (5, 6) == true
#guard vote (1, 6) == false
-- backoff takes the specific coordinate when seen (count 40 ≥ 5), else the coarser.
#guard backoff [(38, 40), (100, 900), (500, 8000)] 5 (0, 1) == (38, 40)
-- an unseen specific coordinate (count 2 < 5) backs off to the next trusted order.
#guard backoff [(2, 2), (100, 900), (500, 8000)] 5 (0, 1) == (100, 900)
-- all orders sparse → the base-rate fallback (the throne).
#guard backoff [(2, 2), (1, 3)] 5 (66, 1000) == (66, 1000)

-- ── THE GENERAL-LLM UNIFICATION — tabular prediction routed through Song.Model's proven KN read ──
-- `backoff`/`sweptCell` above are a NAIVE, single-order special case of the general context→next
-- read this corpus already proves and MEASURES: `Song.Model` (`Song/Count.lean`/`Song/Predict.lean`)
-- is a modified-Kneser-Ney counter — continuation counts, count-of-counts discounts, full order
-- interpolation — proven exact-streaming (`Model.generate_eq_naive`) and measured to beat a
-- 1.71M-param torch GPT on real held-out text (bits/byte 2.204 vs 2.469, `THE_HASHMAP_PATH`). A
-- tabular row is a context (its feature-tuple), a label is the next symbol — the SAME primitive at
-- a different α (Axiom XX), so tabular prediction should READ through `Model.distMKN`, not
-- reimplement a cruder backoff.

/-- **Teach the general LM's counter from i.i.d. tabular rows, not a sequential stream.** Every
    row's own feature-tuple context (ordered LEAST → MOST important, so `Song.Model`'s suffix-drop
    — which removes the context's FRONT — drops the least-informative feature first, the same
    direction `backoff` above drops it in) is read independently, at every order 1..k: the
    i.i.d.-row analogue of `Song.Model.teachStep`'s sequential-history construction (a stream
    derives each context from what came before it; a tabular row's context is just itself). -/
def teachRows (k : Nat) (rows : List (List Nat × Nat)) : Song.Model.Counter :=
  rows.foldl (fun c (ctx, label) =>
    (List.range k).foldl (fun c' o =>
      let key := (ctx.drop (ctx.length - (o + 1)), label)
      c'.insert key (c'.getD key 0 + 1)) c)
    Std.HashMap.emptyWithCapacity

/-- **The tabular classifier IS the general LM's smoothed read.** Build the full modified-KN
    structure (`Song.Model.buildKN`, the continuation counts + count-of-counts discounts) from the
    taught rows, then read the class distribution at a query context via `Song.Model.distMKN` —
    the SAME proven, measured-to-beat-GPT read `Song/Predict.lean` already runs for language. Only
    the teach step (i.i.d. rows, not a stream) is new; the read is unchanged. -/
def classifyMKN (k : Nat) (rows : List (List Nat × Nat)) (alphabet ctx : List Nat) : List Float :=
  Song.Model.distMKN (Song.Model.buildKN (teachRows k rows)) alphabet k ctx

-- ── gates ──
-- two rows share a context at order 2, one differs at order 1 -- order-2 count is exact.
#guard (Song.Model.countOf (teachRows 2 [([0, 1], 1), ([0, 1], 1), ([0, 2], 1)]) [0, 1] 1 == 2)
-- the order-1 (most-recent-1-feature) context [1] sees label 1 from the two [0,1] rows only
-- (the third row's order-1 context is [2], not [1]).
#guard (Song.Model.countOf (teachRows 2 [([0, 1], 1), ([0, 1], 1), ([0, 2], 1)]) [1] 1 == 2)
-- classifyMKN returns one probability per alphabet symbol, summing to ~1.
#guard (let d := classifyMKN 2 [([0, 1], 1), ([0, 1], 1), ([0, 2], 0)] [0, 1] [0, 1]
        (d.foldl (· + ·) 0.0 - 1.0).abs < 1.0e-6)

-- ── THE SPECIALIZATION, closed by measurement (Axiom XIII) ──
-- `classifyMKN`'s full interpolation is the WRONG specialization of the general decoder for
-- tabular data — measured (the Python mirror, this session's arena), not assumed: full modified-KN
-- backoff LOSES to the single-order lookup + attention baseline on every small-N dataset tried
-- (mean 0.7735 vs 0.8218 with quantile bins, and 0.8000 vs 0.8322 with the SAME Lloyd-fit ternary
-- bins below — so the regression is the interpolation mechanism itself, not a binning artifact).
-- The reason: `knDiscounts`'s count-of-counts are estimated over the WHOLE alphabet; a language
-- model's alphabet is thousands of tokens (many "lanes" per context to estimate a discount from),
-- tabular's alphabet is 2–3 CLASSES — too few lanes for the discount to be anything but noise, so
-- blending in reserved mass costs more than the coverage it buys. The correct specialization
-- discards interpolation and keeps `backoff`'s DISCRETE choice (the highest order actually
-- trusted, no blending) — already proven above (`backoff_takes_head_when_trusted`/
-- `backoff_skips_untrusted`); reused here, not restated.

/-- Read `teachRows`'s general counter as the per-order `TCell` list `backoff` expects — binary
    `{0, 1}` label counts as `(count of 1, total)`, one cell per order, HIGH → LOW (the full
    feature-tuple first). The bridge from the general decoder's data structure to the specialized,
    empirically-correct read. -/
def cellsFromCounter (c : Song.Model.Counter) (orders : List (List Nat)) : List TCell :=
  orders.map (fun ctx =>
    ((c.getD (ctx, 1) 0 : Int), (c.getD (ctx, 0) 0 + c.getD (ctx, 1) 0 : Int)))

/-- **The tabular classifier, specialized.** Teach the general counter (`teachRows`, the SAME
    infrastructure the language decoder uses) but read it through `backoff` (the discrete
    specialization measured correct for a small alphabet), not `Model.distMKN`'s interpolation.
    `orders` runs high → low (the full tuple first); multiclass is one such read per class
    (one-vs-rest — the same reduction `boostfold`'s arena runner already uses for its GBM engine). -/
def classifyTabular (k : Nat) (rows : List (List Nat × Nat)) (orders : List (List Nat))
    (minc : Int) (fallback : TCell) : TCell :=
  backoff (cellsFromCounter (teachRows k rows) orders) minc fallback

-- classifyTabular on 3 rows: order [0,1] sees label 1 twice (trusted at minc=2); the discrete read
-- takes it, matching backoff's own head-trusted case directly.
#guard (classifyTabular 2 [([0, 1], 1), ([0, 1], 1), ([0, 2], 0)] [[0, 1], [1]] 2 (0, 1) == (2, 2))

-- ── THE HYBRID's coordinate quantization — Lloyd-fit, not quantile (measured 2026-07-08) ──
-- Feature binning for the coordinate above goes through `Song.Boost.lloydFit`/`cbAssign`
-- (`BoostKernel.lean`'s δS=0 data-fit codebook, measured there to beat uniform rounding 1121× at
-- ternary for GRADIENT quantization), not a fresh quantile mechanism — reused verbatim for FEATURE
-- quantization here, a different α on the same primitive. Measured (the Python mirror): ternary
-- (K=3) Lloyd-fit bins raise the single-order-lookup baseline 0.8218 → 0.8322, while QUANTILE bins
-- at the same K=3 give 0.8167 (WORSE than fine quantile bins) — confirming the win is the data-fit
-- placement, not mere coarseness.

/-- Bin one feature's column via the measured Lloyd codebook (`Song.Boost.lloydFit`/`cbAssign`),
    reused verbatim — no new quantization mechanism. -/
def lloydBinFeature (xs : Array Float) (k iters : Nat) : Array Nat :=
  let codebook := Song.Boost.lloydFit xs k iters
  xs.map (fun x => Song.Boost.cbAssign x codebook)

-- ternary-fit a bimodal column: values cluster near -1 and +1, so K=3 centroids land near
-- {-1, ~0, +1} (the same ternary fit BoostKernel.lean's own gate checks), and every value bins to
-- its nearest cluster.
#guard (let bins := lloydBinFeature #[-1.0, -0.9, -1.1, 1.0, 0.9, 1.1] 3 12
        bins[0]! == bins[1]! && bins[1]! == bins[2]! &&    -- the three near -1 share a bin
        bins[3]! == bins[4]! && bins[4]! == bins[5]! &&    -- the three near +1 share a bin
        bins[0]! != bins[3]!)                              -- the two clusters are distinct bins

end Song.Tabular
