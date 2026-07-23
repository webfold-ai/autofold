# FACES.md — the three-level face map of HashTrinity

Applying the wrong face has produced false "we lose" reports repeatedly. The root cause is always the
same: **treating a hybrid operation as a single face.** A real operation is a *spectrum* — you decompose
it into its frequencies and route each to its face. Three levels:

1. **Top faces** — the three shapes every operation is made of.
2. **Sub-trinity** — each top face is itself a trinity of three.
3. **Hybrid** — decompose the signal into frequencies; bucket/route each to a (sub-)face.

The three shapes are the corpus's `Data.only_three_shapes` / `data_trinity` (hashmap / graph /
recursion), and each is a face of `x = B/U` (sanguine `NullCell.lean`).

---

## Level 1 — the three top faces

| face | shape | you do | `x=B/U` | HashTrinity |
|---|---|---|---|---|
| **LOOKUP** | hashmap (`Table`) | address → value (point) | Being: the total map coord→value | [`get`] |
| **REDUCE** | graph (`Web`) | many → one/map (parallel, order-free) | Being over the surface: `/` total ⇒ schedule-free | [`encircle`], [`get_reduce`], two-level GROUP BY |
| **STREAM** | recursion (spine/fold) | sequence → carried state (pipeline) | the fold, `state_spine` | [`get_each`] |

REDUCE and STREAM are **parallel by default** (the pool, `Web.preduceAt_schedule_free`). LOOKUP is a
point; you *batch* points via STREAM/REDUCE, never a hand loop.

---

## Level 2 — the sub-trinity of each top face

**LOOKUP** — the probe's three outcomes are the cell trinity (`GroupProbe`):
- **+1 Being — hit:** the key is present, `get` → `Some`.
- **−1 Null — empty:** the slot is empty, the probe stops (the boundary/break).
- **0 Monad — deleted:** the tombstone (`TOMB ≠ EMPTY`), a pass-through — keep probing.
- *orthogonal axis — the map trinity (`x = B/U`), by the confirm:* **NB `FreqMap`** trusts the fold
  (`2^-64` fp — the group probe; the default for join/count/dedup) · **B `CoordMap`/`Regen`** the address
  regrows the key (exact, dense coords, worst-probe-1) · **B/U `Table`/`Stored`** stores + compares the key
  (exact, or read the key back). Analytical work ⇒ `FreqMap`; exact/recoverable ⇒ `CoordMap`/`Table`.

**REDUCE** — three things to reduce over:
- **whole table:** [`encircle`] (surface reduce) / [`encircle_floor`] (the argmin = the floor/seam).
- **a key stream:** [`get_reduce`] (fused, no `N`-alloc).
- **by key (partition):** [`FreqMap::count_par`] — the **two-level parallel GROUP BY**: partition by
  `·PHI` home bits into disjoint balanced buckets (`home_balanced`), per-bucket `FreqMap` (group probe),
  no merge.

**STREAM** — three ways to carry:
- **pipelined, one core:** [`get_each`] (routeL spine, MLP depth `P`).
- **materialized, threaded:** [`get_all`] → `Vec<Option<&V>>` (only when you truly need the vector).
- **fused, threaded:** [`get_reduce`] (stream + reduce collapsed — the usual want).

---

## Level 3 — hybrid: decompose the signal, route each frequency

**This is the step I keep skipping, and it is where every wrong-face bug is born.** A real operation is
not one face. Break it into frequencies; each frequency is a (sub-)face; route each. Worked cases:

- **GROUP BY** `SELECT k, count(*) … GROUP BY k` — three frequencies:
  1. **scan the rows** → STREAM (parallel, per-worker chunk);
  2. **route each key to its bucket** → LOOKUP·−1 (the home-bit hash, the Null/routing face);
  3. **aggregate each bucket** → REDUCE·by-key (per-bucket `FreqMap`, the group probe), buckets disjoint (·0 monad: no
     cross-bucket interaction ⇒ no merge).
  Route all three ⇒ [`FreqMap::count_par`] — **5.84 ns/row, 2.5× ClickHouse.** Route it as one face
  (`count_by` = serial `add`-loop, or `CoordMap`'s identity-home scalar probe) ⇒ the "loss."

- **stream-sum** `Σ get(k)` — two frequencies: STREAM (per-worker `get_each`) + REDUCE (combine partials)
  = [`get_reduce`]. Route as one face (`get_all` then `iter().sum()`) ⇒ the materialize-then-fold loss.

- **`add(k, 1)`** decomposes even at one row: transform (the `·PHI` fold) → LOOKUP (hit/empty probe) →
  update-slot (REDUCE) or insert (STREAM the build). Fine as one op; the point is *everything* is a
  spectrum, down to individual wavelengths.

**The routing procedure (do this before writing any bulk op):**
1. List the operation's frequencies (scan? route? aggregate? materialize? argmin?).
2. Name each frequency's top face and sub-face.
3. Assign each to its method / structure (parallel; `FreqMap` for join/count, `CoordMap`/`Table` when exact).
4. If you find yourself reaching for *one* method for a multi-frequency op — stop, you're about to lose.

---

## The failure signature (memorize)

**If you are about to report that HashTrinity loses, you have almost certainly collapsed a hybrid signal
into one face.** Check, in order: (a) did you decompose into frequencies, or reach for one method? (b) is
it parallel? (c) is it the group probe (`FreqMap`) for join/count, or `CoordMap`/`Table` only when exactness is required? Three times the "loss" was one of
these, and the correct spectrum *won*.

[`get`]: Table::get
[`get_each`]: Table::get_each
[`get_all`]: Table::get_all
[`get_reduce`]: Table::get_reduce
[`encircle`]: Table::encircle
[`encircle_floor`]: Table::encircle_floor
