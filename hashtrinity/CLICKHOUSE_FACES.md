# ClickHouse execution primitives → HashTrinity faces

The catalogue: decompose each of ClickHouse's primary execution primitives into its HashTrinity
faces (see `FACES.md`), pin the proof grounding, and record status. The point of the exercise (the
sanguine loop): each primitive is a fresh benchmark that should expose the next theorem gap, and each
formalization pays across the whole class (hashbrown / ClickHouse / rayon).

Every primitive is a *spectrum* — a superposition of the three top faces (LOOKUP / REDUCE / STREAM),
routed. None is a single face.

| CH primitive | frequencies (faces) | HashTrinity | proof | status |
|---|---|---|---|---|
| **GROUP BY** (hash agg) | STREAM scan + LOOKUP·−1 route-by-home + REDUCE·by-key per bucket (disjoint = ·0 no merge) | `FreqMap::count_par` (two-level, group probe) | `GroupProbe` + `PartitionBandwidth` + `AggregationBound` | **DONE — 5.84 ns/row, 2.5× CH; 40× HashDOS-immune** |
| **DISTINCT / uniq** | GROUP BY without the count | the same two-level, `set_by` face | `AggregationBound` (linear build under attack) | design = GROUP BY; bench next |
| **JOIN** (hash join) | build = REDUCE·by-key; probe = STREAM lookup; NB face (2^-64 fp) | `FreqMap` build + `get` probe (`examples/join.rs`) | `GroupProbe` (16-wide glance miss filter) + `home_balanced` | **DONE — build 22.1 probe 11.4 ns/key, beats hb (26.1/12.0). The group probe folds uniformly (no identity-home block) — the earlier CoordMap spin was the wrong face.** |
| **ORDER BY / sort** | the radix digits ARE the sort; partition by home = a radix pass; top-k = the floor | `RadixDescent` (digit descent) + `encircle_floor` / `resolve` (fold-min) | `RadixDescent.digits_separate`; `Federate.resolve_order_free` (order-free floor) | **gap — sort-as-descent unproven; top-k done** |
| **WHERE / filter** | STREAM scan + SIMD mask (movemask) + compaction | `encircle` with a filtering residual + `SimtSelect.movemask` | `SimtSelect.movemask_schedule_free` | partial (movemask proven; filter face unbenched) |
| **vectorized scan** | STREAM block + SIMD group-probe | `encircle` (parallel block reduce) | `Web.preduceAt_schedule_free` | done (encircle wins) |
| **prefetch look-ahead** | the Little's-Law pipeline depth in the hot loop | `get_each`'s `P`-deep prefetch | `MemoryLevelParallelism.optimal_depth_hides` | **gap — proven, NOT deployed in `add()`** ← point (b) |

## The three open points (this thread)

- **(a) `FreqMap::count_par` — DONE.** The two-level parallel GROUP BY is a pooled library method on the
  group-probe engine, serial fallback below the `GatherCrossover` crossover. Returns disjoint per-bucket
  `FreqMap`s. 5.84 ns/row @100M.
- **(b) prefetch pipeline in `add()`.** The one *random* single-thread gap vs ClickHouse (moderate
  cardinality, CH-1T 8.0 vs coord 12.3) is that `add()` stalls on each miss; `get_each` hides it with
  the `P`-deep prefetch pipeline (`optimal_depth_hides`, proven). Deploy the same look-ahead in the
  aggregation build loop (`add_each(keys)` batched, prefetch the home line `P` keys ahead).
- **(c) this catalogue** — done. JOIN and sort-as-descent are the next fresh benchmarks: each should
  expose its theorem gap (join partition skew bound; sort = radix-descent depth) the way GROUP BY
  exposed `AggregationBound`.

## The recurring lesson (`FACES.md`)

Every ClickHouse primitive that looks like "one operation" is a spectrum. Route each frequency to its
face — parallel and `CoordMap` by default. Collapsing the spectrum into one face is the wrong-face bug.
