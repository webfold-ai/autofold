# Documentation index

Documentation for this bundled release, gathered here so it's easy to find in one place
regardless of which crate it originally shipped with.

- [`DELAYED_DEPENDENCIES.md`](DELAYED_DEPENDENCIES.md) — what's deliberately not in this release
  yet, and why (in-house crates pending their own release, a deferred consensus-verification
  capability).
- [`hashtrinity/`](hashtrinity/) — design notes for the shared table primitive `autofold` and
  `boostfold` are built on. **These describe the port that now lives in
  `apeiron::map::hashtrinity`**; the crate itself is no longer vendored here, and these notes move
  to [`webfold-ai/apeiron`](https://github.com/webfold-ai/apeiron) with it — see
  [`STACK_MIGRATION.md`](STACK_MIGRATION.md) §5 (S4):
  - [`README.md`](hashtrinity/README.md) — overview and API
  - [`FACES.md`](hashtrinity/FACES.md) — the four merge faces (`set`/`count`/`link`/`keep`)
  - [`BENCHMARK.md`](hashtrinity/BENCHMARK.md), [`BENCH.md`](hashtrinity/BENCH.md) — performance
    methodology and results
  - [`GPU_PRIMITIVES.md`](hashtrinity/GPU_PRIMITIVES.md) — GPU-side primitives
  - [`CLICKHOUSE_FACES.md`](hashtrinity/CLICKHOUSE_FACES.md) — ClickHouse-oriented usage notes
  - [`MASQUERADE.md`](hashtrinity/MASQUERADE.md) — adversarial/fuzzing notes
  - [`FOLDTRAIN_HANDOFF.md`](hashtrinity/FOLDTRAIN_HANDOFF.md) — training-pipeline handoff notes
  - [`logs/`](hashtrinity/logs/) — raw benchmark run logs backing the above

For the crate-level architecture (the guard → GBM → contract → artifact pipeline, why
[`AutoUnit::distill`] refuses rather than silently degrading, what the guard's coverage guarantee
does and doesn't claim), see the top-level [`README.md`](../README.md) and the module-level
doc comments in [`autofold/src/`](../autofold/src/) — `lib.rs`, `contract.rs`, `ratchet.rs`,
`artifact.rs`, and `ledger.rs` each document the primitive they restand and the specific claim
it makes.

For this release's security posture, see [`../SECURITY.md`](../SECURITY.md) and
[`../THREAT_MODEL.md`](../THREAT_MODEL.md).
