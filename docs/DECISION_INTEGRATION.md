# AutoFold combined review candidate

This is a separate candidate, not a production merge or deployment. Exact
baseline `7ddad68a6bb7c65f83aeb5938ed8cd24412a1720`; correctness source
`2d3b608d2e045378339c10b3b382f8f88b246a6e` is the parent.
Inherited source heads:

- Allocation/readout `f6b61b333ea505d9744b86b8533133f79fc36973`: scalar
  quantile-edge bin lookup and reduced softmax allocation via Boost
  `44076892c0be3620babe46c0f1f7c02fe38ab7c1`, exact changed Cargo manifest and
  lock, and offline artifact inference benchmark.
- Exact historical observation `d86918555586ac4748aa2900a7f3c73ffaf73078`:
  case-sensitive trace observation matching and explicit repeated divergence;
  synthetic trace benchmark. A historical fact is not evidence of current
  external state, and this change neither calls tools nor creates authority.
- Correctness branch: fit-only full-hash membership before modulo bucketing;
  dual global guard plus stricter same-class witness support; no invented
  codebook coordinate from unknown words. See [correctness receipt](DECISION_CORRECTNESS.md).

The allocation lib.rs and correctness lib.rs changes merged cleanly with
`git merge-file` (exit 0). The inherited scalar parity test's reference
featurizer now reads the corrected witnessed basis; its independent vector
quantile reference, raw probability bits and global guard equality remain
asserted. Trace changes are disjoint. No unrelated changes or dependency
substitutions. The prior source branches and receipts remain separate.

## Executed

- Direct pinned Rust 1.97.0 native suite with exact revised Boost source
  hash `8a147fff2275a11752bbfb020c885c30e4f774a6` and original other rlibs:
  224 passed, zero failed, one ignored manual benchmark.
- Initially the locked offline Cargo request correctly failed because the
  exact new Boost revision was not cached. Then
  `cargo test --locked -p autofold --lib --release` successfully fetched
  official pinned dependencies including exact Boost revision and
  serde_json 1.0.154, compiled, and passed 224 tests, zero failures, one ignored.
- Independently `cargo test --locked --offline -p autofold --release --all-targets`
  then passed the same library suite and compiled all six example targets,
  including both inherited benchmarks. Cargo files remained exact:
  lock Git blob `56a14ec55106a30ab4a7801de596d6dbc6d53b06`,
  manifest Git blob `db2d02f083e24e0cc3b48f316479bff94b88781b`.
- Manual frozen benign fixture produced the same counts as the separate
  correctness branch: 16 known, 12 novel; unit served 17, correct 15, novel
  refused 11; dual certain 15, correct 14, novel not certain 12. No tuning
  on the 28 labels. One direct integrated run measured 1,006 ns unit and
  44,332 ns dual per decision; this is a measurement, not a median or
  production SLA. The separate correctness receipt has alternating medians.

All examples ran as test harnesses only; no external systems, production
actors, user traces or real tools were invoked. Existing artifacts must be
rechecked under the corrected evaluator. This integration retains the
original Guardfold dependency and admission rule; it is not a generalized
OOD guarantee or release approval.
