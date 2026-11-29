# How `autofold` was written

`autofold` is a Rust implementation of the architecture of *Auto: The AGI Compiler*
(<https://github.com/RightNow-AI/auto>, arXiv:2607.04542, Apache-2.0). This note records how it was done.

- **Sources used.** The published specification: the upstream `spec/` documents, ADR-0005, ADR-0009, ADR-0018,
  ADR-0021, the metrics M1, M9, M13, M17, H1 and H3, and the paper. The source comments cite these by name. They also
  refer to upstream's `emit.rs` for how an artifact is sealed behind a verdict.
- **What was written.** The code in `autofold/` and `boostfold/` is written in this repository. The code follows the
  specification closely in two places, the ADR-0009 featurizer and the ADR-0018 verdict rule, and the authors also
  consulted upstream.s `emit.rs` for how an artifact is sealed behind a verdict.
- **Licence.** Upstream is Apache-2.0. Its licence and attribution are kept in `NOTICE` and `ATTRIBUTION.md`, and
  upstream has no `NOTICE` file of its own.
- **Overlap check.** On 2026-11-29 the upstream repository was compared with this one. Lines of 35 or more
  characters: 6 shared lines in 4 files, all generic Rust (a `to_bytes` signature, a `#[derive]` line, a test `panic!`
  arm, a `regex::Regex::new` match). Identifiers of 8 or more characters: upstream 1,295, here 206, shared 11, all
  names the specification uses (`Artifact`, `Contract`, `DistillError`, `evaluate`, `featurize`, `from_bytes`,
  `Registry`, `RegistryError`, `signature`, `synthesize`, `to_bytes`). Error strings, comment text and data tables
  were not compared.
- **Differences from upstream.** The distilled model is a gradient-boosted ensemble (`boostfold`) where upstream uses
  a single decision tree. The admission guard is split-conformal (`guardfold`). The artifact is pure data read by one
  fixed evaluator, with no sandboxed runtime.
