# Attribution

What this repository builds on, where each piece came from, and under which licence.
Dependencies and their licences are in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## 1. Auto (RightNow-AI/auto), Apache-2.0

`autofold` implements the architecture of *Auto: The AGI Compiler*: the record, the admission guard, the
distilled model, the contract gate, the ratchet, the artifact store, the spend ledger and program synthesis.

- Upstream: <https://github.com/RightNow-AI/auto>, paper arXiv:2607.04542.
- Upstream licence: Apache-2.0, `LICENSE` at the repository root, "Copyright 2026 RightNow AI". The upstream
  repository has no `NOTICE` file (checked 2026-11-29 on the GitHub contents listing).
- How it was done: implemented in this repository from the published specification (the upstream `spec/` documents,
  the ADRs and the paper), in Rust. The ADRs and metrics the source comments cite are `spec/artifact.md`,
  `spec/contract.md`, `spec/synthesis.md`, `trace.md`, ADR-0005, ADR-0009, ADR-0018, ADR-0021 and metrics
  M1, M9, M13, M17, H1, H3.
- The upstream licence and attribution are retained in [`NOTICE`](NOTICE) and in this file.

Two parts follow the specification closely:

| Part | Where | Specification |
|---|---|---|
| Hashed-trigram featurizer: lowercase text, sliding 3-byte window, FNV-1a-32, `hash % n_buckets`, occurrence count as the feature value | `autofold/src/lib.rs` | Auto ADR-0009 |
| Verdict rule: Fail beats Inconclusive beats Pass, and both Fail and Inconclusive block emit; pure-integer escape-hatch math; regex scope check; content-hash check on artifact read | `autofold/src/contract.rs`, `autofold/src/artifact.rs` | Auto ADR-0018 and `spec/contract.md`, `spec/artifact.md` |

A line-overlap check against upstream (2026-11-29, upstream `HEAD`, lines of 35+ characters in `.rs`, `.md`,
`.toml`) found 6 shared lines in 4 files, all generic (`pub fn to_bytes(&self) -> Vec<u8> {`,
`#[derive(Debug, Clone, Copy, PartialEq)]`, a test `panic!` arm, `let re = match regex::Regex::new(pattern) {`).
The shared 8+ character identifiers (11) follow the specification's vocabulary: `Artifact`, `Contract`,
`DistillError`, `evaluate`, `featurize`, `from_bytes`, `Registry`, `RegistryError`, `signature`, `synthesize`,
`to_bytes`.

## 2. Gradient-boosting formulas (`boost`)

The leaf-value Newton step `-sum(grad) / (sum(hess) + lambda)`, the histogram split search, the histogram-subtraction
idea, the L1 soft-threshold leaf value, and the categorical target statistic are formulas reimplemented from
these projects' published algorithms. The sources are named in the doc comments of `boost/src/lib.rs` (the code
now lives in [`webfold-ai/boost`](https://github.com/webfold-ai/boost), which `autofold` depends on at a pinned
revision):

| Formula | Project | Source named in the code | Project licence |
|---|---|---|---|
| Leaf value, split gain, L1 threshold | XGBoost | `src/tree/param.h` (`CalcWeight`, `CalcGain`, `ThresholdL1`) | Apache-2.0 |
| Histogram split search, histogram subtraction | LightGBM | `src/treelearner/feature_histogram.hpp` (`CalculateSplittedLeafOutput`) | MIT |
| Newton leaf solve, categorical target statistic | CatBoost | `online_predictor` (`SolveNewtonEquation`), the CatBoost paper | Apache-2.0 |

The code is written on the `apeiron` table primitive. No source file from these projects is included.

## 3. GPU kernels (`boost/gpu/`)

`tree_infer.cu`, `tree_infer.comp.glsl` and `vulkan_host.rs` are in-house, written for the `song` project (same
owner) and moved here; the file headers and `boost/gpu/README.md` say so. `vulkan_host.rs` contains standard
Vulkan host boilerplate (instance, device, buffer and pipeline setup through the `ash` crate, shaders compiled with
`shaderc`). The `ash` and `shaderc` crates are named in `vulkan_host_Cargo.toml.example` and are not part of the
workspace build. See the owner confirmation below on the origin of this host code.

## 4. Lean proofs (`proofs/`)

The proof files are in-house work. They import `Mathlib` (Apache-2.0) and the in-house modules `Song.*` and
`Substrate.*`. The imports `Closures.Applied.SanguineEncryption`, `Song.Seal`, `Song.Predict`, `Song.Count`, `Substrate.Collapse`, `Substrate.CollapseCore`,
`Substrate.StationaryPhase.Selection` and `Substrate.Algebra.QuantumClassicalIsomorphism` are modules that are not in
this repository, and there is no `lakefile` here, so the proofs do not build in this repository. They are included as
documentation of the guarantees the crates rest on, and `cargo` does not compile them.

## 5. In-house material moved here

- `docs/hashtrinity/*` are in-house design notes moved from the `hashtrinity` repository of the same owner. That
  code now lives in `apeiron::map::hashtrinity`. Benchmark documents and logs that compared the table against named
  third-party products were removed from this repository (see the PR that made the change).
- `boost/examples/lloyd_resource_bench.rs` contains logic moved from `lorelake::checkpoint`, in-house, same owner,
  as its header says. It now lives in [`webfold-ai/boost`](https://github.com/webfold-ai/boost).
- `boost/src/quant.rs` and the `Song.*` references in `boost/src/lib.rs` are in-house, from the `song`
  project. They now live in [`webfold-ai/boost`](https://github.com/webfold-ai/boost).
- `docs/hashtrinity/README.md` describes `CountLM` as a port of the byte counter in the Sanguine proof corpus, and `proofs/TrainingCollapse.lean` names `platonic` as its reference implementation; both are in-house, same owner.
- `CODE_OF_CONDUCT.md` is adapted from the Contributor Covenant (<https://www.contributor-covenant.org>), which is published under CC BY 4.0.

## 6. Datasets

ClickBench, the OpenML arena tasks and TabArena are used by `boost/examples/`. They are loaded from local files
that the person running the example supplies. No dataset and no third-party model output is committed to this
repository, and the scripts that export them are not part of it.

## 7. Techniques from the literature

Split-conformal prediction (Vovk et al.; Lei et al., 2018), gradient boosting (Friedman, 2001), histogram-based
gradient-boosted trees (the XGBoost, LightGBM and CatBoost papers), trigram Jaccard distance, and bottom-up enumerative
program synthesis are implemented from their published descriptions.

## Licence history

Git history of this repository: `MIT OR Apache-2.0` from 2026-07-23 (`LICENSE-APACHE` and `LICENSE-MIT`), then
Apache-2.0 only from 2026-11-07, when the `LICENSE-MIT` files were removed. The wider Webfold repositories were
released under `FSL-1.1-ALv2` from 2026-09-26 before moving to Apache-2.0 (2026-11-07 to 2026-11-12); that version
carries the Functional Source License and is not OSI-approved, so a non-OSI-licensed version of the Webfold code
exists in history. The text of that licence does not appear in this repository's own git history.

## Owner confirmations

- The copyright holder is TWN Group Pty Ltd and the year is 2026, as written in `LICENSE`, `LICENSE-APACHE` and `NOTICE`.
- Every contributor to this repository, and the owner of the in-house projects it was moved from (`hashtrinity`, `song`,
  `lorelake`), consents to the Apache-2.0 licence, including for the periods under `FSL-1.1-ALv2`.
- `boost/gpu/*` and `boost/src/quant.rs` were written in-house in the `song` project, and `vulkan_host.rs` was
  not copied from an outside sample. They now live in [`webfold-ai/boost`](https://github.com/webfold-ai/boost).
- `security@twn.systems` (named in `SECURITY.md`) is a live mailbox.
