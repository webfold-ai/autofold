# Attribution of priors and lifted code

Not legal advice. Findings about lifted or adapted code need review by counsel before publication.
Anything not verified is marked **UNVERIFIED**. Produced by a repository audit on 2026-11-29 from the source
comments and git history; it records what the files say, not what the authors intended.

| # | What | Source | Licence | How much was read or copied | Permission |
|---|------|--------|---------|-----------------------------|------------|
| 1 | Whole architecture: record, admission guard, distilled model, contract gate, ratchet, artifact store, spend ledger, program synthesis | RightNow-AI/auto, "Auto: The AGI Compiler", [github.com/RightNow-AI/auto](https://github.com/RightNow-AI/auto), arXiv:2607.04542 (cited in the README and `autofold/Cargo.toml`) | Apache-2.0 (checked on GitHub 2026-11-29) | **Reimplemented from the specification** (`spec/artifact.md`, `contract.md`, `synthesis.md`, `trace.md`, ADR-0005/0009/0018/0021 and metrics M1/M9/M13/M17/H1/H3 are cited in comments). Comments also refer to "upstream's real `emit.rs`", so Auto's Rust source was read. | Apache-2.0 permits this with notice retention. Not obtained separately; none needed if only Apache-2.0 terms apply. **UNVERIFIED**: whether the upstream repository ships a NOTICE file. |
| 2 | Hashed-trigram featurizer (`autofold/src/lib.rs`, "ADR-0009 featurizer, reproduced verbatim below") | Auto ADR-0009 | Apache-2.0 | **Verbatim reproduction of the algorithm as the source states; whether text or code was copied is UNVERIFIED** | As item 1. Counsel review recommended. |
| 3 | Fail-beats-Inconclusive verdict rule, pure-integer escape-hatch math (ADR-0018), regex scope check, tamper check on artifact read | Auto `contract.rs` / `artifact.md` | Apache-2.0 | "Reproduced exactly" per comments in `contract.rs`; reimplemented in Rust. **UNVERIFIED** extent of line-level similarity | As item 1 |
| 4 | Leaf-value Newton step `-sum(grad)/(sum(hess)+lambda)`, histogram split search, histogram-subtraction idea (`boostfold/src/lib.rs`) | XGBoost `src/tree/param.h` (`CalcWeight`), LightGBM `src/treelearner/feature_histogram.hpp` (`CalculateSplittedLeafOutput`), CatBoost `online_predictor` (`SolveNewtonEquation`) | XGBoost Apache-2.0, LightGBM MIT, CatBoost Apache-2.0 | Source was **read** (file and line cited in `boostfold/src/lib.rs`); formulas reimplemented on `apeiron` tables. No verbatim copy found by search. | Permissive; no permission needed for reimplementing a formula. **UNVERIFIED** that no code was adapted |
| 5 | GPU tree-inference kernels (`boostfold/gpu/tree_infer.cu`, `tree_infer.comp.glsl`, `vulkan_host.rs`) | Comments describe them as derived from an internal GPU project ("song"), not a third party | Internal | Origin and any third-party sample code (for example Vulkan host boilerplate) **UNVERIFIED** | **UNVERIFIED** |
| 6 | Benchmarks and datasets referenced by examples: ClickBench, OpenML arena tasks, TabArena | Respective projects | Dataset licences differ; not assessed | Only loaded from local files; no data is committed. | Not assessed: **UNVERIFIED** |
| 7 | Techniques: split-conformal prediction (Vovk et al.; Lei et al. 2018), gradient boosting (Friedman 2001), histogram GBMs (XGBoost, LightGBM, CatBoost papers), trigram Jaccard distance, bottom-up enumerative program synthesis | Published literature | n/a | Implemented from the descriptions; specific papers behind the synthesis and conformal code are not cited in the source: **UNVERIFIED** | n/a |
| 8 | `proofs/` Lean files | Own work; import `Mathlib` (Apache-2.0) and project-internal `Song.*` / `Substrate.*` modules | Mathlib Apache-2.0; internal modules not present in this repository | Files import modules that are **not in this repository**, so they do not build here | n/a |
| 9 | `docs/hashtrinity/*` | The archived `hashtrinity` repository of the same owner (now `apeiron::map::hashtrinity`) | Internal | Moved documentation | n/a |

Vendored directories: none (vendored copies of `hashtrinity` and `guardfold` were removed before this audit; see git
history). Forks: none.

Dependencies and their licences: [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).
