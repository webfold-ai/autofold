# Changelog

All notable changes to this project are documented here. The format is loosely based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- The rest of the Auto engine, so this crate is its single home: `action`, `tool`, `derive`, `dual`, `episode`, `flow`, `interpose`, `label`, `preference`, `resolve`, `route`, `scorecard`, `select`, `template`, `transcript`, `tune`, `witness`; `guard` and `switchyard` re-export `guardfold`.
- `boost`: the joint K-class softmax (`train_gbm_multiclass`, `MulticlassGbmModel`) — the gradient-boosting
  engine, now the `webfold-ai/boost` crate.
- `docs/MODULES.md`.

### Changed
- `AutoUnit` trains one joint K-class softmax model instead of one-vs-rest classifiers. `dual` reads through `apeiron::learn::count`.
- The gradient-boosting engine left this workspace: `boostfold` is now the published `webfold-ai/boost` crate
  (`boost`), a rev-pinned git dependency. The crate's examples, GPU files and `src/quant.rs` moved with it; the
  Lean statements under `proofs/Song/` stay in this repository.
- Release-readiness pass: `ATTRIBUTION.md`, `NOTICE` and `THIRD-PARTY-LICENSES.md` rewritten to state the lineage
  and licences plainly; `LICENSE` and `LICENSE-APACHE` made identical; `Cargo.lock` committed and the licence table generated from it.
- `PURGE-autofold.md` moved to `docs/internal/`.

### Removed
- `CLEANROOM.md` (the lineage and the overlap check are stated in `ATTRIBUTION.md`).
- Benchmark documents and logs under `docs/hashtrinity/` that compared the table against named third-party products,
  and the other `docs/hashtrinity/` documents that carried such comparisons (`GPU_PRIMITIVES.md`, `MASQUERADE.md`,
  `CLICKHOUSE_FACES.md`).

## [0.1.0] - 2026-11-27

First tagged release: the `autofold` crate (record, split-conformal admission through `guardfold`, and the workflow
compiler) and the `boostfold` crate (the gradient-boosting leaf and split primitive as one `x = B/U` fold; since
moved out as the `webfold-ai/boost` crate, published as `boost`).
