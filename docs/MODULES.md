# Modules

`autofold` is the one home of the Auto engine: record, contract, artifact, ledger, ratchet,
synthesis, trace, route, resolve, flow, witness, scorecard and interposition. Its model
primitive is `boost` (the rev-pinned `webfold-ai/boost` crate); its admission guard is `guardfold`.

| module | role |
|---|---|
| `lib` (`AutoUnit`, `Witness`, `DistillConfig`, `Decision`) | guard + multiclass gradient-boosted fast path, distilled from witnesses; refuses below a declared holdout floor |
| `artifact`, `contract`, `ledger`, `ratchet`, `synth`, `trace` | portable artifact (BLAKE3 content hash), verification gate, spend ledger, recompile loop, enumerative synthesis, recorded trace |
| `witness`, `scorecard`, `label`, `template`, `tune` | witness log, measured scorecard, rubric labelling, command skeletons, budgeted config search |
| `action`, `tool`, `derive`, `resolve`, `route`, `interpose`, `episode`, `flow`, `transcript` | tool-call parsing, derivable arguments, path/shell resolution, deterministic routing, interposition, episodes and action flow, transcript ingestion |
| `guard`, `switchyard` | re-exports of `guardfold::guard` and `guardfold::switchyard` |

`boost` carries the gradient-boosting engine, including the joint K-class softmax
(`train_gbm_multiclass`, `MulticlassGbmModel`) that `AutoUnit` trains.

Every dependency is on a public repository: `apeiron`, `boost`, `guardfold` and `wirefold` at pinned
revisions, plus `blake3` and `regex` from crates.io.
