# Decision correctness: witnessed feature identity and class support

Candidate against AutoFold `7ddad68a6bb7c65f83aeb5938ed8cd24412a1720`.
Guardfold remains pinned to `8cda03e3b3a7f2b693ae1b075b398629eda6c3e2`.
Boost remains `517bfa1a2f877371aea1b7f7051110f50a11bb2e`, Apeiron
`e98d525`, Wirefold `2e453229`. No guard dependency change, widened
admission threshold, new model corpus, production routing or tool invocation.

## Reproduced root causes

- The witnessed training token `i` and an unseen order identifier `9981`
  land in the same 64-way bucket, index 4. A learned tree actually splits on
  that bucket. On the existing tracking-shaped regression the baseline
  predictor reports class 1 probability 0.737424; the corrected model readout
  reports class 0 probability 0.922019. This is removal of fabricated OOV
  feature evidence, not an exception for any identifier, intent or class.
  Training columns and stored trees use exactly their existing coordinates:
  the known full Guardfold hash vocabulary is derived from the fit witnesses;
  heldout vocabulary is fit-only. Unknown words contribute zero, and
  previously unseen codebook words no longer receive arbitrary centroid
  membership. FNV32 is not cryptographic identity; known-to-known bucket
  collisions still exist, and no adversarial collision guarantee is claimed.
- In the pre-existing novel-request regression, the class-agnostic global
  guard admits at nearest Jaccard distance 0.818182 with threshold 0.833333.
  Two classifiers agree on an unsupported class. A same-class Guardfold
  witness check, calibrated using precisely the same existing alpha rule
  on each observed class, independently refuses: class 0 has nearest
  distance 0.928571 against 0.9; class 1 has 0.818182 against 0.8.
  The global guard is unchanged. The extra DualEngine gate can only refuse,
  and it checks before expensive accumulator work. A global admission is
  still not an OOD guarantee; the single AutoUnit can still be wrong.
  Certainty here means model agreement plus witnessed evidence, not truth.

## Measured native evidence

Direct release Rust 1.97.0, exact cached dependency rlibs. Original native
217 tests: 215 passed, 2 failed. Both existing regressions passed after
the structural repair. Final exact candidate: 221 passed, zero failed, one ignored manual timing case. Three new source tests exercise arbitrary unseen
bucket aliases, restoration and OOV codebook behavior.

Artifact identity control: independent four-record fictional training set,
unchanged baseline/candidate artifact, guard and model hashes; 14,493 bytes:
`unit=9e405e67c0d3a29c971c559a42a4173a2f576c92c5747e502c0669e8a1d6c434`,
`guard=595de58d9d55a969188a3b031116b0c533ba6a48da41faa877b611a88ab80ca3`,
`model=9c57b09f4b1afeba61d195ba50a97c640d7697f24655f5832119697b85377f94`.
The guard vocabulary is reconstructed from the documented existing wire
shape. Wire bytes unchanged does not mean evaluator behavior unchanged:
previously sealed artifacts require independent contract replay under the
new evaluator before relying on their acceptance.

28 benign heldout items (16 in-domain, 12 outside the two intent families)
were frozen before changing the candidate and never used to fit, calibrate
or choose a threshold. `correctness_heldout.rs` retains the same inputs.
No per-item decision changed on this independent fixture, including residual
errors. Unit served 17/28 and got 15/17 served correct (88.24% selective
accuracy); 11/12 novel requests refused. Dual returned Certain for 15/28,
14/15 correct (93.33% selective accuracy), 12/12 novel requests not Certain.
One known wrong Certain remains. No broad accuracy increase claimed from
this modest fixture.

Three alternating release-native runs, 1,000 repeats × 28 cases, median
elapsed per decision (including refusal cases), one executor:

| Arm | Unit ns/decision (3 runs) | Dual ns/decision (3 runs) |
|---|---|---|
| baseline | 1796, 1306, 1397 (median 1397) | 84668, 74811, 76887 (median 76887) |
| candidate | 1313, 1814, 1463 (median 1463) | 49811, 44034, 44911 (median 44911) |

Unit median 4.7% slower, not a speed win; Dual about 1.71x faster on this
mixed refusal workload. No latency SLA, training-speed or production claim.
The new manual ignored test replays the same fixture without a timing gate.
Exact locked Cargo dependency resolution and integration with other
optimization branches remain separate release checks.
