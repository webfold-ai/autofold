# autofold

Distill an expensive agent/LLM's routing, classification, and extraction behavior into a small,
fast, verified decision path — without a sandboxed execution runtime, and without giving up the
guarantees that make a compiled behavior safe to trust.

`autofold` restands the architecture from *Auto: The AGI Compiler* (RightNow-AI/auto,
[arXiv:2607.04542](https://arxiv.org/abs/2607.04542)) as a set of separable primitives:

1. **An admission guard** ([`guardfold`](guardfold/)) — a distribution-free, split-conformal
   coverage test over a trigram-Jaccard distance. Decides, per input, whether the compiled
   decision path is trustworthy for this input at all.
2. **A distilled decision model** ([`boostfold`](boostfold/)'s gradient-boosted trees) — takes
   over only for inputs the guard has already vouched for.
3. **A determinism census, ratchet, and contract gate** — record behavior, measure how much of it
   is actually deterministic, recompile as new evidence arrives, and refuse to emit an artifact
   that doesn't pass its declared checks. No force flag.

The compiled artifact is **pure data** — guard witnesses, GBM trees, quantile-bin edges — read by
one fixed evaluator (`AutoUnit::decide`). There is no sandboxed runtime here because there is
nothing executable to sandbox.

## Why this exists

Auto showed that a large share of recorded agent behavior — classification, routing, extraction —
is witnessed-deterministic, and that compiling it into a small, verified artifact cuts cost and
latency by orders of magnitude versus a per-request LLM call, without giving up correctness on the
behavior actually observed. `autofold` keeps that architecture and its honesty discipline intact
(see [`docs/`](docs/)), and swaps in a GBM where Auto used a single decision tree, because a
boosted ensemble generalizes on overlapping class boundaries a single tree cannot represent.

## What's in this release

| Crate | Role |
|---|---|
| [`autofold/`](autofold/) | The guard → GBM → contract → artifact pipeline; the crate you actually depend on |
| [`boostfold/`](boostfold/) | The GBM engine — histogram-based split search, `FlatEnsemble` inference |
| [`guardfold/`](guardfold/) | The split-conformal admission guard |
| [`hashtrinity/`](hashtrinity/) | The shared four-merge (`set`/`count`/`link`/`keep`) table primitive the other crates are built on |
| [`proofs/`](proofs/) | Lean proofs the crate's guarantees rest on (documentary — not compiled by `cargo`) |

Two capabilities that exist in this project's internal development version are **deliberately not
included yet** — see [`docs/DELAYED_DEPENDENCIES.md`](docs/DELAYED_DEPENDENCIES.md) for what and
why. Nothing in this release depends on them.

## Quickstart

```sh
cargo build --release -p autofold
cargo test --release -p autofold
```

```rust
use autofold::{AutoUnit, DistillConfig, Witness};

let witnesses = vec![
    Witness { text: "my invoice is wrong".into(), class: 0 },
    Witness { text: "clicking save throws an error".into(), class: 1 },
    Witness { text: "please add dark mode".into(), class: 2 },
];

let unit = AutoUnit::distill(&witnesses, &DistillConfig::default())?;
let decision = unit.decide("the button crashes the app");
```

See [`docs/`](docs/) for the full architecture writeup, benchmark methodology, and per-crate
design notes.

## Documentation

All documentation for this bundled release lives under [`docs/`](docs/), organized by topic —
see [`docs/README.md`](docs/README.md) for the index.

## Security

See [`SECURITY.md`](SECURITY.md) for how to report a vulnerability, and
[`THREAT_MODEL.md`](THREAT_MODEL.md) for this crate's trust boundaries and known limitations.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Maintainers are listed in
[`MAINTAINERS.md`](MAINTAINERS.md); contributors in [`CONTRIBUTORS.md`](CONTRIBUTORS.md).

## License

Licensed under [Apache-2.0](LICENSE).

## Release

Released by **TWN Systems** (Clay Townsend, Liam Lloyd) and **SanguineHost**
(Lucas Rose-Winters), through the **Ptyktos** venture.

<!-- webfold-release:start -->
## What this is

**Autofold** turns trained folds into serving artifacts: distillation and export paths that keep the folded representation usable by standard inference stacks.

## Quick start

```bash
cargo run --release --example gateway_decisions  # export/distill decisions example
```

## Status

Merged on `main`: the export and distillation examples used by the live gateway stack.

## Reproducing the published numbers

The MLCommons atlas, the fleet benchmark, and the pre-print's tables are reproduced by the
`webfold-ai/peregrine` package (private during the release window): one setup script, one test runner,
and a setup guide that names the dataset, the hardware tiers, and the expected values per tier.
Numbers quoted here are measured outputs of merged `main` commits, not projections.

## Upstream and attribution

A standalone extraction from the **fold monorepo** (Ptyktos, Apache-2.0) — the upstream
authors are credited in `LICENSE`/`NOTICE`.

## Authors and attribution

- **Lucas 'Paperboy' Rose-Winters** — creator of `apeiron` and the machine-proof framework whose closed-form state this crate exports; his work inspired and underpins this crate.
- **Clay Townsend** and **Liam Lloyd** — core of the pre-print and of the benchmark narrative.
- **Webfold AI** (Launceston, Tasmania, Australia) — platform integration, production services,
  release engineering, and the business framing.

## License

See `LICENSE` in this repository. Third-party datasets and models keep their own terms; the
reproduction guide names each one and where its licence applies.

## Part of

**Webfold AI** — an Australian AI lab based in Tasmania, Australia. <https://webfold.ai>
<!-- webfold-release:end -->

## Where the rest of the stack lives

This repository is one part of the Webfold stack. The parts you need are **not** here:

| what | where |
|---|---|
| **the evals** — one binary, 101 benchmarks, closed-form scoring, zero model calls in the judging path | [`webfold-ai/agent-evals`](https://github.com/webfold-ai/agent-evals) |
| **the gates** — the caretakers that refuse work (policy, provenance, scope) | [`Ptyktos/caretaker`](https://github.com/Ptyktos/caretaker) |
| **the store** — the substrate; new storage code belongs here | [`Ptyktos/sangdb`](https://github.com/Ptyktos/sangdb), [`webfold-ai/iotadb`](https://github.com/webfold-ai/iotadb) |
| **the training** — the distributed fleet and the Gram/RidgeFold shards | [`webfold-ai/webtrainer`](https://github.com/webfold-ai/webtrainer) |
| **the models** — the model crates and the checkpoint format | [`webfold-ai/modelfold`](https://github.com/webfold-ai/modelfold), [`Ptyktos/seed-format`](https://github.com/Ptyktos/seed-format) |
| **the serving** — the engine, the gateway and the admission guard | [`webfold-ai/peregrine-ng`](https://github.com/webfold-ai/peregrine-ng), [`webfold-ai/ai-gateway`](https://github.com/webfold-ai/ai-gateway), [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) |
| **the statistics** — the monoid, the Gram, the significance tests | [`Ptyktos/statfold`](https://github.com/Ptyktos/statfold) |
| **the product** — the engine, the API and the console | [`webfold-ai/webfold`](https://github.com/webfold-ai/webfold), [`webfold-ai/webfold-saas-api`](https://github.com/webfold-ai/webfold-saas-api), [`Ptyktos/ptyktos-webgui`](https://github.com/Ptyktos/ptyktos-webgui) |
| **the agent** — the coding agent the harness adapters are written for | [`Ptyktos/ptyktos-coding-agent`](https://github.com/Ptyktos/ptyktos-coding-agent) |

**The evals are the gate.** A change is measured by `agent-evals` (or by the benchmark
harness in this repository), never by a private script:

```sh
git clone https://github.com/webfold-ai/agent-evals && cd agent-evals
cargo build --release
./target/release/agent_evals list                    # every benchmark it knows
./target/release/agent_evals run <bench> --dataset=<file>.jsonl
```

If a benchmark you need does not exist there, add it there — not in a scratch
directory next to the code.
