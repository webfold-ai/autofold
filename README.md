# autofold

[Native owner-local advisory API and self-hosting](service/README.md) (input-dependent native inference; see qualification gates).

![autofold](assets/social-card.png)

> **Preview build.** Research code, not published to crates.io (`publish = false`), no stability, compatibility or support guarantee, results not peer reviewed.

Distill an expensive agent/LLM's routing, classification, and extraction behavior into a small,
fast, verified decision path — without a sandboxed execution runtime, and without giving up the
guarantees that make a compiled behavior safe to trust.

`autofold` restands the architecture from *Auto: The AGI Compiler* (RightNow-AI/auto,
[arXiv:2607.04542](https://arxiv.org/abs/2607.04542)) as a set of separable primitives:

1. **An admission guard** ([`guardfold`](https://github.com/webfold-ai/guardfold)) — a distribution-free, split-conformal
   coverage test over a trigram-Jaccard distance. Decides, per input, whether the compiled
   decision path is trustworthy for this input at all.
2. **A distilled decision model** ([`boost`](https://github.com/webfold-ai/boost)'s gradient-boosted trees) — takes
   over only for inputs the guard has already vouched for.
3. **A determinism census, ratchet, and contract gate** — record behavior, measure how much of it
   is actually deterministic, recompile as new evidence arrives, and refuse to emit an artifact
   that doesn't pass its declared checks. No force flag.

The compiled artifact is **pure data** — guard witnesses, GBM trees, quantile-bin edges — read by
one fixed evaluator (`AutoUnit::decide`). There is no sandboxed runtime here because there is
nothing executable to sandbox.

## Why this exists

The Auto paper argues that a large share of recorded agent behavior — classification, routing,
extraction — is witnessed-deterministic and can be compiled into a small, verified artifact instead
of a per-request LLM call. Those are the paper.s claims; this repository does not reproduce them.
`autofold` keeps the architecture and its refuse-rather-than-degrade discipline, and uses a gradient-boosted
ensemble where Auto used a single decision tree.

## What's in this release

| Crate | Role |
|---|---|
| [`autofold/`](autofold/) | The guard → GBM → contract → artifact pipeline; the crate you actually depend on |
| [`boost`](https://github.com/webfold-ai/boost) | The GBM engine — histogram-based split search, `FlatEnsemble` inference (rev-pinned git dependency) |
| [`proofs/`](proofs/) | Lean proofs the crate's guarantees rest on (documentary — not compiled by `cargo`) |

This workspace holds **no vendored copies of sibling crates**. The admission guard is
[`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold), the shared table primitive is
[`webfold-ai/apeiron`](https://github.com/webfold-ai/apeiron)'s `apeiron::map::hashtrinity`, and the
gradient-boosting engine is [`webfold-ai/boost`](https://github.com/webfold-ai/boost) — all three
rev-pinned git dependencies in the root `Cargo.toml`.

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

## Build and dependencies

```sh
cargo build --release -p autofold
cargo test --release -p autofold
cargo run --release --example gateway_decisions
```

The workspace has one crate (`autofold`) and depends on `webfold-ai/apeiron`, `webfold-ai/boost` and `webfold-ai/guardfold`, all rev-pinned git dependencies in the root
`Cargo.toml`. `guardfold` has to be readable by whoever builds, so build from outside only once it is public.
`Cargo.lock` is committed. Dependency licences are listed in [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md).

## Performance and quality

This repository publishes no performance numbers. Benchmarks that use outside datasets or outside models run
against files you supply locally; nothing from them is committed.

## Licence and attribution


```sh
# agent-evals is not public yet: build it from a local checkout
cd agent-evals
cargo build --release
./target/release/agent_evals list                    # every benchmark it knows
./target/release/agent_evals run <bench> --dataset=<file>.jsonl
```

Part of [Webfold AI](https://webfold.ai).
