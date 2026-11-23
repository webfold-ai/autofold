# Stack migration and publication order

**Status:** the first two steps are done (see §1). The rest is the plan, with the dependency
check that reorders the publication sequence.

**Written:** 2026-11-23 · **Repo:** `webfold-ai/autofold` · **Why:** autofold should not vendor
sibling crates, and should depend on the rest of the stack instead of carrying its own copies.

---

## 1. What this change does

**Two vendored trees are gone.**

| was | now | why |
|---|---|---|
| `hashtrinity/` — a vendored copy of `Ptyktos/hashtrinity` | `apeiron` (git, rev-pinned) | `Ptyktos/hashtrinity` is **archived** (`archived=true`) and the portfolio does not depend on it: the current `Cargo.toml` of `webfold-ai/{apeiron,modelfold,guardfold,verdict,peregrine-ng,webtrainer}` names no hashtrinity at all. apeiron carries the port as its own module — `apeiron::map::hashtrinity` — with `src/map/mod.rs` stating that *"the external `hashtrinity` git dependency is removed"* and that the module exists *"so the `hashtrinity` crate … can re-export it instead"*. **The vendored tree was the archived crate; apeiron is the port of it.** |
| `guardfold/` — a vendored copy of the crate that has its own repository | `webfold-ai/guardfold` (git, rev-pinned) | one home per capability. The vendored copy was a snapshot; the repository is the source. |

The workspace is now **two crates and two released dependencies**:

```toml
[workspace]
members = ["autofold", "boostfold"]

[workspace.dependencies]
apeiron   = { git = "https://github.com/webfold-ai/apeiron",   rev = "85b404b8…" }
guardfold = { git = "https://github.com/webfold-ai/guardfold", rev = "1c40b98f…" }
```

**Gate.** `cargo check --workspace` → clean. `cargo test --workspace` → **76 passed, 0 failed**
(autofold 45, boostfold 31). The vendored `guardfold` copy's own 8 tests are not lost: they live in
`webfold-ai/guardfold`, which is where they belong.

**The port is faithful, checked rather than assumed.** `Table::push` is byte-identical between the
vendored copy and apeiron's port:

```rust
pub fn push(&mut self, k: K, t: T) {
    self.insert_with(k, vec![t], |mut new, mut old| { old.append(&mut new); old });
}
```

— `hashtrinity/src/lib.rs:1704` (vendored) ≡ `apeiron/src/map/hashtrinity/algebra.rs:871`. `Regen`,
`Monoid` and `Table` are all exported from `apeiron::map::hashtrinity`, and `Table::add`/`count`/
`get`/`put`/`neighbors` are present (15 and 17 call sites respectively in the port).

**One API drift found and adapted.** The released `guardfold` has moved `Sketch`, `fnv1a32` and
`Guard` into a `guard` module; the vendored copy had them at the crate root. Two import lines
changed (`use guardfold::guard::{fnv1a32, Guard, Sketch};`). **No behavioural change** — the 76
tests are the evidence.

---

## 2. Why this direction is the repo's own rule, not a preference

`docs/DELAYED_DEPENDENCIES.md` already states the release philosophy:

> Both deferrals are about **not shipping code we can't yet stand behind as its own audited,
> versioned, independently-released artifact**. A supply-chain review of this release only has to
> reason about crates.io dependencies with their own release history, security advisories, and
> maintainers — **not about unreleased sibling projects from the same organization**.

**The vendored `hashtrinity/` and `guardfold/` were exactly that**: unreleased sibling projects from
the same organization, bundled. This change removes two of them and leaves the workspace's remaining
crates on the released stack. The philosophy in that document is now true of the repository, not just
of its dependency list.

---

## 3. The dependency graph, with visibility (2026-11-23)

```
  apeiron      PUBLIC   ──▶ (wirefold PUBLIC, modelfold, peregrine-ng, autofold)
  wirefold     PUBLIC   ──▶ (guardfold, modelfold, peregrine-ng, iotadb)
  transport    PUBLIC   ──▶ (modelfold — optional)
  transcode    PUBLIC   ──▶ (modelfold)
  guardfold    private  ──▶ (modelfold, autofold)
  modelfold    private  ──▶ verdict, peregrine-ng
  verdict      private  ──▶ autofold
  autofold     private  ──▶ (leaf)
  boostfold    NO REPO  ──▶ autofold, currently vendored inside it
  bedrock      PRIVATE  ──▶ webtrainer
  webtrainer   private  ──▶ bedrock, and a path dep outside the repo:
                             hashtrinity-crypto = { path = "../../../fold/hashtrinity-crypto" }
```

---

## 4. The publication order — the proposed one inverts twice

The proposed sequence was **guardfold → autofold → verdict → modelfold → peregrine-ng + webtrainer**.

It does not work, and the reason is two hard dependency edges:

1. **`verdict → modelfold`.** `verdict/Cargo.toml`: `modelfold = { git = "https://github.com/webfold-ai/modelfold", rev = "1c19cc8c…" }`. `verdict` *is* "a typed decision layer over `modelfold::auto`". verdict was third, modelfold fourth — **inverted**.
2. **`autofold → verdict`.** After this refactor autofold's fast path is the stack's own engine
   (`verdict`), not a vendored GBM. autofold was second, verdict third — **inverted**.

### The corrected order

| # | repo | published when | blocked by |
|---|---|---|---|
| 1 | **guardfold** | **now** | nothing — its only dependency is `wirefold` (optional, already public) |
| 2 | **modelfold** | after (1) | `guardfold` (1), `wirefold` ✓, `apeiron` ✓, `transport` ✓, `transcode` ✓ — all public |
| 3 | **verdict** | after (2) | `modelfold` (2) |
| 4 | **autofold** | after (3) | `guardfold` (1), `verdict` (3), `apeiron` ✓ |
| 5 | **peregrine-ng** | after (2) | `apeiron` ✓, `wirefold` ✓, `modelfold` (2) |
| 6 | **webtrainer** | **blocked** | `bedrock` is **private** and is not in the plan; and `hashtrinity-crypto` is a **path dep outside the repo**, which breaks any clone |

**Every edge in steps 1–5 points forward**, so the sequence works with no fork and no
simultaneous publication. The only genuine blockers are **webtrainer's two**, and neither is about
the fold:

- `bedrock` — either publish it, or remove the dependency (`webtrainer`'s CLI uses `bedrock::cli::Args`).
- `hashtrinity-crypto = { path = "../../../fold/hashtrinity-crypto" }` — a path dependency outside
  the repository. It must become a git dependency on a published crate. The crypto is **already in
  apeiron** (`src/map/hashtrinity/crypto.rs`), so the fix is to point there.

---

## 5. The remaining steps

### S1 — `boostfold` needs a home, before autofold can shed it

`boostfold` is **not** a vendored dependency — it is a real crate (the gradient-boosting leaf/split
primitive as one `x = B/U` fold; *"all three byte-identical, a hand-rolled special case of
`TrainingCollapse.scalarNewtonHead`"*) with **no repository**: `webfold-ai/boostfold`,
`Ptyktos/boostfold` and `webfold-ai/autofold-boostfold` all return 404. Two homes are available:

- **`webfold-ai/boostfold`** as its own public repo — it is already treated as first-class by the
  research draft `drafts/boostfold-vs-gbm-engines`; or
- **into `webfold-ai/modelfold`**, beside the other fold families it already owns
  (`foldtrain`, `ridgefold`, `foldnet`, `countlm`), where it would be published with (2).

The second is the better fit if boostfold is to be part of the platform's published surface, and it
does not require a new repository.

### S2 — the "not learn" step: the GBM fast path becomes the fold-native engine

autofold's fast path is currently `boostfold`'s GBM
(`train_gbm`, `GbmModel`, `Loss`, `fit_quantile_edges`, `apply_quantile_edges`,
`bin_dataset_parallel`). The stack's own engine is **`verdict` → `modelfold::auto`**: a typed
decision layer over the fold-native closed-form read — the Gram accumulate and one Cholesky, **no
SGD and no learned weights**.

**This cannot disturb any published number.** No row in `paper/CLAIMS.yaml` uses autofold or
boostfold. The routing row is `guardfold` + `peregrine-ng`'s `FoldDecider` (95.33%, 0.568 ms/query);
the AIMS row is `guardfold`'s conformal gate. autofold is a *product surface*, not a measurement
source.

**But it is a semantic change, not a mechanical edit.** The GBM consumes **binned numeric features**;
`verdict::Engine::distill` consumes **labelled text examples**. `autofold/src/synth.rs` (272 lines)
generates the GBM's synthetic training data and would change with it. This step needs a decision
about the contract, and it is the step where "not learning" becomes true: the fast path stops being
a *trained* model and becomes a **fold** — the same accumulation, merge and solve the rest of the
platform uses.

### S3 — the deferred dual-engine consensus verifier lands on the stack

`docs/DELAYED_DEPENDENCIES.md` §2 holds back *"a second, independent classifier that cross-checks
the GBM's decision"* because it *"depends on an n-gram/count-based language model component that is
still being prepared for its own separate release"*.

**That component exists and is released**: `modelfold::countlm` — the byte-level Kneser–Ney count
model — served by `peregrine-ng`'s `CountLmModel`. With S2 done, the deferral can be retired by
depending on it: the guard admits, the fold-native engine answers, and the count model
cross-checks. The deferral becomes an **available** capability rather than a pending one.

### S4 — the vendored crate's docs must move

`docs/hashtrinity/` holds the **vendored crate's** design notes — `FACES.md`, `BENCHMARK.md`,
`GPU_PRIMITIVES.md`, `CLICKHOUSE_FACES.md`, `MASQUERADE.md`, `FOLDTRAIN_HANDOFF.md`, plus raw
benchmark logs. The port's own documentation lives in apeiron. These are now documentation of a crate
this repository does not contain: they belong in `webfold-ai/apeiron` (or be retired), and
`docs/README.md`'s index has to stop pointing at them.

### S5 — the crypto and regex deferrals can be retired

`docs/DELAYED_DEPENDENCIES.md` §1 defers to the crates.io `blake3` and `regex` because the
in-house BLAKE3 and the zero-dependency regex engine *"are still in preparation for their own
independent release"*.

**They have shipped**: apeiron carries both in-tree — `src/map/hashtrinity/crypto.rs` and
`src/map/hashtrinity/tregex.rs` — and apeiron is public. So the deferral's premise is gone, and the
two crates.io substitutes can be swapped back for the stack's own.

---

## 6. The paper

What changes, where, and — as important — **what does not**.

**Changes.**
- The preprint (`webfold-ai/monoid-train-benchmarks`, `paper/preprint_tasmania_ai_collective_2026.md`)
  currently lists autofold among the *"Conformal Safety Switchyard, Policy Engine & Gateway"*
  alongside `guardfold` and `verdict` — the stack framing is already right, and **this change makes
  the repository match it**: autofold now *depends on* `guardfold` rather than containing a copy of
  it.
- `paper/business_canvas_and_mlcommons_atlas.md` lists `webfold-ai/autofold` in the live production
  stack. After S2 that line should read `verdict`'s fold-native engine where it names autofold's
  distillation.
- The `docs/DELAYED_DEPENDENCIES.md` narrative ("two capabilities are deliberately not included")
  shrinks to nothing once S3 and S5 land.

**Does not change.**
- **No published number.** No row in `paper/CLAIMS.yaml` depends on autofold or boostfold.
- **The measurement surface.** `webtrainer-core`'s `GramShard` merge and unfold — the rows that
  carry the distributed-training and unlearning claims — are untouched by anything in this document.
- **The stack's architecture.** The five operations, the six-axis prior-art position, and the
  publication order are separate documents and are not revised here.

---

## 7. What this document does not claim

- **That the publication order is the only possible one.** It is the one in which every dependency
  edge points forward. A different decomposition of the crates could give a different order.
- **That S2 is mechanical.** It is a semantic change to autofold's data contract, and the plan says so.
- **That `boostfold` should be dropped.** S1 gives it a home; it is a substantial artefact with its
  own comparison draft.
- **That the remaining 76 tests cover the refactor.** They cover autofold's own behaviour; they do
  not cover the *absence* of the vendored trees beyond the compile and the count.
- **That the driver or the vendor manuals are in scope.** They are not.
