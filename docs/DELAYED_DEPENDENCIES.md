# Delayed dependencies and deferred capabilities

This release intentionally narrows autofold's dependency surface and scope compared to
its internal development version, so that what ships here is fully auditable against
its own `Cargo.lock` on day one. Two categories of thing were held back:

## 1. In-house crates replaced with upstream equivalents

Two crates this project maintains internally are still in preparation for their own
independent release, and are not bundled here. Rather than ship unreleased internal
code as a dependency, this release depends on the equivalent, independently audited
crates.io crates instead:

| Capability | This release depends on | Internal equivalent (not yet released) |
|---|---|---|
| Content hashing (`artifact.rs`) | [`blake3`](https://crates.io/crates/blake3) | An in-house BLAKE3 implementation |
| Regex-based contract scope checks (`contract.rs`) | [`regex`](https://crates.io/crates/regex) | An in-house, zero-dependency regex engine |

Both swaps are function-level substitutions — same call sites, same behavior, same
test coverage (`content_hash_is_a_real_blake3_digest` in `artifact.rs`,
`regex_scope_check`'s tests in `contract.rs` both still pass). No functional change
for users of this crate. When the internal crates are ready for their own release,
autofold can switch back or offer both as a Cargo feature — that decision is separate
from, and does not block, this release.

## 2. A deferred capability: the dual-engine consensus verifier

An additional consensus-verification path — a second, independent classifier that
cross-checks the GBM's decision and flags disagreement rather than silently trusting
either signal — existed in the internal development version of this crate but is
**not included in this release**. It depends on an n-gram/count-based language model
component that is still being prepared for its own separate release.

This is a scope reduction, not a bug fix: the primary path this crate ships —
`guardfold`'s split-conformal admission guard, `boostfold`'s GBM as the distilled
decision model, the determinism census, the ratchet, and the contract gate — does
not depend on the dual-engine consensus path at all. Nothing in the shipped API
surface references it. It will reappear as an optional feature once its own
dependency ships independently.

## Why this matters for this release

Both deferrals are about **not shipping code we can't yet stand behind as its own
audited, versioned, independently-released artifact**. A supply-chain review of this
release only has to reason about crates.io dependencies with their own release
history, security advisories, and maintainers — not about unreleased sibling projects
from the same organization. See [`../SECURITY.md`](../SECURITY.md) and
[`../THREAT_MODEL.md`](../THREAT_MODEL.md) for how this affects the crate's overall
trust boundary.
