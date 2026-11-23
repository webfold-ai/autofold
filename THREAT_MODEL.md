# Threat Model

This document describes what `autofold` protects against, what it explicitly does not, and the
trust boundaries a deployer should understand before relying on it. It follows the same
discipline the code itself does — see `contract.rs`, `ratchet.rs`, and `artifact.rs`'s own doc
comments — of naming a limitation honestly rather than implying a guarantee that isn't there.

## What autofold is

A pipeline that compiles observed, witnessed-deterministic agent/LLM behavior into a small,
fast, data-only decision artifact, gated by an admission guard and a contract that must pass
before the artifact is allowed to exist. It is **not** a general sandbox, **not** a security
boundary against a malicious model provider, and **not** an out-of-distribution detector.

## Assets

- **The compiled artifact** (guard witnesses, GBM trees, quantile-bin edges) — must not be
  silently corrupted or tampered with between being sealed and being read.
- **The decision it produces** — a wrong fast-path answer is the failure this architecture exists
  to bound the *rate* of, not eliminate; the guard's job is to keep that rate below a declared
  threshold on in-distribution traffic, and to fall back (deopt) rather than guess when it can't.
- **The spend cap** (`ledger.rs`) — a hard, pre-send budget on paid calls (e.g. the oracle/LLM
  fallback); must not be bypassable by a code path that spends before checking.

## Trust boundaries and guarantees

### 1. The artifact is pure data, not executable

Unlike Auto's own `wasm` `.cbin` container, an `Artifact` here (`artifact.rs`) is a serialized
struct — guard witnesses, GBM trees, bin edges. There is no interpreter, no wasm runtime, no
import table to audit. `AutoUnit::decide` is the one fixed evaluator that reads it; there is no
code path by which the artifact's *contents* can cause anything other than a classification
decision. This eliminates an entire class of sandbox-escape and deserialization-gadget risk that
an executable-artifact design would carry — there's no bytecode to smuggle a gadget chain into.

### 2. Content-addressed tamper evidence, not tamper prevention

`Registry::get` recomputes the BLAKE3 digest of the stored bytes on every read and compares it
against the key (`artifact.rs`). If they disagree, `get` returns `RegistryError`, not silently
wrong bytes. This detects corruption or tampering of stored bytes; it does **not** prevent
someone with write access to the registry's backing store from replacing an artifact with a
*differently-keyed* one — a wholesale substitution, not a bit-flip, is outside what content
addressing alone catches. Deployers who need to prevent (not just detect) substitution need to
control write access to the registry's storage layer themselves; this crate doesn't manage that.

### 3. The admission guard is a statistical coverage bound, not an anomaly detector

`guardfold::guard::Guard` is split-conformal: *if* a future input is exchangeable with the witness set,
it is admitted with probability ≥ `1 - alpha`. Read precisely:

- **There is no coverage bound for out-of-distribution traffic**, and none is claimed. An input
  that is genuinely unlike anything witnessed can still be admitted if it happens to land close
  (in trigram-Jaccard distance) to a witness — this is a **lexical**, not semantic, distance. Two
  texts that are lexically similar but mean different things ("lexical cousins") can both be
  admitted or both be tripped together; the guard cannot tell them apart. A semantic embedding
  guard is a documented, not-yet-built upgrade path.
- Tripping is always the safe direction: a guard trip means "fall back to the real agent/LLM,"
  never "produce a wrong fast-path answer with false confidence." The guarantee only bounds how
  *often* that fallback should be needed on in-distribution traffic, not correctness on traffic
  the guard was never calibrated against.
- The guard's witness set is only as trustworthy as the process that recorded it. If witnesses
  are poisoned (e.g. an attacker who can inject entries into the recorded trace before
  calibration), the guard will calibrate to admit whatever the poisoned set makes look normal.
  Recording/trace integrity is a deployer responsibility this crate doesn't manage — see
  "Non-goals" below.

### 4. The contract gate blocks emit; there is no force flag

`Contract::verify` combines differential-agreement, holdout-accuracy, and regex-scope checks
under a fixed rule (`NB` (Fail) beats `B/U` (Inconclusive) beats `B` (Pass)); `Artifact::seal`
refuses to write bytes unless the verdict is `Pass` (`artifact.rs`). There is deliberately no
override. A caller who wants a worse unit anyway has to weaken the contract's declared
thresholds, not bypass a check — the refusal is visible in the code that would have to change,
not a flag flipped at call time.

### 5. The spend ledger is pre-send, not post-hoc

`Ledger::try_spend` checks the cap **before** returning success — the call it's guarding is only
made if `try_spend` returns `Ok`. A cap of `0` refuses every call (fail-closed default). This
bounds cost from this crate's side; it does not bound what the fallback call itself might cost
if the deployer's own oracle/LLM integration ignores the refusal and calls anyway. The ledger's
enforcement is only as strong as its caller's discipline in checking it.

## Non-goals

- **Not a defense against a malicious or compromised upstream model/oracle.** If the fallback
  agent itself returns a malicious or wrong answer, `autofold` faithfully records and eventually
  compiles that behavior. Garbage in, witnessed-deterministic garbage out.
- **Not a content-safety or prompt-injection filter.** The regex scope check (`contract.rs`) is a
  structural check on recorded data shape, not a security filter on untrusted input.
- **Not a guarantee against adaptive adversaries who know the guard's calibration.** An attacker
  who can observe or predict which inputs the guard admits can craft inputs to specifically
  trigger (or specifically evade) the fast path. The split-conformal guarantee is a
  distributional average-case bound, not a worst-case adversarial one.
- **Not memory-safety-audited beyond what `cargo` + this crate's own dependencies provide.** See
  [`SECURITY.md`](SECURITY.md) for how to report a vulnerability if you find one.

## Supply chain

This release depends on `blake3` and `regex` from crates.io (widely used, independently
maintained) rather than two in-house crates still preparing their own release. See
[`docs/DELAYED_DEPENDENCIES.md`](docs/DELAYED_DEPENDENCIES.md) for what was substituted and why,
and for the one capability (a dual-engine consensus verifier) deferred out of this release
entirely rather than shipped half-finished.

## Reporting an issue with this model

If you find a way to violate one of the guarantees actually claimed above (not the explicitly
disclaimed non-goals), see [`SECURITY.md`](SECURITY.md).
