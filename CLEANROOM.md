# Provenance statement: implementation of a prior project

Not legal advice. This is a record, not a warranty. Statements marked **OWNER-STATED** come from the maintainers and
were **not verified** by the audit unless a check is listed.

**This repository is not described as a clean-room implementation.** Its own source says that the upstream
specification and, in places, the upstream Rust source were read, and that some rules are "reproduced exactly" or "verbatim".
The accurate public wording is: `autofold` is a Rust reimplementation of the architecture of *Auto: The AGI Compiler*,
following that project's published specification closely (maintainers' description in the source comments).

| Item | Detail |
|---|---|
| Prior work | **RightNow-AI/auto**, "Auto: The AGI Compiler", <https://github.com/RightNow-AI/auto>, arXiv:2607.04542, Apache-2.0 (checked on GitHub 2026-11-29). The upstream workspace is Rust. |
| Specification / documentation read | Per comments: `spec/artifact.md`, `spec/contract.md`, `spec/synthesis.md`, `trace.md`, ADR-0005, ADR-0009, ADR-0018, ADR-0021, metrics M1/M9/M13/M17/H1/H3, and "upstream's real `emit.rs`" (so upstream source was read). |
| Language | Rust (same as upstream's), so a language difference does not apply |
| No code copied | **OWNER-STATED, UNVERIFIED**; the source comments say "reproduced verbatim" (featurizer) and "exactly" (verdict rule, integer escape-hatch math) |
| Licence of upstream | Apache-2.0 (permissive; notice retention applies; see `NOTICE`, `ATTRIBUTION.md`) |

## Checks the audit ran (2026-11-29, upstream at depth-1 HEAD)

- **Exact-line overlap** (lines of 35+ characters, upstream `.rs/.md/.toml/...` vs this repository): 6 lines in 4 files,
  all generic (`pub fn to_bytes(&self) -> Vec<u8> {`, `#[derive(Debug, Clone, Copy, PartialEq)]`, a `panic!("expected Found, got {other:?}")` test arm,
  `let re = match regex::Regex::new(pattern) {`). No distinctive code line was shared.
- **Distinctive identifiers** (8+ characters): upstream 1,295, here 206, shared 11 (`Artifact`, `Contract`, `DistillError`, `evaluate`,
  `featurize`, `from_bytes`, `Registry`, `RegistryError`, `signature`, `synthesize`, `to_bytes`): expected for a reimplementation of the same
  architecture; the shared names track the specification's vocabulary.
- Error strings, comment text and data tables were **not** compared beyond the exact-line check. The "verbatim" featurizer may
  be a port of an algorithm described in an ADR (text), not of code; that is why no line matched. Counsel review recommended.
