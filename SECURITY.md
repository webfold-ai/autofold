# Security Policy

## Supported versions

This project is pre-1.0 (`0.1.x`). Only the latest published version receives security fixes.
There is no long-term-support branch yet.

## Reporting a vulnerability

Contact: `security@webfold.ai`, or use GitHub private vulnerability reporting as described below.
**Do not open a public GitHub issue for a security vulnerability.**

Report privately using one of:

- GitHub: use the "Report a vulnerability" button under this repository's **Security** tab
  (private security advisory).

Include, if known: the affected crate and version, a description of the issue, and a
reproduction or proof of concept. We'll acknowledge receipt within **5 business days** and aim
to provide an initial assessment (severity, whether it's confirmed, expected timeline) within
**14 days**.

## Disclosure

We follow coordinated disclosure. Once a fix is available, we'll publish a GitHub security
advisory and credit the reporter (unless anonymity is requested). We ask reporters to give us
a reasonable window to ship a fix before any public disclosure.

## Scope

This covers the crate in this repository: `autofold`. The gradient-boosting engine it depends on is the
rev-pinned [`webfold-ai/boost`](https://github.com/webfold-ai/boost), not a vendored copy. The admission guard is the
released [`webfold-ai/guardfold`](https://github.com/webfold-ai/guardfold) and the shared table
primitive is `apeiron::map::hashtrinity` in the released
[`webfold-ai/apeiron`](https://github.com/webfold-ai/apeiron); both are rev-pinned dependencies, not
vendored copies. See
[`THREAT_MODEL.md`](THREAT_MODEL.md) for what this crate does and does not claim to guarantee —
several properties described there (e.g. the admission guard's coverage bound) are statistical
guarantees under stated assumptions, not hard security boundaries, and reports that a guard can
be tripped or admitted by an adversarial input *within its documented, honest limitations* (see
`THREAT_MODEL.md`'s "Known limitations" section) are welcome as issues, not necessarily as
security reports.

Dependencies pulled from crates.io (e.g. `blake3`, `regex`) are out of scope here — report
vulnerabilities in those upstream.

This is a preview build: there are no supported versions and fixes are best effort.

## Contact

Security: security@webfold.ai. Privacy requests: privacy@webfold.ai.
