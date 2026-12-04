# Contributing

## Before you start

For anything beyond a small fix (a typo, an obvious bug), open an issue first describing what
you want to change and why. This project restands a specific published architecture (Auto,
arXiv:2607.04542) deliberately, primitive by primitive — see the module-level doc comments in
`autofold/src/` for what each piece is standing in for and why a substitution was made the way
it was. A change that isn't licensed by an existing proof or measured result is a bigger
conversation than a typical PR; raise it as an issue so we can talk about it before you write
code.

## Development

```sh
cargo build --release -p autofold
cargo test --release -p autofold
cargo clippy --all-targets
cargo fmt --check
```

All four should pass before you open a PR. New behavior needs a test — this crate's own
discipline is "honest refusal over a silently-worse result" (see `contract.rs`, `ratchet.rs`);
a PR that adds a code path without a test that fails when the path breaks doesn't meet that bar.

## Pull requests

- Keep PRs scoped to one change. A refactor and a bug fix in the same PR make both harder to
  review.
- Reference the issue it addresses, if any.
- A maintainer (see [`MAINTAINERS.md`](MAINTAINERS.md)) needs to approve before merge.
- After your first merged PR, add yourself to [`CONTRIBUTORS.md`](CONTRIBUTORS.md) in the same
  PR.

## Reporting bugs vs. reporting security issues

Bugs: open a GitHub issue. Security vulnerabilities: **do not** open a public issue — see
[`SECURITY.md`](SECURITY.md).

## Code of conduct

See [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## Commit sign-off

For new contributions, read the [Developer Certificate of Origin 1.1](DCO) and add your own sign-off to each commit you submit. Contributions stay under the existing open-source license applicable to the files. You retain your copyright. The DCO requires no separate CLA, copyright assignment, additional patent waiver or general permission to relicense your work.

Sign only when you can certify one of clauses (a)–(c) and acknowledge clause (d). Check any employer or third-party rights that affect your authority to submit the work. Use your own contributor details with Git:

```sh
git commit -s
```

Git adds a trailer like this fictional example:

```text
Signed-off-by: Example Contributor <contributor@example.invalid>
```

For your own most recent unpublished commit, use `git commit --amend --no-edit -s`. For a shared branch or an open pull request, ask a maintainer how to correct a missing sign-off while preserving shared history. Only the contributor can certify their authority. Never add a sign-off on behalf of another person or automatically sign third-party, bot or AI-assisted work.

The trailer records this certification. Cryptographic signing, tests, review and security reporting follow the repository's existing procedures. The policy applies prospectively and leaves earlier commits and agreements intact.
