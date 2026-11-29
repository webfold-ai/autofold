# History purge for autofold (instructions for the owner)

**Nothing in this file has been applied to the remote.** The rewrite below was run only in a
local mirror clone made on 2026-11-29. Rewriting and force-pushing a remote is an owner action. Review the result
before using it. This directory is internal notes; it lists internal paths, so remove `docs/internal/` before the repository is made public. The `docs/hashtrinity/` benchmark documents and logs named below were removed from the tree in the compliance pass (they remain in history until the rewrite is run).

## What the rewrite removes

No paths are removed. Only the text replacements below are applied (home paths in four benchmark logs and three example/bench scripts, the username). The history also contains vendored copies of `hashtrinity/` and `guardfold/` (removed from HEAD before this audit); those are the owner's own code but include snapshots of a still-private repository (`guardfold`); decide whether that matters before the flip.

Plus text replacements in every historical blob (`replace_common.txt`): `/home/<user>/` becomes `/home/user/`,
`/Users/<name>/` becomes `/Users/user/`, any `*twn.network` hostname becomes `internal.example`, and the literal
username `ctown` becomes `user`. Commit messages and author/committer identities are **not** rewritten (see "Not covered").

## Commands (run by the owner, in an empty directory, never in the working clone)

```sh
cat > replace_common.txt <<'EOT'
regex:/home/[a-z][a-z0-9_-]*/==>/home/user/
regex:/Users/[A-Za-z][A-Za-z0-9_-]*/==>/Users/user/
regex:[A-Za-z0-9.-]*twn\.network==>internal.example
literal:ctown==>user
EOT
git clone --mirror https://github.com/webfold-ai/autofold.git autofold.git
cd autofold.git
git filter-repo --force --replace-text ../replace_common.txt 
# verify (all of these must print nothing / 0):
git log --all --name-only --format= | grep -cE '^NOTHING$'
git rev-list --objects --all | grep -cE '^NOTHING$'
# publish the rewritten branches and tags (this is the force-push; owner only):
git push --force --prune origin 'refs/heads/*' 'refs/tags/*'
```

`git filter-repo` removes the `origin` remote on purpose; re-add it with `git remote add origin <url>` before the push.
GitHub rejects updates to `refs/pull/*`; they are handled below.

## GitHub-side steps (cannot be done with git)

1. Old commits stay reachable on GitHub **by SHA and through `refs/pull/*`** after a force-push, and cached views can persist.
   Contact GitHub Support (private repository, sensitive-data removal request) and ask them to run garbage collection and
   purge the cached views and the pull-request refs. Give them the old SHAs listed by `git rev-list --all` in the original mirror.
2. Close or delete the pull requests whose heads still contain purged paths (their `refs/pull/N/head` refs keep the blobs reachable).
3. Alternative: publish from a **fresh repository** seeded from the rewritten mirror. That needs an owner exception to the
   no-new-repos rule and loses stars, issues and PR history.
4. Every existing clone, fork and CI cache still holds the old history; ask collaborators to re-clone.
5. Rotate nothing here: the scan found no real credential (see the audit PR). If you know of one, rotate it first.

## Verification run on the local mirror (2026-11-29)

```text
purged-path commits remaining: 0
purged-path objects remaining: 0
exposure rows before/after: 27 -> 27
after, by type:
      1 agent-harness-text;      2 box-or-cluster-name;      9 home-path;      4 internal-domain;      3 personal-email;      2 private-ip;      6 private-org-link;
      1 jwt;      1 sk-style-api-key; <- secret-shape classes (fixtures)
```

## Residual exposure after the rewrite (path and type only; values never printed)

Rows are paths that still match a pattern after the rewrite; replaced home paths still show as `/home/user/` matches.
Personal-email and private-org-link rows are omitted here (author emails and links to non-public repositories also remain; list in the audit PR comment).

- `boostfold/examples/arena.rs`: home-path
- `boostfold/examples/clickbench.rs`: home-path
- `boostfold/examples/hybrid.rs`: home-path
- `boostfold/gpu/README.md`: private-ip
- `CODE_OF_CONDUCT.md`: internal-domain
- `.github/workflows/release-on-main.yml`: internal-domain
- `hashtrinity/bench_depths.4a1e7a6.log`: home-path
- `hashtrinity/bench_depths.honest.19cd2c0.log`: home-path
- `hashtrinity/bench_depths.honest.log`: home-path
- `hashtrinity/bench_depths.postcleanup.log`: home-path
- `hashtrinity/GPU_PRIMITIVES.md`: agent-harness-text
- `hashtrinity/MASQUERADE.md`: box-or-cluster-name
- `hashtrinity/scripts/bench/sglang_depths.py`: home-path
- `hashtrinity/scripts/bench/vllm_depths.py`: home-path
- `hashtrinity/src/base64.rs`: box-or-cluster-name
- `README.md`: internal-domain
- `SECURITY.md`: internal-domain
- `tregex/tests/parity.rs`: private-ip

## Not covered by this rewrite

- Commit messages and the author/committer names and emails of every commit (a public flip exposes them).
- Internal IPs, hostnames, repository names and Operately ids that appear inside code, test fixtures or datasets
  (the rows above); changing them would change code or corrupt fixtures.
- Whatever is inside forks and clones that already exist.
