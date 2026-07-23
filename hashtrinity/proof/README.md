# hashtrinity — proof corpus

The dependency cone that grounds the crate's guarantees, extracted self-contained. Builds green on
its own; `THEOREMS.md` maps each theorem to the API guarantee it backs.

## Build

```sh
cd proof
lake exe cache get      # pull the pinned Mathlib oleans (minutes, cached after)
lake build              # ~3300 jobs; the 6 corpus files build in seconds on top
```

Requires [elan](https://github.com/leanprover/elan); it reads `lean-toolchain` and installs
`leanprover/lean4:v4.30.0-rc2` automatically.

## What's here

| file | contents |
|---|---|
| `HashTrinity/RadixDescent.lean` | fold injectivity, chain separation (HashDOS), load/collision bounds |
| `HashTrinity/FoldDepth.lean`    | why one fold is lossy; the golden-128 / synthesis fold is forced |
| `HashTrinity/GroupProbe.lean`   | the SIMD group probe: winnow-exact, dichotomy, tag width |
| `HashTrinity/Core.lean`         | the four merges are the only container freedom |
| `HashTrinity/Song/*.lean`       | the `run` guards (build = fold of `put`), Mathlib-free |

Zero `sorry`, zero `axiom`.

## Pin policy

Mathlib is pinned by revision in `lake-manifest.json` (rev `89d4407`) and kept, not ported: the cone
uses only a shallow slice — `ZMod`/`BitVec`/`Fintype`/`Finset` + `positivity`/`norm_num`/`linarith` —
no analysis or measure theory, so pinning costs nothing in shipped size and the port would only
re-prove finite-cardinality infrastructure. Bump the rev and the toolchain together, then re-run
`lake build`; a handful of Mathlib-deprecation warnings are expected and harmless.

Some peripheral crate claims (encircle/`Web`, `get_exact` no-compare/`CoordinateReadout`, the `codec`
feature/`SangClone`) cite sanguine modules outside this cone; `THEOREMS.md` lists them as external and
`../scripts/check-theorems.sh` allowlists them.
