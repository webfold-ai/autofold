# tregex

Regex on the **streaming-law membership GET**. Write `regex` syntax, run on a stateless engine:
one window load + one membership GET per coordinate, **no carried state**.

The thesis, in one line: a DFA's `state[n+1]` depends on `state[n]` — a serial chain that is
*latency-bound* (each byte waits on the previous state's table load). Read each position
*independently* instead and the loads **pipeline** — *throughput-bound*. Same answers (byte-exact),
different cost model.

Zero runtime dependencies. `regex` and `aho-corasick` are dev-only (parity tests + the bench).

## What's measured (neutral harness — [rebar](https://github.com/BurntSushi/rebar))

Wired in as a rebar engine vs `rust/regex`, on rebar's real haystacks. rebar verifies every count
**byte-exact** — tregex is *correct* on all of these — and it is currently **slower on every one**:

| benchmark | rust/regex | tregex | tregex slower by |
|---|---:|---:|---:|
| literal `Sherlock Holmes` (count) | 16.0 GB/s | 733 MB/s | **22.4×** |
| literal-alternation, 5 names (count) | 6.1 GB/s | 733 MB/s | **8.5×** |
| word-grep `\b\w{25,}\b` (grep) | 447 MB/s | 113 MB/s | **4.0×** |
| class-count `[A-Za-z]{8,13}` (count) | 474 MB/s | 125 MB/s | **3.8×** |

**Why:** tregex hashes/checks every position *scalar* — a ~733 MB/s ceiling that is roughly
pattern-independent. `rust/regex` skips most of the haystack with SIMD literal prefilters
(memchr/Teddy, 6–16 GB/s) and runs a tight lazy DFA where they don't apply. The membership GET's
position-independence is real but **not sufficient**: a mature SIMD DFA also reads each byte ~once,
with far better constants. Closing 4–22× needs SIMD width (worst on pure literals), and may not
close at all against memchr/Teddy. That is the measured frontier.

> **Retraction.** Earlier I reported a "class-scan 3.7× *win*" from `examples/bench.rs`. That was a
> self-made-harness artifact: my synthetic corpus was random lowercase letters with *rare* digit
> runs, so `\d{6,18}`'s first-byte filter rejected ~99% of positions cheaply. On rebar's *real text*
> a class like `[A-Za-z]` matches almost every byte, the prefilter never fires, and the backtracking
> verify runs everywhere → the same category **loses 3.8×**. Trust the rebar numbers, not the
> in-crate bench (which still exists as `examples/bench.rs` but does not represent neutral results).

## The types are not invented — they fall out of `Polymorphic.Term`

`src/term.rs` is the regex type set *derived* from the universal encoding
(`sanguine .../UniversalEncoding.lean`), not hand-designed. regex-syntax's HIR — the regex crate's
own post-desugar smallest form — has **8 constructors**; under the universal encoding (meaning is
the applicative, not structure) they collapse to the trinity plus the reflexive fourth:

| HIR (8 types) | `Term` | here |
|---|---|---|
| `Empty` · `Literal` · `Class` · `Look` | **one** `K` (constant boundary; predicate is the only freedom) | `term::K` |
| `Concat` | `S_routeF` (sequence) | `Re::Concat` |
| `Alternation` | `S_routeG` (branch) | `Re::Alt` |
| `Repetition{min,max}` | the **spinor** — folded into the `K` predicate, not a form | `K::Class(_,m,n)` |
| `Capture` | inner Term + span side-channel (no recognizer change) | (dropped) |

`Re` is **exactly three** constructors — `Atom`=`K`, `Concat`=`S_routeF`, `Alt`=`S_routeG` — the
trinity `{0,1,/}`, one-for-one with `UniversalEncoding`'s `Polymorphic.Term`. Repetition (the
spinor) is *not* a fourth: a count is a parameter of the boundary predicate (Axiom XX), so it lives
inside `K::Class`. Four HIR atoms are *one* `K`, differing only in the predicate (a byte run, a byte
set, a zero-width position); and `K`'s own three variants are the boundary's sub-trinity
(`Run`=B, `Class`=B/U, `Look`=NB). The engine in `src/lib.rs` is the **lowering**: `Re` → the flat
membership program (`fromTerm` at the metal applicative). The byte-level lift agrees: `sang adapt`
on the HIR source reads **82.7% redundancy / 1.17 bits/symbol irreducible** — the type zoo is mostly
restatement. The collapse is byte-exact (the parity tests pass unchanged through the Term layer).

## Supported syntax

Literals · top-level alternation `a|b|c` · char classes `[...]`/`[^...]` · `.` · escapes
`\d \w \s \D \W \S` and `\. \- \+` etc. · quantifiers `* + ? {n} {n,} {n,m}` · anchors `^ $` ·
word boundaries `\b`. **Not yet:** captures, nested groups, backreferences, Unicode classes.

## The climb to rebar (beat the field on all fronts)

[rebar](https://github.com/BurntSushi/rebar) is the honest measurement vehicle — many engines
(rust/regex, PCRE2, RE2, Hyperscan) across many workloads. "Beat on all fronts" is the mountain;
this crate is the foundation rung. Named rungs, foundation up:

1. **(done)** membership primitive + regex front-end, parity-tested, a real crate.
2. **(done)** registered as a rebar engine (`rebar/engines/rust/tregex`); measured vs `rust/regex`.
   Result above: **correct but 4–22× slower on every benchmark tested.** The neutral harness is the
   record; it retracted the in-crate "win."
3. **(open, now quantified)** SIMD-widen the scalar membership/class GET — the gap is 4–22×, worst
   on pure literals where memchr/Teddy do 16 GB/s. Whether scalar→SIMD closes it against a mature
   SIMD DFA is the real open question, not a foregone win.
4. widen the regex surface (captures, Unicode classes) toward full rebar coverage.

## Layout

- `src/term.rs` — the regex types as they fall out of `Polymorphic.Term` (the `K`-atom + the two S-routings + the spinor), the parser → Term, and the lowering Term → membership program.
- `src/mem.rs` — the multi-pattern primitive: `MemMatch` (membership face) + `Dfa` (transition face).
- `src/lib.rs` — the membership/class engine that runs the lowered program (the stateless GET hot loops).
- `examples/bench.rs` — the competition, measured (deterministic corpus; pass a path to bench a real one).
- `tests/` — byte-exact span parity vs the `regex` crate.
