# Frontier baseline — fair (in-memory incumbents), 3-axis Pareto

Date: 2026-07-11 · CPU: i9-14900KF · zstd v1.5.7 · lz4 v1.10.0 · corpora: 8 MB C4 prose /
6 MB Lean+Rust source / 8 MB f32 tensors. (Earlier dated boards live in git history.)

Method: lz4/zstd via their own in-memory `-b` mode (the same no-pipe conditions our in-process
faces get); brotli/xz `-c` pipe-timed; ours best-of-N enc AND dec (`bench_faces`). Ratios are
thermal-STABLE; decode MB/s on this hybrid box swings ±40% with throttle, so treat MB/s as
indicative and confirm speed deltas in CYCLES (`_ladder <file> dense dec` under
`taskset -c 2 perf stat -e cpu_core/cycles/`). '<' = not dominated on (ratio, enc, dec).

## The board (ratios stable; dec MB/s at a cooled machine)

```
================ prose8 (8 MB English) ================
  codec        ratio    enc MB/s   dec MB/s
  lz4-1        1.609      680       5200
 *turbo        1.731      452       3567
  zstd-3       2.648      264       1853
 *seq-fast     2.668      192       1344
  zstd-6       2.842      110       1877
 *lz  (Dense)  2.949       46       1220     denser than zstd-9
  zstd-9       2.948       66       1903
 *max          3.086        3.4     1200     optimal parse; between zstd-9 and -19
  zstd-19      3.326        2.7     1857
  xz-9         3.374        3.0      ~150
  brotli-11    3.385        0.8      ~420
 *codec (CM)   ~4.1         0.1        —     density crown — beats every incumbent on ratio

================ code8 (6 MB Lean + Rust — S's own kernel/proofs) ================
  codec        ratio    enc MB/s   dec MB/s
  lz4-1        2.341      762       5470
 *turbo        2.313      570       2584
  zstd-3       3.650      339       2173
 *seq-fast     3.629      250       1600
  zstd-6       4.024      138       2219
 *lz  (Dense)  3.942       60       1452
  zstd-9       4.167       89       2292
 *max          4.199        5.7     1450     denser than zstd-9
  zstd-19      4.630        3.8     2201
  xz-9         4.701        —          —
  brotli-11    4.720        —          —
 *codec (CM)   ~5.4         0.1        —     density crown — beats every incumbent on ratio

================ weights8 (8 MB f32 tensors) ================
  codec        ratio    enc MB/s   dec MB/s
  lz4-1        0.996    25000      30000
 *turbo        0.992     3513      17634
  zstd-9       1.080      802       1649
  xz-9         1.085        —          —
  brotli-11    1.091        0.8        —
 *seq-fast     1.167      289       1549
 *lz           1.173       42        966     beats EVERY incumbent (planes4 generator)
 *max          1.177       21        975     beats EVERY incumbent
```

## The honest read

- **Structured floats — we win outright.** weights `lz`/`max` 1.173–1.177 vs the best incumbent
  (brotli 1.091): ~8% denser than zstd/xz/brotli. A pure copy-face byte codec cannot see the
  structure inside the float encoding; the `GeneratorBasis` planes4 byte-plane transform does.
- **Text — at the leading edge.** `lz` edges zstd-9 on prose; `max` beats zstd-9 on code; the CM
  crown out-ratios brotli/xz/zstd-19 (the densest points on the board, at CM speed).
- **Text decode ~1.5× behind zstd** (1220 vs 1877 prose) — the residual is zstd's hand-written
  `BIT_DStream` assembly, NOT an algorithm gap: the fused single-container decode was built twice
  (per-symbol and batched) and lost both to our 4-way materialized structure. Closed as a lever.
- **Dense encode ~2× behind** zstd-6 — the RowFinder is 52% of encode, the clean open lever.

## Decode chain wins (this pass — all committed, portable, lossless, ratio-unchanged)

The per-symbol tANS decode chain, taken by proof (each cut grounded in a `Closures/Engineering`
theorem in the sanguine repo), plus sovereign ISA lowering:

- `tans_state_bounded` → drop the per-symbol `& tmask` off the load-address chain (2×-table makes
  it corrupt-safe).
- entry repack `nb[0..4]·sym[8..16]·base[16..]` → `nb = e & 0xF` (one AND, off the shift) — the
  big one, −7% code8 / −7.8% prose.
- shift-amount tracking (drop the redundant `t−apos` sub); o1 address `ctx<<table_log` not a MUL.
- **Sovereign BMI2 dispatch** — `is_x86_feature_detected!("bmi2")` → `#[target_feature]` variant
  with a generic fallback, hot core `#[inline(always)]`. `bzhi`/`shrx` where the CPU has them,
  portable everywhere, NOT a fixed-ISA `target-cpu=native` binary (which SIGILLs off-microarch).
  The same source lowers to `ubfx`/`lsrv` on ARM, Zbb/Zbs on RISC-V.

Net: code8 decode 38.10G → 33.87G cycles (**−11%**), prose 33.29G → 29.05G (**−13%**); the slot
decode is now ~per-symbol parity with zstd's FSE.

The measured law that unlocked it: **only ops on the loop-carried dependency chain move cycles;
off-chain instruction cuts land in the free issue slots.** Profile *instructions* (not cycles) to
find the wall, cut *on the chain*.

## Faces

turbo (byte-emit, no entropy) · seq-fast (single-cell finder, huf literals) · lz = seq Dense
(RowFinder G=16, price-lazy, o1 literals) · max (cost-optimal parse, same format/decoder — the
compress-once-load-many `.seed` profile) · hybrid / codec (CM crown). One flagless sequence
format serves all LZ faces; one decoder. Regenerate this board with `scripts/bench.sh <files>`.
