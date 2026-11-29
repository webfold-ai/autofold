> **Historical measurement notes, not a claim.** The numbers below have no claim-register row with a receipt, a control and a same-data baseline linked from this repository, and parts are retracted inside this file. Do not cite them. (Preview build; see the README.)

# Depth benchmark tracker — ours vs llama.cpp CUDA

Append-only. Every row pinned to a commit; regenerate with `scripts/bench_depths.sh`
(raw log lands beside it as `bench_depths*.log`). Protocol: qwen2.5-0.5b q4, RTX 5080,
batch-1, tg128 at KV depth d. Ours = GPU-active µs/token from timestamps
(`DEC_TSGPU=1 DEC_UNROLL=32 DEC_WARM=d`, median of 5 reps). llama = `llama-bench -p 0
-n 128 -d <d>` (r=5, fa=auto). Warm context is self-generated (a 0.5b loops by a few
thousand tokens — speed/KV-traffic is real, the context is repetitive).

## ⚠ RETRACTED: the 2026-07-08 morning table (commit 4a1e7a6/19cd2c0)

The first depth matrix ("knot flat, +41% at 64k") is **withdrawn — it timed a broken
fold.** `flash_partial` collapses the whole logit vector to token 0 for **nsplit ≥ 64
(= WG)** at long context; the default nsplit was 128 at large tmax, so every row past
~4k was garbage output (the gate at tmax 1024 uses nsplit 15 and never saw it).
Fixed by capping `nsplit ≤ 32` (matches nsplit=1 ground truth; coherent real-text output
verified to 19k). Root cause inside flash_partial at the WG=64 boundary is OPEN.

## HONEST tok/s (GPU-active), commit <this>, nsplit ≤ 32, output verified coherent to 19k

| depth | dense-ours | knot-ours | llama.cpp | knot vs llama |
|---|---|---|---|---|
| 2k  | 777 | 717 | 830 | −14% |
| 8k  | 652 | 697 | 732 | −5% |
| 16k | 296 | 671 | 663 | **+1%** |
| 32k | 223 | 674 | 564 | **+20%** |
| 64k | 265 | 602 | 447 | **+35%** |

(µs/token: dense 1288/1534/3379/4478/3776; knot 1394/1434/1490/1484/1662.)

Read plainly:
- **Dense-ours is now honestly SLOWER than llama at every depth ≥ 8k** (296 vs 663 tok/s
  at 16k). The nsplit≤32 cap serializes the full-cone fold (2048 keys/slice at 64k); we
  lack llama's flash-kernel tuning. The earlier dense-parity story was the broken fold.
- **The knot (sparse) still beats llama at 16–64k** (+1/+20/+35%), now on coherent output —
  because it folds only the kept blocks (kept ~0.04 at depth), doing asymptotically less
  work. This is the mission thesis surviving an honest fold. Crossover ~16k.
- **The knot LOSES at 2–8k** (−14/−5%): attention is ~10% of the token there, the
  selector's ~74 µs floor is pure overhead, sparsity can't pay.
- Dense 64k (3776) < dense 32k (4478) is an unexplained inversion (occupancy/timing at
  slice_max=2112 shared); flagged, not chased — dense-ours is the losing path regardless.

## energy (J/token = avg W ÷ tok/s, llama power.draw @10 Hz during tg)

| depth | llama W | llama J/tok |
|---|---|---|
| 2k | 141 | 0.170 |
| 8k | 116 | 0.163 |
| 16k | 141 | 0.213 |
| 32k | 195 | 0.347 |
| 64k | 255 | 0.591 |

Ours per-depth W not sampled with the same method yet (NVML whole-step pass at 64k-pos
gave ~113 W earlier, but that was on the broken fold — re-measure). TODO: add power
sampling to the ours runs so J/tok is a fair same-method comparison.

## OPEN, ranked by what the measurements name

1. **Root-fix the flash nsplit≥64 collapse** (mitigated by the cap; the cap costs dense
   long-context speed). See memory `flash-nsplit-collapse`.
2. **The O(log n) tree selector** — validated on real 8k C4: kept survivors cluster into
   2 of 16 coarse groups (`tree_gather_complete` licenses the prune). Would cut the O(n)
   selector (352 µs at 64k) and could lift the knot's short-end floor.
3. **Same-method energy for ours.**
4. **Quality at depth** — blind judge currently at ≤0.5k prompts; extend to 8–64k.
