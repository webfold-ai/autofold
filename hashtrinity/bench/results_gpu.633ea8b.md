# GPU bench — single-stream decode + gemv · commit 633ea8b

RTX 5080 (Blackwell sm_120), driver via `nvidia-smi`, qwen2.5-0.5b. Reproduce:
`scripts/bench_depths.sh` (decode, all arms) and `scripts/bench_gemm.sh` (gemv vs cuBLAS).
Engine arms use vLLM 0.24.0 / SGLang 0.5.9 offline engines (`scripts/bench/*_depths.py`,
prefill-differenced pure decode, greedy, batch 1). Ours: `simt_decode` GPU-timestamp wall
tok/s, `DEC_UNROLL=32`, best of 5×128. Model RoPE window = 32768, so the deepest matched
depth is 32000 (vLLM/sglang guard past 32768; ours/llama extrapolate).

## Decode — single-stream tok/s (higher = faster)

### q4 (quantized)
| depth | llama Q4_K_M | ours q4 dense | ours q4 **knot** (sparse) |
|------:|-------------:|--------------:|--------------------------:|
|  2048 |        828.6 |         775.4 |                     706.8 |
|  8192 |        729.7 |         649.1 |                     682.7 |
| 16384 |        664.3 |         542.7 |                     649.1 |
| 32000 |    **570.6** |         388.0 |                 **614.9** |

### f16 (unquantized) — before and after the fused-norm kernel
| depth | llama f16 | vLLM f16 | SGLang f16 | ours f16 unfused | ours f16 **fused** | fusion Δ |
|------:|----------:|---------:|-----------:|-----------------:|-------------------:|---------:|
|  2048 |     592.9 |    512.7 |      523.5 |            382.3 |          **449.5** |   +17.6% |
|  8192 |     542.3 |    496.5 |      482.1 |            345.1 |          **401.4** |   +16.3% |
| 16384 |     502.7 |    477.3 |      458.0 |            312.8 |          **357.8** |   +14.4% |
| 32000 |     451.5 |    422.1 |      407.3 |            267.0 |          **291.6** |    +9.2% |

**The f16 path was under-built — confirmed and (partly) fixed.**
- First, the knot *does* apply to f16 (f16+knot flattens the depth curve like q4: 267→347 at 32k,
  +30%), so sparse attention was never the missing piece — the deficit is *per-layer*.
- The cause, in the decode graph: q4 (chart) used `make_fused_gemv` — one dispatch folding
  rmsnorm + quantize + residual into the gemv — while f16 emitted a **separate** rmsnorm step,
  gemv step, and residual `add_inplace`. The fused-norm kernel (`gemv_dp4a_norm`) was
  **chart-only**; no f16 twin existed. ~4 extra barrier'd dispatches/layer (~96/token).
- **The fix (landed):** `gemv_dp4a_norm` generalized to `gemv_norm` — one carrier-generic
  fused-norm gemv (chart → DP4A, direct → f16 `UnpackHalf2x16` + FMA over shared normalized
  activation, via `Kb::direct_fold`). Wiring f16's rms→gemv through it (residual add still
  explicit for now) removes 2 dispatches/layer: **+9–18% f16 decode** (bigger at short context
  where per-layer overhead dominates), argmax-identical to the unfused path, q4 gate byte-identical.
- **One route (landed).** The collapse went all the way: f16 now rides the *identical*
  fold+fusenorm graph as chart — rms, gemv, and residual all folded, no f16-special branches.
  Dispatches/token: f16 **341 → 245** (14 → 10 nodes/layer), now *below* q4's 269 (11/layer;
  q4's extra dispatch is the DP4A activation-quantize, irreducible). The residual fold itself is
  throughput-neutral (it trades a cheap add_inplace for split-K partial-write traffic — "measured
  neutral", as the chart path always noted); the +17% win was the norm fusion. The value of the
  final collapse is architectural: one carrier-generic route, the only per-carrier difference is
  inside the kernel (FMA vs DP4A) and the activation format (f16 needs no quantize chart).
- **Still trailing, honestly:** f16 fused (449 @2k) is 76% of llama f16 (was 64%) and −12% vs
  vLLM — the gap ~halved but the incumbents still lead at f16. Remaining lever: small-shape gemv
  tuning. f16 will never match q4 (4× fewer weight bytes is physics), so q4 stays the flagship.

**What the numbers say (measured, not asserted):**
- **vs vLLM / SGLang:** our q4 (best of dense/knot) beats both at every depth — 775 vs 513/524
  at 2k, and at 32k the knot's 615 beats vLLM's 422 (+46%) and sglang's 407 (+51%). Their
  default is f16; the win is the q4 carrier + knot. (At matched f16, they beat our f16 kernels —
  see below.)
- **vs llama.cpp Q4_K_M** (the hardest baseline — also quantized, mature CUDA kernels): llama
  leads at ≤16k; the **knot** overtakes it at 32k by +7.8% (615 vs 571). The crossover is
  between 16k and 32k. Note this is smaller than the +21%@32k cited from an earlier run — the
  magnitude is model/config-dependent and this is the number that reproduces here.
- **The knot mechanism** (sparse attention, block=64, derived participation cut): decode tok/s
  is nearly flat with depth (707→615, −13% over 16× context) where dense collapses (775→388,
  −50%) and even llama Q4 declines (828→571, −31%). That flat scaling is the long-context lever.
- **Where we trail: matched f16.** At f16 all three incumbents beat our stack at every depth
  (llama > vLLM ≈ sglang > ours). Our f16 attention/glue kernels are less optimized than our
  quantized path — the honest weak flank.
- **Caveat — not apples to apples on quality.** The knot computes *approximate* (sparse)
  attention; the incumbents compute exact attention. Its throughput edge comes from *not*
  reading all KV. Quality-at-depth (NIAH / gate) is a separate open gate, NOT verified here.
  qwen2.5-0.5b caps at 32k, so the 64k regime (where the flat-scaling gap would be larger) is
  untestable on this model.

## GEMV — batch-1, matched shape (the decode projection regime)

cuBLAS f16 (no q4 path) vs our chart gemv. `bench/cublas_gemm.cu` + `simt_gemv`, boost warmup,
L2-defeat, best-of-N.

| shape (M×K) | cuBLAS f16 | ours f16 | ours **q4dp4a** | q4dp4a speedup |
|------------:|-----------:|---------:|----------------:|---------------:|
|      8192²  |   154.1 µs | 155.9 µs |     **61.0 µs** |          2.53× |
| 4096×14336  |   131.1 µs | 137.8 µs |     **53.0 µs** |          2.47× |

f16 is at parity with cuBLAS (within ~5%). q4dp4a (integer DP4A on 4-bit weights) is ~2.5×
faster at the same logical GEMV — the GEMV is weight-bandwidth-bound and q4 moves 4× fewer
weight bytes, sustaining ~830 GB/s effective on the compressed footprint. This is the one
clean, isolated, apples-to-adjacent win; the decode-level gap shows the surrounding kernels
(attention, glue) are where llama/vLLM/sglang are still ahead.
