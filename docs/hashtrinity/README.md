# hashtrinity

A `K → V` table that is its own address space. Not a wrapper over `std::HashMap` — a flat
power-of-two array, one operation, four merges, no random seed. Faster than hashbrown/foldhash on the
opaque-key count/dedup/index domain and on coordinate keys; HashDOS-immune by construction. Every
performance claim maps to a Lean theorem (`proof/`) or a committed benchmark (`BENCHMARK.md`).

One Table, three faces. Its **CPU** face is the hashmap below. Its **GPU** face is a sovereign
compute engine (raw Vulkan/SPIR-V, no CUDA/cuBLAS/PyTorch) whose quantized GEMV beats cuBLAS ~2.5×
— [see below](#the-gpu-side-portable-sovereign-quantized-compute). Its **learning** face is
[`CountLM`](#the-learning-face-countlm--the-table-as-a-model), a language model that trains by the
accumulate merge and unlearns by exact subtraction. Same structure — the merge is the only freedom.

## One structure, one operation, four merges

A set, a map, a counter, and a graph are the *same* table — the only thing that changes is how two
values for the same key combine. The one mutator underneath is `insert_with(k, v, merge)`; the four
faces pick the merge.

```rust
use hashtrinity::{Table, FoldExt};

// Count (the `+` merge). Absence reads as 0, not None.
let freq = ["the", "cat", "the"].iter().copied().count_by(|w| w);
assert_eq!(freq.count(&"the"), 2);

// Map (last write wins):
let mut m: Table<&str, i64> = Table::new();
m.put("x", 1); m.put("x", 2);
assert_eq!(m.get(&"x"), Some(&2));

// Graph (adjacency):
let mut g: Table<&str, Vec<i32>> = Table::new();
g.push("a", 10); g.push("a", 20);
assert_eq!(g.neighbors(&"a"), &[10, 20]);
```

| face  | build / write       | read        | absent |
|-------|---------------------|-------------|--------|
| Set   | `mark` / `set_by`   | `has`       | `false`|
| Map   | `put` / `index_by`  | `get`       | `None` |
| Count | `add` / `count_by`  | `count`     | `0`    |
| Graph | `push` / `group_by` | `neighbors` | `[]`   |

## Three structures, by what the key is

| type | keeps the key? | use it for |
|---|---|---|
| `Table<K,V>` | yes — exact, returns the key, rejects non-members exactly | a general map/set/counter/graph |
| `CoordMap<K,V>` | no — the address regenerates the key (dense/coordinate keys) | ids, offsets, grid cells |
| `FreqMap<K,V>` | no — routes by fold, `2⁻⁶⁴` false-positive on non-members | dedup / joins / caches / counters on high-entropy keys |

```rust
use hashtrinity::{CoordMap, FreqMap};

// Coordinate keys: the key IS the address — no hash, worst-case probe 1.
let mut c: CoordMap<u64, i64> = CoordMap::coordinate_with_capacity(1_000_000);
c.add(42, 1);

// Opaque keys, no key kept: dedup / count on strings, hashes, URLs.
let mut f: FreqMap<&str, i64> = FreqMap::with_capacity(1_000_000);
f.insert("some-opaque-key", 1);
```

## Why it's fast

Measured against hashbrown AND against steelmen (rayon-parallel hashbrown, identity-hashed
`HashMap<u64,·>` over our own fold) — see `BENCHMARK.md` for the full evidence run:

- **`FreqMap` keeps no key.** On opaque strings vs hashbrown as shipped: build ~1.9× faster,
  get-hit −15 to −26%, get-miss parity, one-third less RAM; dedup of a 4M stream −44% time at 2.8×
  less RAM than an owning `HashSet<String>`. Storage is key-length-independent (17 B/slot whether
  the key is 8 bytes or a kilobyte). It routes by a SIMD group probe over a 1-byte control
  (`_mm_cmpeq_epi8`/`_mm_movemask_epi8` on x86_64, scalar fallback elsewhere).
- **Coordinate keys have no hash.** An integer key smaller than the array indexes directly —
  collision-free, worst-case probe 1. Randomized access: build 2.3–2.9× faster, in-cache reads
  2.2×, RAM −27%; at DRAM scale random reads converge to parity (one cache line is one cache
  line). Sequential/streaming reads run ~10× (pattern-conditional).
- **The exact `Table` wins point hits too** (−14…−26% out of cache) and `get_each` gives a single
  core −30% on bulk reads at 1.0× CPU — memory-level parallelism a `HashMap::get` loop cannot
  express. `encircle` reduces the surface 2.3–3.7× vs serial iteration.

## HashDOS-immune by construction

`k ↦ k·PHI` is a bijection on ℤ/2⁶⁴, so distinct keys cannot fully collide; on a clash the probe
re-addresses by the next radix digit and separates within `⌈64/bits⌉` steps — no bucket to flood, not
"hard to flood" but algebraically absent (`RadixDescent.chain_separates_within_radix`). Coordinate
keys have no hash at all, so the worst-case probe is 1 for any pattern. No random seed: same keys,
same layout, every run — reproducible *and* safe, where std pays ≈4× for SipHash and standalone
foldhash is documented as not adversary-resistant. See `tests/hashdos.rs` and `examples/redteam.rs`.

## The GPU side: portable sovereign quantized compute

The same repository carries a second primitive — a GPU compute engine that is to the device what
the `Table` is to the CPU. It is **sovereign**: a hand-rolled `dlopen("libvulkan.so.1")` and raw
SPIR-V we emit ourselves — no CUDA, no cuBLAS, no PyTorch, no glslang, zero crates. It runs on any
Vulkan 1.1 GPU, and the whole surface is behind one feature flag:

```rust
use hashtrinity::gpu::*;                          // needs `--features gpu`
use hashtrinity::simt::{gemv_bytes, Carrier};

let gpu = Gpu::new()?;                             // dlopen the device, honest-skip if none
let (w, x) = (gpu.upload(&weights_q4), gpu.upload(&input));
let (y, y_ptr) = gpu.host_buffer(m * 4);
let pipe = gpu.pipeline(&gemv_bytes(m, k, 256, 1, Carrier::Q4), 5);
let ds = gpu.bind(&pipe, &[&w, &x, &y, &d, &xs]);
gpu.run(&[Dispatch { pipe, dset: ds, groups: (m.div_ceil(256), 1) }]);  // y = W·x, q4, one call
```

The op alphabet is the same trinity as the CPU table's four merges, lowered to SPIR-V (12 GPU ops =
3 faces × 4). `examples/gemm.rs` is a standalone quantized GEMM verified against the CPU reference;
`examples/simt_decode.rs` runs a full transformer decode on this stack alone.

**What's measured** (RTX 5080, qwen2.5-0.5b, `bench/results_gpu.*.md`, reproduce with
`scripts/bench_gemm.sh` and `scripts/bench_depths.sh`):

- **Quantized GEMV beats cuBLAS f16 ~2.5× at the same matmul.** 8192²: cuBLAS f16 154 µs, our
  q4 integer-DP4A **61 µs** (2.53×); 4096×14336: 131 µs vs **53 µs** (2.47×). The GEMV is
  weight-bandwidth-bound and q4 moves 4× fewer weight bytes; our f16 path is at parity with
  cuBLAS (within ~5%). cuBLAS has no q4 path — the 4-bit carrier is the lever.
- **Single-stream decode beats vLLM 0.24 and SGLang 0.5 at every depth** (our q4 vs their f16
  default): 775 vs 513/524 tok/s at 2k, and at 32k the sparse-attention "knot" holds 615 vs
  vLLM's 422 (+46%) / SGLang's 407 (+51%).
- **The knot's decode throughput is nearly flat with context** (707→615 tok/s, −13% over 16×
  more KV) where dense collapses (−50%). Against llama.cpp Q4_K_M — the strongest baseline —
  llama leads at ≤16k and the knot overtakes it only at 32k (+7.8%).

**Honestly, the flanks that trail:** at matched f16 precision, llama.cpp, vLLM and SGLang all beat
our decode (our f16 attention/glue kernels are less optimized than our quantized path). The knot
computes *approximate* sparse attention, so its long-context throughput edge is not apples-to-apples
on quality — quality-at-depth is a separate, open gate. The full matrix, caveats included, is in
`bench/results_gpu.633ea8b.md`.

## The learning face: `CountLM` — the Table as a model

The Table has a third face. Its CPU face is a hashmap; its GPU face is quantized compute; its
**learning** face is a language model whose entire state *is* a `Table`. Training is the count /
accumulate merge over the suffix filtration — one pass, `+`, no SGD, no backprop, zero tuned
parameters (the Kneser–Ney discounts are read off the table's own count-of-counts). Because the
counts form a group over ℤ, merging shards is exact and order-free and unfolding one is **exact
unlearning** — the thing a gradient-trained model cannot do.

```rust
use hashtrinity::CountLM;

let mut lm = CountLM::new(8);              // order-8 byte context
lm.fold(corpus_bytes);                     // train = the Table's accumulate merge
let r = lm.reader();                       // freeze → the Kneser-Ney read
let bits = r.bits_per_byte(heldout);       // held-out cross-entropy
let text = r.generate(b"the ", 128);       // the spinor loop, O(order)/byte, no KV cache

lm.merge(&other_shard);                    // exact, order-free (train shards independently)
lm.unfold(&other_shard);                   // exact unlearning — bit-for-bit removal
```

Two responsibilities, two types: `CountLM` is the mutable fold state, `Reader` is the frozen read.
`order` is the only knob.

This is a port of the byte counter in the Sanguine proof corpus (`Model.lean`, the `(B,U)` ledger),
where at 18 MB it **beats a 1.71M-param torch Transformer** on bits/byte, top-1, and training speed
simultaneously (`MODEL_MEASUREMENTS.md §1`). On a 5 MB C4 slice at order 8: KNx held-out **2.128
bits/byte** (uniform is 8.0), fold **1.2 s**, exact merge and unfold verified. It's the same insight
as the rest of the library — the merge is the only freedom — turned on next-token prediction: a
model that trains by counting, forgets by subtracting, and never runs a gradient.

## When to reach for it — and when not

Reach for it when keys are dense integers (`CoordMap`), when you dedup/count/index high-entropy
opaque keys and `2⁻⁶⁴` is "never" (`FreqMap`), when you read or build in bulk and want the fold
(`count_by`, `get_all`) instead of a `for` loop, or when you need deterministic flood-proof behaviour
without the SipHash tax.

Do **not** reach for `FreqMap` when you must reject arbitrary non-members exactly or hand back the
stored key — that is `Table`'s job (it keeps the key; note its miss path currently trails hashbrown,
`BENCHMARK.md` §1). If you already run rayon and cores are free, `par_iter` over hashbrown is the
fastest bulk read wall-clock — our `get_each` is for when they aren't (one core, −30%). The fast
paths use x86_64 SSE2 intrinsics with a portable scalar fallback.

## Masquerade surface

Beyond the core table, feature-gated modules mimic `thiserror`+`anyhow`, `proc-macro2`+`syn`+`quote`,
`bitflags`, `hex`, `base64`, `itertools`, `mio`+`io_uring`, `tokio` (core), and
`serde`/`serde_json`+`rkyv`+`prost` — all on the same `Table`, zero runtime deps (not even a
bridge: `hashtrinity_derive` self-hosts on the same `proc_masq.rs` via `#[path]`, no dependency
edge at all). `MASQUERADE.md` maps every replaced crate to its module, its test proof, and its
honestly-named gaps.

## Grounding

`proof/` is a self-contained Lean package (its own `lakefile.toml`, pinned toolchain, builds green on
its own). `proof/THEOREMS.md` maps each guarantee to a named theorem:

- `RadixDescent.chain_separates_within_radix` — HashDOS is algebraically absent, not merely hard.
- `RadixDescent.home_balanced` — the sparse-key home has no hot slot.
- `Core.merge_is_the_only_freedom` / `Song.Table.only_four_merges` — the four faces are the only merges.
- `GroupProbe.winnow_exact` — the SIMD group probe finds the match exactly.
- `Train.ridgeHead_unique` / `Train.gram_stack` / `Train.streaming_law` — the [`foldtrain`](src/foldtrain.rs)
  module trains a linear head as the same order-free fold: a closed-form ridge solve (the unique
  optimum), order-free & shard-mergeable, with exact `unfold` unlearning. External (proven in
  sanguine paper 1's `Train.lean`); `examples/foldtrain.rs` benches it against gradient descent.

`tests/lean_parity.rs` mirrors the proven `#guard`s. The `unsafe` is two disciplined invariants —
by-construction-bounded probe indexing, and "the value is initialized iff `coord != EMPTY`" (the
`MaybeUninit<V>` slot), the latter Miri-verified across build/grow/clone/fuse and a panicking merge
(`tests/drop_safety.rs`).

## License

MIT OR Apache-2.0.
