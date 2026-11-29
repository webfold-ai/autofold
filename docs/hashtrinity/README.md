# hashtrinity

A `K → V` table that is its own address space. Not a wrapper over `std::HashMap` — a flat
power-of-two array, one operation, four merges, no random seed. HashDOS-immune by construction; the
guarantees map to Lean theorems (`proof/`).

One Table, three faces. Its **CPU** face is the hashmap below. Its **GPU** face is a sovereign
compute engine (raw Vulkan/SPIR-V, no CUDA/cuBLAS/PyTorch)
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

## Design notes

- **`FreqMap` keeps no key.** Storage is key-length-independent (17 B per slot whether the key is 8
  bytes or a kilobyte). It routes by a SIMD group probe over a 1-byte control
  (`_mm_cmpeq_epi8`/`_mm_movemask_epi8` on x86_64, scalar fallback elsewhere).
- **Coordinate keys have no hash.** An integer key smaller than the array indexes directly, so it is
  collision-free with a worst-case probe of 1.
- **`get_each`** reads in bulk through a prefetch pipeline and `encircle` reduces in parallel.
  No performance figures are published for either; the benchmark methodology is kept in-house.

## HashDOS-immune by construction

`k ↦ k·PHI` is a bijection on ℤ/2⁶⁴, so distinct keys cannot fully collide; on a clash the probe
re-addresses by the next radix digit and separates within `⌈64/bits⌉` steps — no bucket to flood, not
"hard to flood" but algebraically absent (`RadixDescent.chain_separates_within_radix`). Coordinate
keys have no hash at all, so the worst-case probe is 1 for any pattern. No random seed: same keys,
same layout, every run. See `tests/hashdos.rs` and `examples/redteam.rs`.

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

**Status.** Measurements for the GPU path are kept in-house and are not published in this repository.
The kernels and dispatch API above are the release content. The knot computes approximate sparse
attention.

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
(that corpus and its measurement notes are not part of this repository). On a 5 MB C4 slice at
order 8 the held-out KNx cross-entropy was 2.128 bits/byte (uniform is 8.0) with a 1.2 s fold; exact
merge and unfold were verified. Single run, not a published claim. It's the same insight
as the rest of the library — the merge is the only freedom — turned on next-token prediction: a
model that trains by counting, forgets by subtracting, and never runs a gradient.

## When to reach for it — and when not

Reach for it when keys are dense integers (`CoordMap`), when you dedup/count/index high-entropy
opaque keys and `2⁻⁶⁴` is "never" (`FreqMap`), when you read or build in bulk and want the fold
(`count_by`, `get_all`) instead of a `for` loop, or when you need deterministic flood-proof behaviour
without the SipHash tax.

Do **not** reach for `FreqMap` when you must reject arbitrary non-members exactly or hand back the
stored key — that is `Table`'s job (it keeps the key). The fast
paths use x86_64 SSE2 intrinsics with a portable scalar fallback.

## Masquerade surface

Beyond the core table, feature-gated modules mimic `thiserror`+`anyhow`, `proc-macro2`+`syn`+`quote`,
`bitflags`, `hex`, `base64`, `itertools`, `mio`+`io_uring`, `tokio` (core), and
`serde`/`serde_json`+`rkyv`+`prost` — all on the same `Table`, zero runtime deps (not even a
bridge: `hashtrinity_derive` self-hosts on the same `proc_masq.rs` via `#[path]`, no dependency
edge at all).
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
  sanguine paper 1's `Train.lean`); `examples/foldtrain.rs` exercises it against a gradient-descent reference.

`tests/lean_parity.rs` mirrors the proven `#guard`s. The `unsafe` is two disciplined invariants —
by-construction-bounded probe indexing, and "the value is initialized iff `coord != EMPTY`" (the
`MaybeUninit<V>` slot), the latter Miri-verified across build/grow/clone/fuse and a panicking merge
(`tests/drop_safety.rs`).

## License

Apache-2.0.
