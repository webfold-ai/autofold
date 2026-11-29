# foldtrain — handoff (→ Clay)

The **training fold** ported into hashtrinity: closed-form training of a linear head as a
drop-in for gradient descent. PyTorch reference is `spinor-ttl/src/spinor_ttl/foldtrain.py`
(+ `spinor-ttl/bench/fold_vs_pytorch.py`). This is the Rust CPU port + a GPU seam.

## What's here (branch `feat/foldtrain`)
- `src/foldtrain.rs` — `FoldTrainer` (`fold`/`unfold`/`merge`/`solve`, closed-form ridge via
  hand-rolled Cholesky, no linalg dep), `fit_logistic` (Newton/IRLS for classification),
  `LinearHead`, `one_hot`. Heavy syrk/wsyrk work (Gram-matrix updates, `U += XaᵀXa`, `C += XaᵀY`) goes through a
  **`GramBackend` trait** — bit-exact `CpuBackend` default. That trait is the GPU seam.
- `examples/foldtrain.rs` — bench mirroring the PyTorch one: regression = exact optimum
  ~36–47× faster than GD; classification ridge 0.833 → iterated-fold Newton 0.853 == GD 0.853
  at 7×; exact unlearn/merge (~4e-14). Pure-Rust GD baseline + PRNG, no deps.
- `tests/foldtrain.rs` + `src/foldtrain.rs` unit tests (8 total). `proof/THEOREMS.md` maps
  `foldtrain` → `Train.ridgeHead_unique` / `drag_posDef` / `gram_stack` / `streaming_law`.
- Status: `cargo build`, `cargo test`, `cargo run --release --example foldtrain`,
  `scripts/check-theorems.sh` — all green, zero new deps, always-on (pure std).

## The finding you need
**hashtrinity has NO Vulkan/DP4A/GPU code.** The "GPU" mentions (`src/codec/web.rs`) are prose;
there are zero GPU deps (no ash/vulkano/wgpu/spirv) and no shaders in the `fold` workspace.
So this is a correct CPU fold + a ready seam, NOT a GPU implementation. Lucas thought the GPU
path was already here — it isn't. Resolve where that work actually lives (song? another
branch? not built yet?) before investing in the Vulkan backend.

## Open calls (Clay's to make)
1. **Real Vulkan+DP4A backend** behind `GramBackend`: quantize augmented rows → i8, `dp4a`
   i32 dot-products in a SPIR-V compute shader, dequant into the f64 `U`/`C`; the d³ Cholesky
   stays on CPU (one-off, tiny). The trait's fold→unfold/order-free contract is what the
   existing tests pin, so a GPU backend is verifiable against them.
2. **Placement**: it's *inside* hashtrinity as briefed, but it adds linear-algebra surface to
   a hashmap crate — might fit better as its own workspace member (`foldtrain` crate depending
   on `hashtrinity`).
3. **Feature-gate** off-by-default to keep hashtrinity's API surface unchanged? (Currently
   always-on; harmless — no deps.)

The math: training `Y ≈ XW` is a solve, not a search — fold the drag `U=XᵀX(+λI)` and cross
`C=XᵀY` (order-free monoid morphism), solve once; `unfold` = exact removal; `merge` = add
states; iterate with softmax reweighting = Newton for cross-entropy. Proven in Sanguine
paper 1's `Train.lean`.
