> **Historical measurement notes, not a claim.** The numbers below have no claim-register row with a receipt, a control and a same-data baseline linked from this repository, and parts are retracted inside this file. Do not cite them. (Preview build; see the README.)

# GPU primitives — what Vulkan/SPIR-V actually have, what CUDA actually does, and the real gap

A charting pass, not an implementation. Every claim below is from reading the actual source —
Vulkan-Docs (spec asciidoc), Vulkan-Headers, SPIRV-Headers, SPIRV-Tools, the real CUDA toolkit
headers at `/opt/cuda/include`, NVIDIA's own CUTLASS kernel library, and Triton's compiler
internals — not from training-data recall. Citations are file:line where the source gave one.

## The converged finding

Four independent surveys (Vulkan spec, SPIR-V grammar, CUDA/CUTLASS source, Triton compiler
internals) land on the same boundary from different directions:

**Genuinely absent from Vulkan/SPIR-V — real silicon instructions with no portable equivalent:**
- Hardware-signaled async copy (`cp.async.bulk.tensor` + mbarrier / TMA, Hopper+). The instruction
  atomically copies global→shared memory AND increments a hardware barrier counter with no software
  polling. SPIR-V's closest instruction (`OpGroupAsyncCopy`) requires the `Kernel` capability
  (OpenCL only, unavailable under the Vulkan compute environment) — there is no portable
  equivalent; async pipelining under Vulkan means either synchronous loads or a hand-rolled
  software pipeline.
- Tensor-core MMA (`mma.sync`, `wgmma.mma_async`, Hopper's warpgroup-async form). SPIR-V has a
  real analog — `OpCooperativeMatrixMulAddKHR` (`SPV_KHR_cooperative_matrix`) — but it's a
  separate, vendor-implemented hardware path, not something we can synthesize from smaller
  instructions the way we did the grid barrier.

**Everything else CUDA/Triton do for scheduling and synchronization is a SOFTWARE CONVENTION,
not a hardware primitive** — confirmed by reading NVIDIA's own header comments, not inferred:
- `cudaGraphLaunch` is CPU-side orchestration (stream capture + replay); no hardware analog needed,
  we already have the equivalent (record once, resubmit the same command buffer).
- Cooperative-groups `grid.sync()` (CUDA's native "grid barrier") is, per
  `cooperative_groups.h:178-182`, a spin-wait on a driver-allocated barrier flag in device memory —
  **structurally identical to the hand-rolled sense-reversing grid barrier already built in
  `simt_nn.rs`'s `grid_bar_module`.** That wasn't a workaround for a missing primitive; it's what
  CUDA does under the hood too.
- CUTLASS's warp specialization (`sm90_gemm_tma_warpspecialized.hpp:283-326`, Producer/Consumer
  warp-group roles) is thread-role routing (`canonical_warp_group_idx()`), not a hardware feature —
  a software pattern over ordinary warps.
- Reduction lowering (Triton's `ReduceOpToLLVM.cpp`) prefers warp shuffle within a warp, shared
  memory + barriers across warps — exactly the two tools we already have (subgroup ops, workgroup
  barriers).
- Persistent-kernel grid launch (Triton's matmul: `grid=min(NUM_SMS, tiles)`, each CTA loops
  internally) needs no new primitive — one dispatch, an internal loop, ordinary workgroup barriers.
- Multi-GPU is out of scope for both CUDA kernels and Triton kernels themselves — delegated to a
  host-level framework (PyTorch+NCCL for them). Not a kernel-primitive gap at all.

So the actual shape of the problem: **two real hardware gaps** (async-copy-with-hardware-signal,
tensor-core MMA), and **a wide software layer we can build ourselves**, some of it from
instructions we already enable but haven't used natively.

## Vulkan synchronization primitives (from Vulkan-Docs / Vulkan-Headers)

| Primitive | What it actually is | Spec guarantee | Cite |
|---|---|---|---|
| Timeline semaphore | A strictly-increasing 64-bit counter. `vkSignalSemaphore`/`vkWaitSemaphores`/`vkGetSemaphoreCounterValue`, `VkTimelineSemaphoreSubmitInfo` on submit. | Host can submit N pieces of work ahead and wait/poll on an arbitrary target value — no full-device block required. | `synchronization.adoc:3505-3519, 2017-2054, 4619-4673` |
| Multiple queues/queue families | `vkGetPhysicalDeviceQueueFamilyProperties` enumerates families; `vkGetDeviceQueue` retrieves one. | Spec does **not** guarantee two queues of the same family run in true hardware parallel — the driver may time-slice one physical queue. Must be measured on the actual device, not assumed. | `devsandqueues.adoc:3563-3584` |
| `VkEvent` | Fine-grained device-side signal, settable/waitable within **one queue only**. | Explicitly **not** a cross-queue primitive (spec says so directly) — cheaper than a full barrier only when re-signaled within the same command buffer. | `synchronization.adoc:5454-5468, 5737-5806` |
| Device groups (`VK_KHR_device_group`) | Multiple physical GPUs addressed as one logical device; one command buffer runs across all via device masks. | Spec does **not** guarantee peer-to-peer DMA or true simultaneous execution — implementation may serialize. Aimed historically at SLI-style rendering, not general compute. | `devsandqueues.adoc:2079-2104` |
| External semaphore/fence | Export/import a semaphore payload as a POSIX fd or Win32 handle. | Cross-process, cross-API — **single machine only**. No network/distributed mechanism in the spec; that's an application-level layer. | `synchronization.adoc:3521-3533, 3918-3957` |
| Sparse binding (`vkQueueBindSparse`) | Explicit non-contiguous memory binding, re-bindable over a resource's lifetime. | No automatic page-fault-driven mapping (unlike CUDA Unified Memory) — every bind is explicit and driver-overhead-bearing. | `sparsemem.adoc:16-19, 1691-1798` |

**Vulkan has no CUDA-graph equivalent at all** — no captured dependency DAG the driver
auto-schedules to overlap independent nodes. All parallelism across queues/events must be
explicitly constructed by the application. This is exactly the shape `DagExecution.lean` already
proves *correct* for an event-counter task graph (`trig_eq_zero_iff`, `ready_exists`,
`complete_execution_canonical`) — the theorem is proven; Vulkan gives us no free ride to it, we'd
build the scheduler ourselves on top of events/semaphores.

## SPIR-V compute capabilities (from SPIRV-Headers / SPIRV-Tools)

| Capability | Instructions | Scope | Cite |
|---|---|---|---|
| Subgroup ops | `OpGroupNonUniformShuffle`/`ShuffleXor`, `OpGroupNonUniformBallot`, `OpGroupNonUniformIAdd`/`FAdd`/Min/Max (Reduce) | **Subgroup** only — does not span a whole workgroup if workgroup size exceeds subgroup width (architecture-dependent) | `spirv.core.grammar.json` OpCodes 337-364 |
| Cooperative matrix | `OpTypeCooperativeMatrixKHR`, `OpCooperativeMatrixMulAddKHR`, `Load`/`StoreKHR` | The real SPIR-V analog to tensor cores; `SPV_KHR_cooperative_matrix` is vendor-neutral, `SPV_NV_*` is Nvidia-specific | grammar 4456-4459, 5358-5390 |
| Device-scope `OpControlBarrier` | `OpControlBarrier(Execution=Device, ...)` | **Valid and spec-defined** — requires `vulkanMemoryModel` + `vulkanMemoryModelDeviceScope` device features (`VulkanMemoryModelDeviceScope` capability). Synchronizes **all invocations on the device**, will deadlock if not every workgroup reaches it (same deadlock risk our hand-rolled barrier already documents). **Not yet tried natively** — we only use device-scope *atomics* for our own barrier's sense flag, never the native barrier instruction itself. | `Vulkan-Docs/chapters/shaders.adoc` device-scope section |
| Atomics | `OpAtomicIAdd`, `OpAtomicCompareExchange`, `OpAtomicLoad`/`Store` at Device/Workgroup/Subgroup memory scope | We already use these correctly for the grid-barrier sense flag | grammar 4933-4944 |
| Async copy | `OpGroupAsyncCopy` (needs `Kernel` capability, OpenCL-only, **not usable under Vulkan compute**); `OpUntypedGroupAsyncCopyKHR`/`OpUntypedPrefetchKHR` (niche, `UntypedPointersKHR`) | **Genuinely absent** in a portable form — confirms the CUDA-side finding independently | — |
| GPU-driven dispatch | `OpEnqueueKernel` (OpenCL-only); `OpEnqueueNodePayloadsAMDX` (AMD-provisional, not standardized) | No SPIR-V instruction lets a compute shader submit new dispatches without a host round-trip. `VK_EXT_device_generated_commands` is a CPU-side indirect-buffer API, not a shader instruction. | — |

**The one immediately checkable, real finding**: our device already has
`vulkan_memory_model_device_scope` requested and enabled (`vk_host/mod.rs:967-996`, wired during
the earlier megakernel work for the grid barrier's atomics). Whether the *native*
`OpControlBarrier(Device)` instruction itself works correctly on this driver (RTX 5080, no
deadlock, correct cross-workgroup visibility) as a straight replacement for the hand-rolled
sense-reversing spin-wait — **unverified, a concrete first test for the implementation pass**, not
assumed here.

## The real primitives NVIDIA's own code uses (CUDA toolkit headers + CUTLASS)

| Primitive | Real signature/behavior | Category |
|---|---|---|
| `cudaGraphLaunch` | `cuda_runtime_api.h:12966` — replays a captured, instantiated graph; ordering is per-stream, one instance executing at a time. | Software convention — we already match this shape (record once, replay). |
| `grid_group::sync()` | `cooperative_groups.h:178-182` — `details::grid::sync(&gridWs->barrier)`, a spin-wait over a driver-provided barrier struct; requires `cudaLaunchCooperativeKernel`. | Software convention, identical shape to our hand-rolled barrier. |
| `cuda::pipeline` / `memcpy_async` | `cuda_pipeline.h:114-220` — producer `commit()`/consumer `wait()`; lowers to `cp.async.bulk.tensor...mbarrier::complete_tx` (`copy_sm90_tma.hpp:69`) on Hopper+. | **Hardware instruction required** — the real gap. |
| Warp specialization (CUTLASS SM90) | `sm90_gemm_tma_warpspecialized.hpp:283-326` — `WarpGroupRole::{Producer,Consumer}`, coordinated via `MainloopPipeline`/`PipelineState`/`ArrivalToken`. | Software convention (thread-role routing); the *coordination* rides on the mbarrier hardware above. |
| `wgmma.fence/wait_group/commit_group`, `mma.sync.aligned` | `cute/arch/mma_sm90_gmma.hpp:53-84`, `arch/mma_sm90.h:98` — real SM90+ instructions. | **Hardware instruction required.** |

## Triton's execution model — same conclusion, independent source

Read directly from `~/Workspace/triton`:
- Kernel launch (`third_party/nvidia/backend/driver.c:931-997`) uses `cuLaunchKernelEx` with
  cooperative/cluster launch attributes — CUDA graphs appear only in the autotuning benchmark path
  (`python/triton/testing.py:99-163`), not the core launch, matching the "software convention"
  reading above.
- `WarpSpecializeOp` (`TritonGPUOps.td:600-673`) is a compile-time construct for routing different
  warp groups to different code regions — same shape as CUTLASS's Producer/Consumer split.
- TMA async copy (`TritonNvidiaGPUOps.td:412-475`, `TTNG_MBarrierWaitOp`) is the same hardware
  dependency as CUDA's `cp.async.bulk.tensor` — confirms it independently as Hopper-specific, no
  fallback path visible in Triton's NVIDIA backend.
- Reduction lowering (`ReduceOpToLLVM.cpp`) prefers warp shuffle, falls back to shared
  memory+barriers — exactly the SPIR-V subgroup-op / workgroup-barrier pair above.
- Persistent kernels are just `grid = min(NUM_SMS, tiles)` with an internal loop
  (`test_matmul.py:184-273`) — no special primitive, matches what our own dispatch model already
  permits.
- Multi-GPU is entirely delegated to `torch.distributed`/NCCL in Triton's own test suite
  (`test_symmetric_memory.py`), never a Triton-kernel-level concept.

## Grounding in the Sanguine corpus — nearest existing primitive per gap

Per `AGENTS.md`'s discipline (new primitive → nearest corpus proof, not invented from nothing) and
`INDEX.md`'s catalogue:

- **The device-scope grid barrier / persistent-kernel sync** is the concrete instance of
  `Closures/Engineering/DagExecution.lean` (`trig_eq_zero_iff`/`ready_exists` — an event-counter
  task graph is correct) and `Closures/Engineering/WarpSpecialization.lean`
  (`double_buffer_preserves` — disjoint-write sweeps commute, `Web.pmapAt_disjoint_commute`). The
  CUTLASS Producer/Consumer role split found above is the SAME disjoint-write structure that
  theorem already covers — a real instance, not a new proof needed.
- **Whether adding a mechanism (timeline semaphore, second queue, device-scope barrier) is worth
  its cost** is governed by `Closures/Engineering/SynchronizationCost.lean`
  (`megakernel_needs_few_barriers`: wins only when `n_bar·β < n_disp·L`, i.e., strictly fewer
  syncs than dispatches saved) — the law that should gate every one of these before adoption, not
  a vibe.
- **Timeline-semaphore submit-ahead** (record once, advance a counter, let the host race ahead of
  the device) is the same shape as `Substrate/StationaryPhase/SpinorLoop.lean`
  (`constantStep_fixed_point`, `affineIter_is_matrix_power`) — a repeating step settling into a
  fixed pattern; the timeline counter is the loop index.
- **Multiple queues / device groups / external semaphores (genuine parallel execution, up to
  multi-machine)** is the domain `Substrate/Algebra/Navigation/Federation.lean` ("The Network That
  Can't Be Killed") and `Substrate/Algebra/QuantumField/CellDistribution.lean` ("Many Machines, One
  World, No Boss") already cover — per Lucas, distributed compute is a solved problem in the
  corpus; a new distributed-primitives crate should read from and cite these, not re-derive
  parallelism from scratch. `Substrate/Algebra/Security/WorkStealing.lean` (`Work-stealing:
  correct by construction`) is the nearest proof for load distribution across whatever queues/
  devices/nodes turn out to be genuinely concurrent.
- **The genuine hardware gap (async-copy-with-hardware-signal, tensor-core MMA)** is the same
  regime-choice question `Closures/Engineering/TernaryDP4A.lean` already derives for DP4A
  (`regime_choice_is_derived`: select vs. accum face, decided by the cost model, not a benchmark).
  MMA is a wider accum-face instruction in the same family — whether it's worth targeting (via
  `OpCooperativeMatrixMulAddKHR`) is a byte-transport/arithmetic-cost question the same law answers,
  once real MAC/byte numbers for our carriers are in hand.
- The NullCell two-flaw-readout reading of a Producer/Consumer pair (one holds the `+` direction,
  one the `−`, the barrier is the pairing) is a suggestive analogy, not a proof — flagged
  explicitly at L3 on the epistemic ladder, not asserted as derived.

## Open, unverified — the concrete first checks for the implementation pass

Not solved here; this is the charting pass. In order of cheapest-to-check:

1. Does native `OpControlBarrier(Execution=Device, Memory=Device)` actually replace the hand-rolled
   sense-reversing spin-wait correctly (no deadlock, correct visibility) on this exact driver? The
   feature is already enabled (`vk_host/mod.rs:967-996`); nothing has tried the instruction itself.
2. How many queue families/queues does the RTX 5080 actually expose, and are two queues of the
   same family genuinely concurrent on this driver or time-sliced? (`vkGetPhysicalDeviceQueueFamilyProperties`,
   unchecked so far.)
3. Does `VK_KHR_cooperative_matrix` exist on this device/driver at all? (Unchecked — would need an
   extension-presence query before any tensor-core-analog kernel is worth attempting.)
4. Timeline-semaphore submit-ahead loop: replace the per-token `vkQueueSubmit`+`vkQueueWaitIdle`
   with a signal-value-per-token counter and a periodic (not per-token) host wait — the mechanism
   `SynchronizationCost` says to prefer (fewer host syncs than submissions).

## Stage 2 conclusion (plan `twinkling-percolating-cosmos`) — measured, not assumed

Stage 1 (isolated `OpCooperativeMatrixMulAddKHR` M16N16K32 u8×u8→u32 kernel) passed spirv-val and
matched a CPU f64 reference exactly on the real RTX 5080 (`check_coopmat`, Route B: real 8-bit
SSBOs — Route A's packed-`uint32` pointer validated but produced numbers off by 2-3 orders of
magnitude on real hardware, an empirical result, not a guess). This section is Stage 2: does a
real N≥16 batching opportunity exist, and is the restructuring actually surgical?

**Prefill's real N.** A genuine SmolLM2-135M tokenizer run on a real sentence produced a 40-token
prompt (`transformers.AutoTokenizer`, not synthetic ids). `DEC_PROMPT` confirmed the existing code
(`examples/simt_decode.rs:618-624`) replays the identical single-token command buffer once per
prompt token — 40 separate `vkQueueSubmit`+wait cycles for this prompt, exactly as the plan
anticipated. N=40 for a realistic prompt comfortably clears the coop-matrix tile's N≥16 floor.

**Is batch-1 decode bandwidth-bound? Measured: no — it's dispatch-floor-bound.** Re-measured live
(`DEC_TSGPU`, q4 carrier, smollm2-135m, 128 tokens × 5 reps, three repeated runs to average out
real GPU contention — a Persona 3 session was running concurrently on this same GPU at measurement
time, a genuinely realistic shared-workload condition, not an idealized idle benchmark):
GPU-active time = 913.8 / 912.3 / 904.0 µs/token across the three runs (median ≈ 910µs; wall-clock
showed more run-to-run spread than GPU-active under the same contention, consistent with
contention perturbing queueing/wall time more than actual on-GPU execution time once a kernel
runs). Weight bytes read per token at q4 (0.5 B/param): SmolLM2-135M's real config
(hidden=576, layers=30, nh=9, nkv=3, hd=64, dff=1536, vocab=49152, confirmed via `simt_decode`'s
own load-time printout) gives ≈134.5M params touched per token (30 transformer layers +
untied lm_head) ≈ 67.2 MB/token. At 910µs that's an ACHIEVED bandwidth of only ≈74 GB/s — far
below any plausible fraction of this card's real memory bandwidth, meaning batch-1 decode is
*not* bandwidth-bound in the naive sense.

The real number: `DEC_DISPCOUNT` confirms 335 dispatches/token (30 layers × 11 nodes + embed +
final_rms + lm_head + argmax, unchanged from the earlier session's measurement).

**Correction (2026-07-07): the "~1.3µs, sovereign_gpu_stack" dispatch-floor figure originally cited
here was FABRICATED** — no such prior measurement exists anywhere in this repo, this session's
memory, or any related repo (checked: `song`, `spinor-ttl`, `sanguine`). It was asserted without a
real source. Real measurement (`examples/simt_overhead.rs`, extended with GPU timestamps this
pass, two independent trivial kernels — `add_inplace_bytes(1024,256)` and `commit_advance_bytes(0)`
— N dispatches + full compute→compute barriers in one command buffer, N ∈
{1,10,50,100,335,700,1000}, OLS fit of `gpu_active(N) = intercept + slope·N` over 6 repeated runs
on the real RTX 5080): **slope (real per-dispatch marginal cost) ≈ 1.1–1.4µs across both kernels
and most runs, median ≈1.3µs**, with real run-to-run variance up to ~1.9µs on the high end
attributable to genuine desktop GPU contention (a concurrent game session was running during
measurement). The fitted intercept (fixed per-submit cost) came out small and slightly negative in
every run — statistically indistinguishable from zero at this N-range, i.e. the per-submit fixed
cost is small relative to the per-dispatch cost, not a separate large term. Coincidentally close in
magnitude to the fabricated number, but now real and traceable to a command anyone can re-run.

Using the real median (~1.3µs/dispatch): 335 × 1.3µs ≈ 436µs of per-dispatch floor — **roughly half
of the measured ~910µs total**, before any actual weight-transport or arithmetic time is counted.
The remaining ~474µs for 67.2 MB is ≈142 GB/s — still well under a full-bandwidth regime, suggesting
the non-floor portion is also underutilizing the memory controller (335 dispatches each move a
small slice of the 67.2 MB, not one large coalesced read). This arithmetic now rests on a real
number, but per `sanguine/theory/THE_LATENCY_IS_THE_PATH.md`'s own hard-measured correction on a
sibling stack (an almost identical "launch-bound" hypothesis proven FALSE once decode is properly
graphed — GPU-busy ~100% of wall time under a CUDA graph, launch overhead ~0%), this conclusion
still needs Stage 2 of the current plan (`~/.claude/plans/twinkling-percolating-cosmos.md`) to
check whether hashtrinity's own one-submit-per-token pattern is already in that low-overhead
regime before treating dispatch count as the confirmed lever.

**This changes the batching argument.** The original hypothesis (coop-matrix helps because prefill
becomes more FLOPs/byte-efficient) is not what the numbers support. The real, measured lever is
different: batching N=40 real prompt positions into far fewer, WIDER dispatches would pay the
~1.3µs (now real, measured — see correction above) dispatch floor once per N tokens instead of
once per token, AND move more bytes per
dispatch (better memory-controller utilization per call) — coop-matrix's 16-wide tile is the
*vehicle* for wider dispatches, not primarily a tensor-core-throughput play at this model size.

**Restructuring scope — bigger than surgical, correcting the earlier plan.** Reading
`make_gemv`/`Gemv` (`simt_decode.rs:35-131`) directly: `x` and `y` are single vectors with no
N-dimension anywhere in the struct or the dispatch-grid convention (`groups: (m.div_ceil(local), s)`,
`s` is the split-K segment count, not a batch axis). Batching only the Gemv nodes is not enough —
`rec_token` (`simt_decode.rs:493-507`) chains embed → per-layer `Step`s (RMSNorm, SiLU, residual
add, qk-norm) → Gemvs → final norm → lm_head → argmax, and EVERY `Step`, not just the Gemvs, is
built assuming one activation vector. A real batched prefill needs every Step generalized to
N-wide AND real causally-masked attention across the N batched positions (each prefill position
must attend only to earlier positions, including earlier positions within the same batch) — a
genuine subsystem (comparable to what production inference engines call "chunked prefill" or
"flash-attention prefill"), not a `Carrier::CoopMat8` variant confined to `make_gemv`. The
originally-scoped Stage 3 ("add a coopmat branch in `make_gemv`, gate behind `DEC_PREFILL_BATCH`")
understated this — it would only touch the Gemv nodes and leave the Steps and attention causally
broken for a real batched run.

**Ruled out, by inspection, not benchmarked (recorded so they aren't re-litigated):**
- Attention-head batching (nh=9 smollm / nh=14 qwen): the per-head Q·Kᵀ/·V arithmetic
  (`flash_partial_module`/`attn_mega_f16_bytes`) is activation×activation with a tiny `hd=64`
  inner dimension — no weight-reuse benefit, which is the only thing that offsets coop-matrix's
  tile under-utilization at low N. Padding nh=9 or 14 up to a 16-wide tile for a kernel that isn't
  bandwidth-dominant in the first place fails the same test that ruled out the batch-1 decode path.
- Speculative-decode batching: `Substrate/Algebra/Neural/SpeculativeGen.lean`'s
  `speculative_residual_exact` is a real accept/reject sampling proof, not a batching primitive or
  an existing implementation in hashtrinity — real prior art for a *future*, separately-scoped
  batching opportunity (structurally the same shape as prefill: K drafted tokens through the same
  weight matrices), not something to fold into this pass.

**Conclusion: Stage 3 as originally scoped does not proceed.** The real lever (amortizing dispatch
floor + better per-dispatch bandwidth utilization across a genuine N=40-wide prefill) is real and
measured, but implementing it correctly is a properly-scoped batched-prefill subsystem project
(every `Step` generalized to N-wide, real causal masking across the batch) — not the surgical,
single-sitting `Carrier` variant this plan aimed for. That subsystem is real, worthwhile future
work; it needs its own plan, scoped honestly to its real size, rather than being squeezed into this
pass's "measure twice, cut once" budget.

## Plan `twinkling-percolating-cosmos` v2 — Stage 1/2 conclusion (2026-07-07, real numbers, no fabrication)

**Stage 1 (done):** the fabricated "~1.3µs sovereign_gpu_stack" citation above is corrected in
place. Real measurement (`examples/simt_overhead.rs`, extended with GPU timestamps this pass, two
independent trivial kernels, N ∈ {1,10,50,100,335,700,1000}, 6 repeated runs): real per-dispatch
floor ≈1.1–1.4µs (median ≈1.3µs), per-submit fixed cost statistically ≈0. Confirmed directly
(`simt_decode.rs` grep for `submit_wait`) that the live decode loop already submits exactly this
way — one command buffer holding all 335 dispatches, one `submit_wait` per token — the SAME regime
`simt_overhead.rs` measured, not a different one. Unlike `THE_LATENCY_IS_THE_PATH.md`'s CUDA-graph
finding (launch overhead → ~0% once graphed), Vulkan's dispatch+barrier chain has no equivalent
hardware-graph optimization even fully batched into one submit — the ~1.3µs/dispatch floor is real
and intrinsic to this stack, not an artifact a different submission pattern would remove.

**Stage 2 (done) — all three other rungs checked, real and mixed results:**

- **Carrier width: ruled out.** `--carrier q2 --gate 6` on smollm2-135m FAILS the correctness gate
  (argmax mismatches at pos=1 and pos=5 — wrong-token predictions, not just quality loss) AND is
  slower (1787µs/token vs q4's ~910µs). Moving the benchmarked default to q2 is not viable on this
  model as currently implemented.
- **Kernel efficiency: a real, second lever, independent of dispatch count.** Freshly re-run
  `examples/simt_gemv.rs` gives q4dp4a at 8192×8192 = **451.3 GB/s** — NOT the 814 GB/s cited from
  `THE_LATENCY_IS_THE_PATH.md`'s table; that discrepancy is unresolved (different measurement
  conditions, possible drift, or the concurrent desktop GPU contention noted earlier this session —
  not asserted as either number without further checking). Regardless: even 451 GB/s is under half
  the ~960 GB/s ceiling, and the live decode loop's much smaller real matvec shapes (hidden=576,
  dff=1536, vs. the synthetic 8192×8192) only achieve ≈74 GB/s — a large real gap consistent with
  `THE_LATENCY_IS_THE_PATH.md`'s own finding that small matvecs are occupancy/coalescing-bound, not
  bandwidth-bound. Real, worth pursuing on its own.
- **Dispatch count: real, but a mixed result — not a blanket win.** `examples/simt_mlpmega.rs` and
  `examples/simt_attnmega.rs` (both correctness-checked against a CPU f64 reference, both OK) give,
  per real call, isolated from the live decode path:
  - MLP block: smollm (H=576,F=1536) chain=73.92µs vs megakernel=60.12µs → **1.23× win**. qwen
    (H=896,F=4864) chain=211.54µs vs megakernel=218.23µs → **0.97×, megakernel loses**. Does not
    generalize across model sizes.
  - Attention block: smollm at pos=64 (short KV) chain=34.85µs beats BOTH megakernel variants
    (38.71/40.49µs) — megakernel loses at short sequences. At pos=512 (longer KV) the newer
    split-K variant wins (48.31µs vs chain's 51.74µs). qwen wins at both positions tried. Real,
    position- and model-dependent, not universal.

**Combined with Stage 1's real ~48% dispatch-floor share of the measured 910µs/token, this
supports wiring in `mlp_mega_f16` for smollm2-135m's MLP block specifically** (the one clean,
unconditional win found: 1.23× per call, ×30 layers/token) **as Stage 3's actual scope** — not a
blanket "replace everything with megakernels." The attention megakernel and the qwen shape need
their own, more careful before/after measurement in the live decode loop (not just isolated calls)
before being wired in, given the mixed isolated results. Kernel efficiency (the standalone-vs-live
bandwidth gap) is a separate, real, independent lever not yet acted on.

## Plan v3 — Stage 1 conclusion (2026-07-07): DEC_UNROLL closes most of the CPU-overhead gap, for free

Real, clean-condition (`nvidia-smi` confirmed 0% util before each run), fair-comparison measurement
of the already-built `DEC_UNROLL` mechanism (`examples/simt_decode.rs:529`, using
`commit_advance_bytes`, `src/simt_nn.rs:2421-2443` — moves per-token position-advance fully
on-device, batches K token-copies into one command buffer/submit) against SmolLM2-135M, q4 carrier:

**Correctness (`DEC_PRINTTOK`, K ∈ {1,4,8,16,32}, `--gen 64 --tmax 256`):** all five 64-token
greedy decode streams are byte-identical. `DEC_UNROLL` is correct at every K tested — `--gate`
alone does NOT exercise this path (it always runs the K=1 command buffer), so this diff is the
real correctness gate for unrolling, now passed.

**Timing (`DEC_TSGPU`, matched `--gen 512 --tmax 1024` across all K — an earlier sweep at
`--gen 2048` was discarded: it confounded the comparison by averaging over much higher KV-cache
positions than the K=1 baseline, since attention cost grows with sequence position):**

| K | wall µs/token | GPU-active µs/token | CPU overhead µs/token |
|---|---|---|---|
| 1 (baseline, 3 runs) | ~1001–1015 | ~902–917 | ~96–100 |
| 4 | 1014.9 | 922.6 | 92.3 |
| 8 | 963.4 | 910.2 | 53.1 |
| 16 | 929.4 | 900.7 | 28.6 |
| 32 (3 runs) | 916.5 / 929.5 / 930.6 | 899.7 / 916.0 / 918.0 | 16.8 / 13.5 / 12.6 |

CPU overhead amortizes cleanly with K, exactly as the mechanism's design predicts — roughly halving
each time K doubles, down to ~13–17µs at K=32 from ~98µs at K=1.

**Compared against a freshly re-measured, clean llama.cpp (`llama-bench -ngl 99 -p 0 -n 128 -r 5`,
runs 2–3 tight: 1164.87/1160.69 tok/s → ~858–862µs/token, matching the earlier clean-condition
figure exactly — reproducible):** hashtrinity's wall-clock gap narrows from **~14–18% behind at
K=1** to **~6–8% behind at K=32** (929.5/860 ≈ 1.081). This is real, substantial, and cost zero new
Vulkan code — an already-built, never-before-benchmarked-against-llama.cpp mechanism.

**It does not fully close the gap, and Stage 3 (timeline semaphores) is not worth building.** At
K=32, only ~13–17µs of CPU overhead remains — the theoretical best case (K→∞, CPU overhead→0)
would land at hashtrinity's own GPU-active floor, ~900–918µs, still ~4–7% behind llama.cpp's
~860µs. Timeline semaphores could only close that remaining ~13–17µs sliver, not the larger
residual — the new Vulkan feature work scoped in this plan's Stage 3 is not worth its complexity
given how little headroom is actually left in the CPU-overhead term. **The real remaining gap is
now squarely in GPU-active/compute time (~900–918µs vs. llama.cpp's ~860µs total, not yet a fair
compute-to-compute number since llama.cpp's ~860µs still includes its own host overhead) — Stage 2
(real llama.cpp GPU-active-only time via `nsys`) is the correct next step, not Stage 3.**

**Practical takeaway:** `DEC_UNROLL=16` or `32` should be the default/recommended setting for
throughput-oriented batch-1 decode — it is already correct, already built, and already closes most
of the measured gap, for free.

## Plan v3 — Stage 2 conclusion (2026-07-07): the real compute gap is ~3%, not ~2% or ~14%

`nsys profile --stats=true --output=llamabench_smollm2_decode -- llama-bench -m
smollm2135m-Q4_K_M.gguf -p 0 -n 128 -r 5 -ngl 99` (SmolLM2-135M, same model/hardware as every other
number in this document). The default `cuda_gpu_kern_sum` report is MISLEADING for this workload —
it shows only 576 kernel records (e.g. `flash_attn_ext_vec`: 30 instances, matching the model's 30
layers, i.e. ONE decode step's worth) because llama.cpp captures its per-token decode graph once
and replays it via `cudaGraphLaunch` (confirmed: `cuda_api_sum` shows exactly 640 `cudaGraphLaunch`
calls = 128 tokens × 5 reps), and nsys's kernel-summary report under-counts replayed graph nodes.
**The correct source is the raw `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` table** (queried directly via the
exported sqlite: `SELECT COUNT(*), SUM(end-start), AVG(end-start) FROM
CUPTI_ACTIVITY_KIND_GRAPH_TRACE`), which gives the real, complete picture: **640 graph launches,
total GPU execution time 566.857 ms, average 885,714 ns ≈ 885.7µs/token — llama.cpp's real
GPU-active time**, confirmed against 640 = the expected token count, not assumed.

(Cross-check: the same nsys-instrumented invocation self-reports 1035.32 tok/s → 966µs/token wall,
higher than the un-instrumented ~858–862µs — nsys profiling overhead is real and inflates wall-clock
as expected; the GPU-active figure from the raw graph-trace table is comparatively insulated from
that CPU-side instrumentation tax and is the number to trust.)

**Real, fair, compute-to-compute comparison:** llama.cpp GPU-active ≈885.7µs/token vs
hashtrinity's GPU-active ≈900–918µs/token (median ~910, `DEC_UNROLL=32`, three clean runs, Stage 1
above) — **a real gap of ~2.7–3.6%**, not the naively-framed "~2%" (878 vs 859, an unfair
GPU-active-vs-wall-clock comparison) and nowhere near the originally-assumed "~20% behind."

**This is a small, genuine gap — not a large, obviously-worth-chasing inefficiency.** Combined with
Stage 1's ~13–17µs/token residual CPU overhead at `DEC_UNROLL=32`, the two real gaps
(~3% compute + ~2% residual overhead) roughly reconstruct the observed wall-clock gap (~916–931µs
hashtrinity vs ~858–862µs llama.cpp, ~7–8%) — the accounting closes.

**Notable, worth stating plainly:** despite the earlier-found huge gap between hashtrinity's
standalone GEMV kernel (~451 GB/s at 8192×8192) and its own live-decode achieved bandwidth
(~74 GB/s at the real, much smaller model shapes), hashtrinity's real per-token GPU-active time is
now within ~3% of llama.cpp's own hand-tuned, years-matured CUDA kernels at this exact model size —
strongly suggesting llama.cpp's kernels hit a similar small-matvec/occupancy-bound ceiling at this
scale, not that hashtrinity is leaving a large, easy win on the table. A from-scratch,
single-session Vulkan/SPIR-V stack landing within single-digit percent of llama.cpp's compute time
is a real result, not a qualifier to undersell.

**Stage 4 (kernel efficiency) is not clearly warranted by this result** — a ~3% gap does not meet
the plan's own bar ("only if Stage 2 shows a real, MEANINGFUL compute gap"). Chasing it further
would trade real implementation effort for a small, uncertain return, on a stack that is already
close to parity on the metric that matters most (raw compute), with its CPU-overhead lever already
mostly closed by an existing mechanism (`DEC_UNROLL`) at zero cost.

## Plan v4 — Stage 0 baseline matrix (2026-07-08): the number to beat, per model, per length

Measured under light ambient desktop load (~3-7% GPU util from browser/Steam background
processes, not an active game — noted honestly, not a fully idle machine; three-run medians below
should absorb most of that noise). `DEC_UNROLL=32` throughout (the closed CPU-overhead lever).
`--tmax = gen + 1024` per cell.

**SmolLM2-135M, q4 carrier** (`--gate 6`: argmax MATCH, max rel dev 6.15e-1 — passes):

| gen | wall µs/tok (median of 3) | GPU-active µs/tok (median of 3) |
|---|---|---|
| 128 | 969.5 | 957.2 |
| 512 | 977.7 | 967.2 |
| 2048 | 1022.3 | 1009.6 |

`DEC_DISPCOUNT`: 335 dispatches/token (30 layers × 11 + embed 1 + final_rms 1 + lm_head 1 +
argmax 2). Coherence (`DEC_PROMPT`, 40 real SmolLM2-tokenized tokens, 32 generated): readable
continuation of the seed sentence.

**Qwen2.5-0.5B, q8 carrier** (q4 FAILS `--gate 6` — wrong argmax at pos=2 and pos=4, a real
correctness failure on this model, not a quality tradeoff; q8 passes cleanly: argmax MATCH, max
rel dev 7.56e-1):

| gen | wall µs/tok (median of 3) | GPU-active µs/tok (median of 3) |
|---|---|---|
| 128 | 1488.4 | 1475.6 |
| 512 | 1550.0 | 1538.5 |
| 2048 | 1621.4 | 1611.1 |

`DEC_DISPCOUNT`: 269 dispatches/token (24 layers × 11 + embed 1 + final_rms 1 + lm_head 1 +
argmax 2). Coherence (real Qwen-tokenized 40-token prompt, 32 generated, detokenized): *"The sun
is setting, and the sky is a deep shade of orange, with wispy clouds drifting lazily across the
sky. The quick brown fox is running"* — coherent, real English continuation.

**These are the numbers Stage 2+ must beat.** Both models show a real, modest growth with
sequence length (smollm: 957→1010µs GPU-active from gen 128→2048, ~5.4%; qwen: 1476→1611µs,
~9.2%) — attention's growing KV-cache cost, consistent with earlier session findings. This
gen-2048 growth is the signal Stage 3's attention-megakernel gate reads.

## Plan v4 — Stage 2 conclusion (2026-07-08): the chart megakernel loses, real and reproducible

Built and fully verified `mlp_mega_chart_module` (`src/simt_nn.rs:3082`) — the chart-carrying MLP
megakernel Stage 2 called for, correctness-gated all the way through: spirv-val clean at both
model shapes plus a residual variant (`tests/simt_nn.rs:62-64`), CPU-f64 correctness check passing
on the real RTX 5080 (`check_mlp_mega_chart`, `examples/simt_nn_check.rs:452`), and a new
`Kb::emit_quantize_window` helper (`src/simt_nn.rs:1380`, quantize-shared-to-global-at-offset,
needed for the block-granular phase-1b ownership fix the plan specified). All real, all built.

**Isolated A/B (`examples/simt_mlpmega.rs`, live chart chain vs. chart mega, q4 carrier),
independently re-run and confirmed:**

| shape | chart chain (A′) | chart mega (B′) | ratio |
|---|---|---|---|
| smollm H=576 F=1536 | 15.15 µs | 16.79 µs | 0.90× — chain wins |
| qwen H=896 F=4864 | 16.53 µs | 30.84 µs | 0.54× — chain wins, badly |

Both correct against the CPU f64 reference (`|A′−B′|max` ≈ 6e-8, effectively bit-equal). In the
SAME run, the pre-existing f16 arms still show the megakernel winning (1.03× smollm, 1.11× qwen)
— ruling out a harness/measurement bias against megakernels generically; this is specific to the
chart carrier.

**Why: at q4, the chain is already fast enough that the megakernel's own overhead exceeds what it
saves.** q4's weight traffic is already 4× lower than f16 — the whole chart MLP block runs in
~15-17µs, not the f16 chain's ~70-210µs. The megakernel trades ~4 dispatch floors (worth maybe
~5µs at the ~1.3µs/dispatch measured floor) for two real costs that don't shrink with bit-width:
RMSNorm+quantize recomputed redundantly across all `g` workgroups, and a device-scope grid-barrier
spin. At f16's larger per-call time these costs are proportionally small; at q4's much smaller
per-call time they dominate. **The megakernel's value was real at f16 and does not transfer to the
chart regime it needed to win in for the live q4 decode path.**

**Per the plan's own kill-switch, no decode wire-in was attempted** — gates 5-7 (DEC_MEGA flag,
DEC_PRINTTOK byte-diff, live DEC_TSGPU before/after) do not run when the isolated A/B already
shows a loss. This is not a failure of the pass — the enabler work (Stage 1's `dp4a_chart_fold`/
`rmsnorm_wg`/`rmsnorm_quant_wg`, and this stage's `emit_quantize_window`) is real, correct,
reusable infrastructure now in the codebase; the specific megakernel built on top of it, for this
specific carrier regime, is a real, measured negative result, reported as such rather than forced.

**Consequence for Stage 3 (attention chart megakernel):** the identified mechanism (redundant
per-WG reduction + grid-barrier-spin cost exceeding chart-regime savings) is not MLP-specific —
attention megakernels have the same shape (redundant RMSNorm across WGs, a grid barrier). Stage 3
was conditional on "Stage 2's mega infrastructure landed" — it did not land, in the sense that
matters (a live win). Whether to still attempt Stage 3 despite this — since attention's
position-growing cost share (Stage 0's gen-2048 finding) is a different axis than MLP's roughly
flat cost, so the same mechanism might not dominate identically — is an open call, not mechanically
re-attempted on the assumption it will work.

## Subgroup reduction A/B (2026-07-08) — measured negative, tree kept

Hypothesis (SpinorFold.spinorFold_schedule_free): the reduction's 8 level-barriers are schedule
artifacts, not reduction cost — subgroup hardware reduce (core Vulkan 1.1) removes them (8 → 3).
Built: `OpGroupNonUniformFAdd/FMax/IAdd` two-phase (warp reduce → balanced warp-0 combine over
partials, `nsg ≤ sg_size` guard + serial fallback). Verified: spirv-val suite PASS, simt_nn_check
7/7 PASS on metal, gridreduce integer bit-exact 6/6.

Measured (q4 smollm, DEC_UNROLL=32, gen 128, 3-run gpu-active medians):
  tree 938.5 µs/token · subgroup 944.6 µs/token — no win.
Mechanism: the decode kernels are work/bandwidth-bound; barrier stalls overlap memory latency at
occupancy, so sync savings don't convert (same shape as the three megakernel results). Numerics:
the FAdd reorder rides rmsnorm's quantize-to-int8 threshold and cascades through 30 requant
layers — q4 argmax 1/24 teacher-forced flip (0/24 for the tree; f16 dev unchanged, integer paths
bit-exact — reorder, not a wrong sum). Reverted to the tree; Kb subgroup machinery parked
(`#[allow(dead_code)]`) for genuinely sync-bound sites. One real bug found and understood during
the attempt: phase-1 partial stores race the other warps' own-reads without a read-fence barrier.
