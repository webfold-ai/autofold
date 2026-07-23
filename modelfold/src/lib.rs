//! modelfold — the ML primitives of `x = B/U`: **emit · carrier · fold**, standing on `hashtrinity`.
//!
//! Three faces, one Table underneath:
//! - **emit** ([`simt`], [`simt_nn`], [`gpu`]) — a computation lowered to metal. The GPU kernel is a
//!   fold made parallel; the device is the Table's device-side parallel.
//! - **carrier** ([`gptq`], [`seal`]) — weights as the Float3 chart: integer codes + a scale, the one
//!   float-op the final round.
//! - **the fold** ([`foldtrain`], [`ridgefold`], [`foldnet`], [`finetune`], [`countlm`]) — training as
//!   the order-free monoid accumulate (closed-form ridge / count merge): no SGD, exactly unfoldable.
//!
//! These are the reusable substrate; the serving application (`servefold`) composes them. Ported from
//! Sanguine paper 1 (`Train.lean`, `MLPrimitivesBridge.lean`, `Numerics.lean`).

pub mod simt;
pub mod simt_nn;

/// The Table's *learning* face — `CountLM`, a byte LM trained by the count/accumulate merge (exact,
/// order-free, exactly unfoldable), read by Kneser–Ney. The hashmap used as a learner.
pub mod countlm;
pub use countlm::CountLM;

/// Forward-only finetuning — `FoldAdapter`, a domain count-fold that refines a base model's
/// distribution by Kneser–Ney lanes (exact, order-free, exactly unfoldable). Beats LoRA without a
/// gradient (`MLPrimitivesBridge.lean §6b`).
pub mod finetune;
pub use finetune::FoldAdapter;

/// Activation-aware weight quantization — `Seal`, the proven `√τ` chart (`Numerics.lean §N5`) that
/// minimizes the true forward distortion, producing the (code, d, m) chart the GPU gemv consumes.
pub mod seal;

/// GPTQ-ternary — error-feedback quantization of an *existing* model to balanced trits, producing
/// the `(code, d, m)` chart the DP4A carriers consume. The training fold ([`foldtrain`]) turned on
/// quantization: reuses `foldtrain::solve_spd` for `H⁻¹`. Post-hoc 4-bit→3-trit within ~1% of fp16.
pub mod gptq;

/// Closed-form ridge head adapter — `RidgeFold`, the weight-update finetune: accumulate the ridge
/// normal equations over a domain and solve the anchored head in closed form (`Train.lean`), exact
/// unfold. The other finetune mode beside `FoldAdapter`.
pub mod ridgefold;
pub use ridgefold::RidgeFold;

/// Training a linear head as an order-free fold (closed-form ridge solve), not gradient descent.
/// The same monoid-accumulate as the four faces, over the normal equations — order-free, exactly
/// unfoldable, shard-mergeable. Port of Sanguine paper 1's `Train.lean` (`proof/THEOREMS.md`).
pub mod foldtrain;
pub use foldtrain::{fit_logistic, one_hot, CpuBackend, FoldTrainer, GramBackend, LinearHead};

/// Deep, streaming, multimodal training by the fold — random nonlinear feature layers + a
/// fold-trained ridge readout ([`foldnet::FoldNet`]). The three rungs from a linear head up to
/// training arbitrary models on one node: nonlinear depth, streaming/shardable state, per-modality
/// adapters into one shared head. Any layer serves at fp16/4-bit/3-trit.
pub mod foldnet;
pub use foldnet::{FoldNet, RandomLayer};

/// The GPU runtime (device / buffer / pipeline / dispatch) that dispatches the `simt`/`simt_nn`
/// kernel builders — the device-side parallel of the hashtrinity Table. Sovereign dlopen Vulkan FFI.
#[cfg(feature = "gpu")]
pub mod gpu;
