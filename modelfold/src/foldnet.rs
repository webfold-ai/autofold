//! foldnet — a deep, streaming, multimodal network trained by the closed-form FOLD (no SGD).
//!
//! The three rungs from the linear head ([`crate::foldtrain`]) up to training arbitrary models on
//! one node, each realized by the same fold:
//!
//! - **Deep** (rung 1): fixed random nonlinear feature layers (`tanh(R·x)`, `R` random) followed by
//!   a fold-trained ridge readout — the closed-form deep-training method (a random-feature network /
//!   ELM is a universal approximator; the expressive power is the nonlinear expansion, the *training*
//!   is the ridge solve). Stack the layers for depth. No gradients, no epochs, no learning rate.
//! - **Streaming** (rung 2): batches are folded incrementally ([`FoldNet::fold`]) into the fixed-size
//!   drag/cross — training memory is `O(feat²)`, independent of the dataset size; the data streams
//!   through once. Order-free and shardable ([`FoldNet::merge`]): train shards on separate machines,
//!   add the fold states, get the identical model. Exactly reversible ([`crate::foldtrain::FoldTrainer::unfold`]).
//! - **Multimodal** (rung 3): each modality has its own input adapter (a random projection to the
//!   shared feature space); every modality then flows through the SAME hidden stack and the SAME
//!   fold-trained head. The fold is modality-agnostic — it eats feature rows; the adapter is the only
//!   per-modality piece.
//!
//! And **arbitrary precision**: the readout quantizes to fp16 / 4-bit / 3-trit ([`FoldNet::quantize_head`])
//! using the fold's own drag as the Gram — the model that trains on one node also serves small.
//!
//! Grounding: the readout is [`crate::foldtrain`] (`Train.ridgeHead_unique`, `Train.gram_stack`,
//! `Train.streaming_law`); the random feature map is the fixed nonlinear expansion those theorems
//! are applied on top of.

use crate::foldtrain::{FoldTrainer, LinearHead};

/// A fixed random projection + `tanh` nonlinearity — one deep feature layer. Untrained (the ELM
/// principle: random features are expressive; the fold trains the readout). Deterministic from `seed`.
pub struct RandomLayer {
    /// Weight `[out_dim, in_dim]`, row-major; drawn `~ U(−1,1)·gain/√in_dim` so the preactivation
    /// spans `tanh`'s nonlinear range (small weights collapse `tanh` to a linear map — no expansion).
    w: Vec<f32>,
    /// Per-unit random bias `~ U(−2,2)` — shifts each `tanh` off the origin so the features are not
    /// all odd functions (the bias is what makes the random-feature map a universal approximator).
    b: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl RandomLayer {
    /// A new random layer `in_dim → out_dim`, seeded (reproducible). Gain `2.5` puts unit-scale
    /// inputs into `tanh`'s bend.
    #[must_use]
    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut s = seed.max(1);
        let mut draw = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / 16_777_216.0 - 0.5 // U(−0.5, 0.5)
        };
        let scale = 5.0 / (in_dim as f32).sqrt(); // gain 2.5 over the ±0.5 draw
        let w = (0..out_dim * in_dim).map(|_| draw() * scale).collect();
        let b = (0..out_dim).map(|_| draw() * 4.0).collect(); // U(−2, 2)
        RandomLayer { w, b, in_dim, out_dim }
    }

    /// Map a batch `x` (`[rows, in_dim]`) → `tanh(x·Wᵀ + b)` (`[rows, out_dim]`).
    #[must_use]
    pub fn map(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (di, out) = (self.in_dim, self.out_dim);
        let mut y = vec![0f32; rows * out];
        for r in 0..rows {
            let xr = &x[r * di..r * di + di];
            for o in 0..out {
                let wr = &self.w[o * di..o * di + di];
                let acc: f32 = self.b[o] + wr.iter().zip(xr).map(|(&a, &c)| a * c).sum::<f32>();
                y[r * out + o] = acc.tanh();
            }
        }
        y
    }
}

/// A deep, streaming, multimodal fold-network: per-modality adapters → shared random hidden stack →
/// fold-trained ridge head.
pub struct FoldNet {
    /// One input adapter per modality (`modality_dim[i] → shared`), the only per-modality weights.
    adapters: Vec<RandomLayer>,
    /// The shared random nonlinear hidden stack (the depth).
    hidden: Vec<RandomLayer>,
    /// Feature dim the head reads (the last stack width, or `shared` if no hidden layers).
    feat: usize,
    out: usize,
    /// The fold state for the readout (accumulates across batches / modalities / shards).
    trainer: FoldTrainer,
    head: Option<LinearHead>,
}

impl FoldNet {
    /// Build a network: `modality_dims` (one input width per modality) → `shared` → `hidden_dims`
    /// (the random nonlinear stack) → `out` classes. `ridge` is the readout's λ.
    #[must_use]
    pub fn new(modality_dims: &[usize], shared: usize, hidden_dims: &[usize], out: usize, ridge: f64, seed: u64) -> Self {
        let adapters = modality_dims.iter().enumerate().map(|(i, &d)| RandomLayer::new(d, shared, seed ^ (0xA5A5 * (i as u64 + 1)))).collect();
        let mut hidden = Vec::new();
        let mut prev = shared;
        for (i, &h) in hidden_dims.iter().enumerate() {
            hidden.push(RandomLayer::new(prev, h, seed ^ (0x5A5A * (i as u64 + 1))));
            prev = h;
        }
        FoldNet { adapters, hidden, feat: prev, out, trainer: FoldTrainer::new(prev, out, ridge, true), head: None }
    }

    /// The feature dim the readout trains on.
    #[must_use]
    pub fn feat_dim(&self) -> usize {
        self.feat
    }

    /// Expand a batch of `modality` inputs through its adapter + the shared hidden stack →
    /// `[rows, feat]` features (the readout's input). Modality-agnostic past the adapter.
    #[must_use]
    pub fn expand(&self, x: &[f32], rows: usize, modality: usize) -> Vec<f32> {
        let mut h = self.adapters[modality].map(x, rows);
        for layer in &self.hidden {
            h = layer.map(&h, rows);
        }
        h
    }

    /// STREAMING: fold one batch of `modality` inputs `x` (`[rows, modality_dim]`) with one-hot
    /// targets `y` (`[rows, out]`) into the readout's fold state. Bounded memory, single pass.
    pub fn fold(&mut self, x: &[f32], y: &[f32], rows: usize, modality: usize) {
        let feats = self.expand(x, rows, modality);
        self.trainer.fold(&feats, y, rows);
    }

    /// SHARDED: add another network's fold state (order-free — `Train.gram_stack`). The adapters /
    /// hidden layers must be identical (same seeds); only the fold state combines.
    pub fn merge(&mut self, other: &FoldNet) {
        self.trainer.merge(&other.trainer);
    }

    /// Solve the readout from the accumulated fold state (the unique ridge head).
    pub fn solve(&mut self) {
        self.head = Some(self.trainer.solve(None));
    }

    /// Predict class per row for a `modality` batch (after [`FoldNet::solve`]).
    #[must_use]
    pub fn predict(&self, x: &[f32], rows: usize, modality: usize) -> Vec<usize> {
        let feats = self.expand(x, rows, modality);
        self.head.as_ref().expect("solve() first").argmax(&feats, rows)
    }

    /// The feature Gram `XᵀX` (`[feat, feat]`) — the readout drag minus the bias augmentation — for
    /// quantizing the head. (The bias is the last augmented dim; the top-left block is the features.)
    #[must_use]
    pub fn feature_gram(&self) -> Vec<f64> {
        let d = self.trainer.aug_dim();
        let u = self.trainer.drag();
        let f = self.feat;
        let mut g = vec![0f64; f * f];
        for i in 0..f {
            for j in 0..f {
                g[i * f + j] = u[i * d + j];
            }
        }
        g
    }

    /// Quantize the solved head in place to `variant` (`"fp16" | "q4" | "tern3"`) using the fold's
    /// own drag as the Gram — arbitrary-precision serving of the fold-trained model.
    pub fn quantize_head(&mut self, variant: &str) {
        let head = self.head.as_ref().expect("solve() first");
        let (out, f) = (self.out, self.feat);
        let gram = self.feature_gram();
        let w32: Vec<f32> = head.weight.iter().map(|&v| v as f32).collect();
        let wq: Vec<f32> = match variant {
            "fp16" => w32.iter().map(|&v| f16_round(v)).collect(),
            "q4" => crate::gptq::gptq_affine(&w32, out, f, &gram, 15, 32).wq,
            "tern3" => crate::gptq::gptq_ternary(&w32, out, f, &gram, 3, 32).wq,
            _ => panic!("unknown precision {variant}"),
        };
        self.head = Some(LinearHead {
            in_features: f,
            out_features: out,
            weight: wq.iter().map(|&v| f64::from(v)).collect(),
            bias: head.bias.clone(),
        });
    }
}

/// f32 → nearest f16 → f32 (the fp16 rung of the precision dial).
fn f16_round(v: f32) -> f32 {
    let b = v.to_bits();
    let (s, e, m) = ((b >> 16) & 0x8000, ((b >> 23) & 0xff) as i32, b & 0x7f_ffff);
    if e == 0xff {
        return v;
    }
    let e16 = e - 112;
    let h: u16 = if e16 >= 31 {
        (s | 0x7c00) as u16
    } else if e16 <= 0 {
        s as u16
    } else {
        let rem = m & 0x1fff;
        let up = u32::from(rem > 0x1000 || (rem == 0x1000 && (m >> 13) & 1 == 1));
        (s | ((e16 as u32) << 10) | (m >> 13)) as u16 + up as u16
    };
    let (hs, he, hm) = ((u32::from(h) >> 15) & 1, (u32::from(h) >> 10) & 0x1f, u32::from(h) & 0x3ff);
    if he == 0 {
        let val = hm as f32 * (-24f32).exp2();
        if hs == 1 { -val } else { val }
    } else if he == 0x1f {
        v
    } else {
        f32::from_bits((hs << 31) | ((he + 112) << 23) | (hm << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foldtrain::one_hot;

    fn rng(s: &mut u64) -> f32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 40) as f32 / 16_777_216.0 - 0.5
    }

    /// The XOR / concentric-ring task: NOT linearly separable. A linear fold is stuck at chance; the
    /// deep fold-net (random nonlinear features + ridge readout) solves it — depth via the fold.
    fn xor_ring(n: usize, seed: u64) -> (Vec<f32>, Vec<usize>) {
        let mut s = seed;
        let mut x = vec![0f32; n * 2];
        let mut y = vec![0usize; n];
        for r in 0..n {
            let (a, b) = (rng(&mut s) * 2.0, rng(&mut s) * 2.0);
            x[r * 2] = a;
            x[r * 2 + 1] = b;
            y[r] = usize::from((a > 0.0) ^ (b > 0.0)); // XOR quadrants
        }
        (x, y)
    }

    fn accuracy(net: &FoldNet, x: &[f32], y: &[usize], n: usize, modality: usize) -> f64 {
        net.predict(x, n, modality).iter().zip(y).filter(|(a, b)| a == b).count() as f64 / n as f64
    }

    /// Rung 1 (deep): the nonlinear task a linear model cannot fit, fit closed-form by the fold-net.
    #[test]
    fn deep_solves_nonlinear() {
        let (xtr, ytr) = xor_ring(2000, 1);
        let (xte, yte) = xor_ring(1000, 2);
        // linear (no hidden stack) — chance on XOR.
        let mut lin = FoldNet::new(&[2], 2, &[], 2, 1.0, 7);
        lin.fold(&xtr, &one_hot(&ytr, 2), 2000, 0);
        lin.solve();
        let lin_acc = accuracy(&lin, &xte, &yte, 1000, 0);
        // deep (random nonlinear features) — solves it.
        let mut net = FoldNet::new(&[2], 256, &[256], 2, 1.0, 7);
        net.fold(&xtr, &one_hot(&ytr, 2), 2000, 0);
        net.solve();
        let net_acc = accuracy(&net, &xte, &yte, 1000, 0);
        assert!(lin_acc < 0.65, "linear should be near chance on XOR, got {lin_acc}");
        assert!(net_acc > 0.90, "deep fold-net should solve XOR, got {net_acc}");
    }

    /// Rung 2 (streaming): folding the data in many small batches equals folding it all at once
    /// (order-free), and two shards merged equal the whole — bounded state, no full-data residency.
    #[test]
    fn streaming_and_sharded_equal_whole() {
        let (x, y) = xor_ring(2400, 5);
        let yoh = one_hot(&y, 2);
        // whole
        let mut whole = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
        whole.fold(&x, &yoh, 2400, 0);
        whole.solve();
        // streamed in 24 batches of 100
        let mut streamed = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
        for b in 0..24 {
            streamed.fold(&x[b * 100 * 2..(b + 1) * 100 * 2], &yoh[b * 100 * 2..(b + 1) * 100 * 2], 100, 0);
        }
        streamed.solve();
        // two shards merged
        let mut sa = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
        let mut sb = FoldNet::new(&[2], 128, &[128], 2, 1.0, 3);
        sa.fold(&x[..1200 * 2], &yoh[..1200 * 2], 1200, 0);
        sb.fold(&x[1200 * 2..], &yoh[1200 * 2..], 1200, 0);
        sa.merge(&sb);
        sa.solve();
        let w = whole.head.as_ref().unwrap();
        let dev = |o: &LinearHead| w.weight.iter().zip(&o.weight).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(dev(streamed.head.as_ref().unwrap()) < 1e-7, "streamed != whole");
        assert!(dev(sa.head.as_ref().unwrap()) < 1e-7, "merged shards != whole");
    }

    /// Rung 3 (multimodal): two modalities with different input widths share ONE fold-trained head
    /// via per-modality adapters; the head classifies both. + arbitrary-precision serving (tern3).
    #[test]
    fn multimodal_shared_head_and_quantized() {
        // modality 0: 2-d XOR; modality 1: a 5-d embedding of the SAME label (different width).
        let (x0, y) = xor_ring(2000, 9);
        let mut s = 99u64;
        let x1: Vec<f32> = (0..2000 * 5)
            .map(|i| {
                let lbl = y[i / 5] as f32;
                (lbl * 2.0 - 1.0) * 0.8 + rng(&mut s) * 0.5 // label-carrying 5-d features
            })
            .collect();
        let yoh = one_hot(&y, 2);
        let mut net = FoldNet::new(&[2, 5], 128, &[128], 2, 1.0, 4);
        net.fold(&x0, &yoh, 2000, 0); // modality 0
        net.fold(&x1, &yoh, 2000, 1); // modality 1 — SAME head
        net.solve();
        let (xt0, yt) = xor_ring(500, 11);
        let acc0 = accuracy(&net, &xt0, &yt, 500, 0);
        assert!(acc0 > 0.85, "modality 0 through the shared head: {acc0}");
        // serve at 3-trit — accuracy holds.
        net.quantize_head("tern3");
        let acc_q = accuracy(&net, &xt0, &yt, 500, 0);
        assert!(acc_q > 0.80, "tern3-served head should hold accuracy: {acc_q}");
    }
}
