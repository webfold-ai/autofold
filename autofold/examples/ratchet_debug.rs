//! Run: `cargo run --release --example ratchet_debug -p autofold`
//!
//! Auto's own H1 flagship shape ("the ratchet curve"): a stream with a hard distribution shift,
//! windowed deopt (oracle-call) counts reported per window — showing the rate settle low, spike
//! at the shift, and recover. No external/private data: three ticket classes, two lexically
//! distinct phrasing sets per class, and a shift at a declared position, matching Auto's own
//! "shifts at positions 50/120/200" benchmark design.

use autofold::contract::Contract;
use autofold::ratchet::{Ratchet, RatchetConfig, StepOutcome};
use autofold::DistillConfig;

const BILLING_A: &[&str] = &[
    "why was I charged twice for order",
    "my invoice is wrong for order",
    "refund request for overcharge on order",
    "billing dispute regarding order",
];
const BUG_A: &[&str] = &[
    "the app crashes when I open order",
    "getting an error page for order",
    "nothing loads on the order page for",
    "a 500 error happens loading order",
];
const FEATURE_A: &[&str] = &[
    "please add CSV export for order",
    "requesting dark mode near order",
    "can you add search filters for order",
    "it would help to add tags to order",
];
const BILLING_B: &[&str] = &[
    "payment processed incorrectly on ticket",
    "double debit needs reversing for ticket",
    "account statement discrepancy for ticket",
    "subscription fee dispute on ticket",
];
const BUG_B: &[&str] = &[
    "console throws a stack trace for ticket",
    "the build fails to load for ticket",
    "session drops unexpectedly on ticket",
    "the widget freezes the page for ticket",
];
const FEATURE_B: &[&str] = &[
    "wishlist idea: bulk actions for ticket",
    "would love keyboard nav support, ticket",
    "suggest adding a timeline view, ticket",
    "roadmap ask: multi-language support, ticket",
];

fn stream(n: usize, shift_at: usize) -> Vec<(String, usize)> {
    (0..n)
        .map(|i| {
            let phase_b = i >= shift_at;
            let (templates, class) = match (i % 3, phase_b) {
                (0, false) => (BILLING_A, 0),
                (1, false) => (BUG_A, 1),
                (_, false) => (FEATURE_A, 2),
                (0, true) => (BILLING_B, 0),
                (1, true) => (BUG_B, 1),
                (_, true) => (FEATURE_B, 2),
            };
            let t = templates[i % templates.len()];
            (format!("{t} {}", 10_000 + i), class)
        })
        .collect()
}

fn main() {
    const SHIFT_AT: usize = 120;
    const WINDOW: usize = 30;
    let cfg = RatchetConfig { distill: DistillConfig::default(), recompile_every: 15, contract: Contract::default() };
    let mut ratchet = Ratchet::new(cfg);
    let items = stream(240, SHIFT_AT);

    println!("=== autofold ratchet — Auto's H1 'ratchet curve', restood ===");
    println!("240-item stream, 3 classes, distribution shift at item {SHIFT_AT}, recompile every 15 new witnesses\n");

    let mut window_deopts = 0usize;
    let mut window_fastpath_correct = 0usize;
    let mut window_fastpath_total = 0usize;
    let mut recompiles_this_window = 0usize;

    for (i, (text, class)) in items.iter().enumerate() {
        let (outcome, recompiled) = ratchet.step(text, |_| *class);
        match outcome {
            StepOutcome::Deopted { .. } => window_deopts += 1,
            StepOutcome::FastPath { class: predicted, .. } => {
                window_fastpath_total += 1;
                if predicted == *class {
                    window_fastpath_correct += 1;
                }
            }
        }
        if recompiled {
            recompiles_this_window += 1;
        }
        if (i + 1) % WINDOW == 0 {
            let shift_marker = if i + 1 == SHIFT_AT { " <- SHIFT" } else { "" };
            let win_start = i + 1 - WINDOW;
            let win_end = i + 1;
            println!(
                "window [{win_start:4}..{win_end:4}): deopts {window_deopts:2}/{WINDOW}, fastpath {window_fastpath_correct:2}/{window_fastpath_total:2} correct, recompiles {recompiles_this_window}{shift_marker}"
            );
            window_deopts = 0;
            window_fastpath_correct = 0;
            window_fastpath_total = 0;
            recompiles_this_window = 0;
        }
    }
    let _ = window_deopts;
    println!("\ntotal witnesses recorded (oracle calls): {}", ratchet.witness_count());
    println!("total recompiles: {}", ratchet.recompile_count());
}
