//! Run: `cargo run --release --example demo -p autofold -- <train.tsv> <test.tsv>`
//!
//! Real data, not synthetic: `chat_labels.ndjson` — 57,974 real (assistant response, user
//! reaction) pairs from actual sessions on this codebase, heuristically labeled `AGENTS_DRIFT`
//! (class 1 — the user corrected/pushed back, real recorded curses and corrections) vs
//! `AGENTS_ALIGNED` (class 0 — the user's reaction was positive). The task: given an assistant
//! response's text, predict whether it's about to trigger a drift correction — BEFORE the user
//! has to say anything. `chat_export.py`/`chat_label.py` in `~/projects/` built the label; this
//! file never touches that pipeline, only its TSV output (one `class<TAB>text` row per line).
//!
//! This is Auto's own `trace.md` idea exactly: a real recorded human reaction is the ground-truth
//! signal, not a synthetic example — restood on real project data instead of a toy. Binary here
//! (2 classes) because that's what this dataset names; `autofold` itself is no longer binary-only
//! (see the crate's own `three_class_ticket_routing_works` test for Auto's own 3-class shape).

use autofold::{AutoUnit, Decision, DistillConfig, Witness};
use std::time::Instant;

fn load_tsv(path: &str) -> Vec<(usize, String)> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
        .lines()
        .filter_map(|line| {
            let (class, text) = line.split_once('\t')?;
            Some((class.trim().parse().ok()?, text.to_string()))
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (Some(train_path), Some(test_path)) = (args.get(1).cloned(), args.get(2).cloned()) else {
        eprintln!("usage: demo <witnesses_train.tsv> <witnesses_test.tsv>");
        std::process::exit(2);
    };

    println!("=== autofold on REAL data: predicting AGENTS_DRIFT from assistant response text ===\n");

    let train = load_tsv(&train_path);
    let test = load_tsv(&test_path);
    println!("{} train witnesses, {} held-out test examples (real, from chat_labels.ndjson)\n", train.len(), test.len());

    let witnesses: Vec<Witness> =
        train.iter().map(|(class, text)| Witness { text: text.clone(), class: *class }).collect();

    // holdout_frac 0.2 / min_holdout_accuracy 0.55 — Auto's own M1 discipline: refuse to produce
    // a unit rather than silently ship one that can't clear a stated floor. 0.55 is deliberately
    // modest (better than a coin flip on a roughly-balanced 2-class task) — this demo is showing
    // the gate exists and reports its number, not tuning it for a specific pass/fail outcome.
    let cfg = DistillConfig { holdout_frac: 0.2, min_holdout_accuracy: 0.55, ..Default::default() };
    let t0 = Instant::now();
    let unit = match AutoUnit::distill(&witnesses, &cfg) {
        Ok(u) => u,
        Err(e) => {
            println!("distill REFUSED: {e:?} — not shipping a unit that can't clear the declared floor.");
            return;
        }
    };
    let distill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Distilled: {} witnesses, guard threshold {:.4}, holdout-gate accuracy {:.1}% (floor {:.1}%). ({:.1} ms)\n",
        unit.guard().witness_count(),
        unit.guard().threshold(),
        unit.holdout_accuracy().unwrap_or(0.0) * 100.0,
        cfg.min_holdout_accuracy * 100.0,
        distill_ms
    );

    // Differential parity (Auto's H3 metric): replay the WITNESSED set itself through the
    // distilled unit — does it reproduce the recorded label on the inputs it was built from?
    // This is a different, easier question than held-out generalization below; Auto's own
    // reporting keeps the two separate (never conflates parity-on-witnessed with holdout
    // accuracy), so this does too.
    let mut witnessed_admitted = 0usize;
    let mut witnessed_correct = 0usize;
    for (true_class, text) in &train {
        match unit.decide(text) {
            Decision::FastPath { class, .. } => {
                witnessed_admitted += 1;
                if class == *true_class {
                    witnessed_correct += 1;
                }
            }
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide never returns Score or Noul"),
            Decision::Deopt => {}
        }
    }
    println!("--- differential parity on the WITNESSED set itself ({} examples, Auto's H3 metric) ---", train.len());
    println!(
        "admitted {witnessed_admitted}/{} ({:.1}%), correct {witnessed_correct}/{witnessed_admitted} ({:.1}% parity)\n",
        train.len(),
        100.0 * witnessed_admitted as f64 / train.len() as f64,
        if witnessed_admitted > 0 { 100.0 * witnessed_correct as f64 / witnessed_admitted as f64 } else { 0.0 }
    );

    let mut admitted = 0usize;
    let mut admitted_correct = 0usize;
    let mut deopted = 0usize;
    let mut total_us = 0.0f64;

    for (true_class, text) in &test {
        let t0 = Instant::now();
        let decision = unit.decide(text);
        total_us += t0.elapsed().as_secs_f64() * 1_000_000.0;
        match decision {
            Decision::FastPath { class, .. } => {
                admitted += 1;
                if class == *true_class {
                    admitted_correct += 1;
                }
            }
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide never returns Score or Noul"),
            Decision::Deopt => deopted += 1,
        }
    }

    println!("--- held-out results ({} examples, never seen during distillation) ---", test.len());
    println!(
        "admitted (fast-pathed): {admitted}/{} ({:.1}%)",
        test.len(),
        100.0 * admitted as f64 / test.len() as f64
    );
    println!(
        "  of those, GBM correct: {admitted_correct}/{admitted} ({:.1}% accuracy on admitted)",
        if admitted > 0 { 100.0 * admitted_correct as f64 / admitted as f64 } else { 0.0 }
    );
    println!("deopted (guard tripped, would fall back to a real LLM call): {deopted}/{}", test.len());
    println!("average decision latency: {:.2}us (no LLM call needed for the admitted ones)\n", total_us / test.len() as f64);

    println!("--- five example predictions (class 1 = AGENTS_DRIFT, class 0 = AGENTS_ALIGNED) ---");
    for (true_class, text) in test.iter().take(5) {
        let decision = unit.decide(text);
        let preview: String = text.chars().take(80).collect();
        let outcome = match decision {
            Decision::FastPath { class, proba } => {
                format!("FastPath predicted_class={class} (p={proba:.3}) true_class={true_class}")
            }
            Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide never returns Score or Noul"),
            Decision::Deopt => format!("Deopt (true_class={true_class})"),
        };
        println!("  \"{preview}...\"\n    -> {outcome}");
    }
}
