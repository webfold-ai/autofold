//! Bench: autofold on ticket-triage classification (data supplied locally, never committed).
//! Measures RSS, latency, accuracy, artifact size, and the ratchet recovery.
//!
//! Run: cargo run --release --example bench -p autofold -- <train.tsv> <test.tsv>

use autofold::{AutoUnit, Decision, DistillConfig, Witness};
use std::fs;
use std::process;
use std::time::Instant;

fn load_tsv(path: &str) -> Vec<(usize, String)> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| { eprintln!("read {path}: {e}"); process::exit(1); })
        .lines()
        .filter_map(|l| {
            let (c, t) = l.split_once('\t')?;
            Some((c.trim().parse().ok()?, t.to_string()))
        })
        .collect()
}

fn rss_kb() -> u64 {
    fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            if l.starts_with("VmRSS:") {
                let p: Vec<&str> = l.split_whitespace().collect();
                p.get(1).and_then(|s| s.parse().ok())
            } else { None }
        })
        .next()
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: autofold-bench <train.tsv> <test.tsv>");
        process::exit(1);
    }

    let train = load_tsv(&args[1]);
    let test = load_tsv(&args[2]);

    println!("=== autofold bench ===");
    println!("train: {}, test: {}", train.len(), test.len());

    // Baseline RSS before loading data
    let rss_baseline = rss_kb();

    // Distill with timing
    let witnesses: Vec<Witness> = train.iter().map(|(c, t)| Witness { text: t.clone(), class: *c }).collect();
    // Try multiple configs to find optimal
    let configs = [
        ("default (holdout=0)", DistillConfig { holdout_frac: 0.0, ..Default::default() }),
        ("holdout=0.2/0.6", DistillConfig { holdout_frac: 0.2, min_holdout_accuracy: 0.6, ..Default::default() }),
        ("deeper (depth=6, 200 rounds)", DistillConfig { max_depth: 6, n_rounds: 200, learning_rate: 0.05, ..Default::default() }),
        ("tight guard (alpha=0.01)", DistillConfig { alpha_milli: 10, ..Default::default() }),
    ];

    for (label, cfg) in &configs {
        println!("\n--- Config: {label} ---");
        let t0 = Instant::now();
        let unit = match AutoUnit::distill(&witnesses, cfg) {
            Ok(u) => u,
            Err(e) => { println!("distill REFUSED: {e:?}"); continue; }
        };
        let distill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Artifact size
        let artifact_bytes = unit.to_bytes().len();

        // RSS after distill
        let rss_after = rss_kb();

        // Classification on test set
        let mut admitted = 0usize;
        let mut correct = 0usize;
        let mut deopted = 0usize;
        let mut latencies: Vec<f64> = Vec::with_capacity(test.len());

        for (true_class, text) in &test {
            let t0 = Instant::now();
            let decision = unit.decide(text);
            latencies.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
            match decision {
                Decision::FastPath { class, .. } => {
                    admitted += 1;
                    if class == *true_class { correct += 1; }
                }
                Decision::Score { .. } | Decision::Noul { .. } => unreachable!("decide never returns Score or Noul"),
                Decision::Deopt => { deopted += 1; }
            }
        }

        latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = latencies.len();
        let mean = if n > 0 { latencies.iter().sum::<f64>() / n as f64 } else { 0.0 };
        let p50 = if n > 0 { latencies[n / 2] } else { 0.0 };
        let p95 = if n > 0 { latencies[(n as f64 * 0.95) as usize] } else { 0.0 };
        let min_lat = if n > 0 { latencies[0] } else { 0.0 };
        let max_lat = if n > 0 { latencies[n - 1] } else { 0.0 };
        let accuracy = if admitted > 0 { correct as f64 / admitted as f64 } else { 0.0 };
        let admit_rate = admitted as f64 / test.len() as f64;

        println!("AUTOFOLD_RESULT label={label}");
        println!("  distill_time_ms={distill_ms:.2}");
        println!("  artifact_bytes={artifact_bytes}");
        println!("  rss_baseline_kb={rss_baseline}");
        println!("  rss_after_kb={rss_after}");
        println!("  rss_delta_kb={}", rss_after.saturating_sub(rss_baseline));
        println!("  total={}", test.len());
        println!("  admitted={admitted}  deopted={deopted}  correct={correct}");
        println!("  admit_rate={admit_rate:.4}");
        println!("  accuracy_on_admitted={accuracy:.4}");
        println!("  guard_threshold={:.4}", unit.guard().threshold());
        println!("  guard_witnesses={}", unit.guard().witness_count());
        println!("  n_classes={}", unit.n_classes());
        println!("  decision_latency_us: min={min_lat:.3} mean={mean:.3} p50={p50:.3} p95={p95:.3} max={max_lat:.3}");
    }

    // -------- Ratchet benchmark (synthetic stream with shift) --------
    println!("\n=== Ratchet bench (synthetic 3-class stream with distribution shift) ===");
    use autofold::ratchet::{Ratchet, RatchetConfig};
    use autofold::contract::Contract;

    const BILLING_A: &[&str] = &["charged twice for", "invoice wrong on", "refund request for", "billing error on"];
    const BUG_A: &[&str] = &["app crashes in", "error page on", "broken screen at", "exception thrown in"];
    const FEATURE_A: &[&str] = &["please add support for", "feature request:", "would be nice to have", "missing: add"];
    const BILLING_B: &[&str] = &["payment issue with", "debit problem on", "statement error for", "subscription fail"];
    const BUG_B: &[&str] = &["crash report for", "stack trace in", "session drop on", "widget freeze at"];
    const FEATURE_B: &[&str] = &["suggestion: implement", "idea: new", "roadmap request:", "wishlist item:"];

    let mut stream: Vec<(String, usize)> = Vec::new();
    for i in 0..200 {
        let phase_b = i >= 100;
        let (templates, cls) = match (i % 3, phase_b) {
            (0, false) => (BILLING_A, 0), (1, false) => (BUG_A, 1), (_, false) => (FEATURE_A, 2),
            (0, true) => (BILLING_B, 0), (1, true) => (BUG_B, 1), (_, true) => (FEATURE_B, 2),
        };
        stream.push((format!("{} ticket {}", templates[i % templates.len()], 10000 + i), cls));
    }

    let cfg = RatchetConfig {
        distill: DistillConfig::default(),
        recompile_every: 25,
        contract: Contract::default(),
    };
    let mut ratchet = Ratchet::new(cfg);
    let mut deopt_counts: Vec<usize> = Vec::new();
    let mut window_count = 0usize;
    let mut recompiles = 0usize;

    for (i, (text, cls)) in stream.iter().enumerate() {
        let (outcome, recompiled) = ratchet.step(text, |_| *cls);
        if matches!(outcome, autofold::ratchet::StepOutcome::Deopted { .. }) {
            window_count += 1;
        }
        if recompiled { recompiles += 1; }
        if (i + 1) % 25 == 0 {
            deopt_counts.push(window_count);
            window_count = 0;
        }
    }

    println!("RATCHET_RESULT");
    println!("  total_items={}", stream.len());
    println!("  recompiles={recompiles}");
    println!("  witness_count={}", ratchet.witness_count());
    println!("  has_unit={}", ratchet.has_unit());
    println!("  deopts_per_window={deopt_counts:?} (expect: high then low, spike at shift)");
    println!("  deopt_decay={:.2}x (first_window / last_window)",
        deopt_counts.first().copied().unwrap_or(1) as f64 / deopt_counts.last().copied().unwrap_or(1).max(1) as f64);
}
