//! Distil a gateway's logged routing decisions into an autofold unit, and measure it honestly.
//!
//! Run: `cargo run --release --example gateway_decisions -p autofold -- <train.tsv> <test.tsv>`
//!
//! Each TSV row is `class<TAB>text`: the class the gateway's decision step chose for that request
//! (e.g. 0 = small tier, 1 = large tier, as logged by ai-gateway's decision log), and the request
//! text. The question: can a guard + GBM unit reproduce the decision step on requests it never saw,
//! and how often must it defer (deopt) to the real decision step?
//!
//! Printed, all on the held-out `test.tsv` (never seen by distillation):
//! * distilled unit: fast-path rate, agreement on fast-pathed rows, and end-to-end agreement when a
//!   deopt defers to the real decision step (which agrees with itself by definition);
//! * baseline: the training set's majority class for every test row;
//! * negative control: the same distillation on the training texts with their labels shuffled. A
//!   unit that learned the decision must beat its control; a control that matches the unit means the
//!   unit learned nothing about the decision.

use autofold::{AutoUnit, Decision, DistillConfig, Witness};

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

/// Deterministic Fisher-Yates over a splitmix64 stream: the control is reproducible.
fn shuffled_labels(rows: &[(usize, String)], seed: u64) -> Vec<(usize, String)> {
    let mut labels: Vec<usize> = rows.iter().map(|(c, _)| *c).collect();
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..labels.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        labels.swap(i, j);
    }
    rows.iter().zip(labels).map(|((_, t), c)| (c, t.clone())).collect()
}

struct Score {
    fast: usize,
    fast_agree: usize,
    n: usize,
}

fn evaluate(name: &str, train: &[(usize, String)], test: &[(usize, String)], cfg: &DistillConfig) {
    let witnesses: Vec<Witness> = train.iter().map(|(c, t)| Witness { text: t.clone(), class: *c }).collect();
    let unit = match AutoUnit::distill(&witnesses, cfg) {
        Ok(u) => u,
        Err(e) => {
            println!("{name}: distill REFUSED ({e:?})");
            return;
        }
    };
    let mut s = Score { fast: 0, fast_agree: 0, n: test.len() };
    for (class, text) in test {
        if let Decision::FastPath { class: got, .. } = unit.decide(text) {
            s.fast += 1;
            if got == *class {
                s.fast_agree += 1;
            }
        }
    }
    let deopt = s.n - s.fast;
    println!(
        "{name}: fast_path={}/{} ({:.3}) agree_on_fast_path={}/{} ({:.3}) deopt={} end_to_end_agreement={:.3} internal_holdout_acc={:.3}",
        s.fast,
        s.n,
        s.fast as f64 / s.n.max(1) as f64,
        s.fast_agree,
        s.fast,
        s.fast_agree as f64 / s.fast.max(1) as f64,
        deopt,
        (s.fast_agree + deopt) as f64 / s.n.max(1) as f64,
        unit.holdout_accuracy().unwrap_or(f64::NAN),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (Some(train_path), Some(test_path)) = (args.get(1), args.get(2)) else {
        eprintln!("usage: gateway_decisions <train.tsv> <test.tsv>");
        std::process::exit(2);
    };
    let train = load_tsv(train_path);
    let test = load_tsv(test_path);
    let n_classes = train.iter().chain(test.iter()).map(|(c, _)| c + 1).max().unwrap_or(0);
    let mut counts = vec![0usize; n_classes];
    for (c, _) in &train {
        counts[*c] += 1;
    }
    let majority = counts.iter().enumerate().max_by_key(|(_, n)| **n).map(|(c, _)| c).unwrap_or(0);
    let majority_acc = test.iter().filter(|(c, _)| *c == majority).count() as f64 / test.len().max(1) as f64;
    println!("train={} test={} train_class_counts={counts:?}", train.len(), test.len());
    println!("baseline_majority_class={majority} accuracy_on_test={majority_acc:.3}");

    // Small data: no internal holdout gate (Auto's own documented escape hatch at this scale); the
    // separate test file is the generalization measurement.
    let cfg = DistillConfig { holdout_frac: 0.0, ..Default::default() };
    evaluate("distilled", &train, &test, &cfg);
    for seed in [1u64, 2, 3] {
        evaluate(&format!("control_shuffled_labels_seed{seed}"), &shuffled_labels(&train, seed), &test, &cfg);
    }
}
