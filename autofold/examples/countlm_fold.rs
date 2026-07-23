//! CountLM consensus classifier — dual-engine: CountLM argmin + GBM vote.
//! CountLM = B/U face (byte domain structure, 87.7% solo)
//! GBM     = B face (trigram patterns, ~37% on open-domain)
//! Consensus: agree → Certain, disagree → Flagged.
//!
//! Run: cargo run --release --example countlm_fold -p autofold -- <train.tsv> <test.tsv>

use autofold::{AutoUnit, Decision, DistillConfig, Witness};
use modelfold::CountLM;
use rayon::prelude::*;
use std::sync::Arc;
use std::fs;
use std::time::Instant;

fn load_tsv(path: &str) -> Vec<(usize, Vec<u8>)> {
    fs::read_to_string(path).unwrap_or_else(|e| { eprintln!("read {path}: {e}"); std::process::exit(1); })
        .lines().filter_map(|l| {
            let (c, t) = l.split_once('\t')?;
            Some((c.trim().parse().ok()?, t.as_bytes().to_vec()))
        }).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 { eprintln!("usage: countlm_fold <train.tsv> <test.tsv>"); std::process::exit(1); }
    let (train, test) = (load_tsv(&args[1]), load_tsv(&args[2]));
    let n_classes = train.iter().map(|(c,_)| *c).max().max(test.iter().map(|(c,_)| *c).max()).unwrap_or(0) + 1;
    let orders = vec![3, 5];
    let threads = rayon::current_num_threads();

    println!("=== CountLM + GBM dual-engine consensus ===");
    println!("  train={} test={} classes={} orders={:?} threads={}",
        train.len(), test.len(), n_classes, orders, threads);

    // ─── CountLM fold ───
    let t0 = Instant::now();
    let shard_size = (train.len() + threads - 1) / threads;
    let class_readers: Vec<Vec<Arc<modelfold::countlm::Reader>>> = orders.par_iter().map(|&order| {
        let shard_lms: Vec<Vec<CountLM>> = (0..threads).into_par_iter().map(|t| {
            let start = t * shard_size;
            let end = (start + shard_size).min(train.len());
            let mut class_lms: Vec<CountLM> = (0..n_classes).map(|_| CountLM::new(order)).collect();
            for (cls, bytes) in &train[start..end] { class_lms[*cls].fold(bytes); }
            class_lms
        }).collect();
        let mut merged: Vec<CountLM> = (0..n_classes).map(|_| CountLM::new(order)).collect();
        for shard in &shard_lms { for c in 0..n_classes { merged[c].merge(&shard[c]); } }
        merged.into_iter().map(|lm| Arc::new(lm.reader())).collect()
    }).collect();
    let clm_time = t0.elapsed().as_secs_f64();
    println!("  CountLM train: {:.3}s", clm_time);

    // ─── GBM train ───
    let t0 = Instant::now();
    let witnesses: Vec<Witness> = train.iter().map(|(c, bytes)| {
        Witness { text: String::from_utf8_lossy(bytes).into_owned(), class: *c }
    }).collect();
    let gbm_cfg = DistillConfig { alpha_milli: 100, n_buckets: 64, max_depth: 6, n_rounds: 300, learning_rate: 0.05, ..Default::default() };
    let auto_unit = AutoUnit::distill(&witnesses, &gbm_cfg).unwrap();
    let gbm_time = t0.elapsed().as_secs_f64();
    println!("  GBM train: {:.3}s", gbm_time);

    // ─── DUAL-ENGINE EVAL ───
    let t0 = Instant::now();
    let mut clm_correct = 0usize;
    let mut gbm_correct = 0usize;
    let mut gbm_total = 0usize;
    let mut certain = 0usize;
    let mut certain_correct = 0usize;
    let mut flagged = 0usize;
    let mut flagged_clm_correct = 0usize;
    let mut deopt = 0usize;

    for (true_class, bytes) in &test {
        // CountLM prediction
        let mut scores = vec![0.0f64; n_classes];
        for readers in &class_readers {
            for c in 0..n_classes { scores[c] += readers[c].bits_per_byte(bytes); }
        }
        let clm_pred = (0..n_classes).min_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
        if clm_pred == *true_class { clm_correct += 1; }

        // GBM prediction  
        let text = String::from_utf8_lossy(bytes);
        match auto_unit.decide(&text) {
            Decision::FastPath { class: gbm_pred, .. } => {
                gbm_total += 1;
                if gbm_pred == *true_class { gbm_correct += 1; }
                if clm_pred == gbm_pred {
                    certain += 1;
                    if clm_pred == *true_class { certain_correct += 1; }
                } else {
                    flagged += 1;
                    if clm_pred == *true_class { flagged_clm_correct += 1; }
                }
            }
            Decision::Deopt => { deopt += 1; }
        }
    }

    let eval_time = t0.elapsed().as_secs_f64();
    let n = test.len();
    let pct = |c: usize, t: usize| -> String {
        if t == 0 { "N/A".into() } else { format!("{:.1}%", 100.0 * c as f64 / t as f64) }
    };

    println!();
    println!("  CountLM alone:        {:.1}% ({}/{})", 100.0 * clm_correct as f64 / n as f64, clm_correct, n);
    println!("  GBM alone (admitted):  {}", pct(gbm_correct, gbm_total));
    println!("  ──────────────────────────");
    println!("  consensus certain:     {} ({}/{})", pct(certain, n), certain, n);
    println!("  certain accuracy:      {} ({}/{})", pct(certain_correct, certain), certain_correct, certain);
    println!("  consensus flagged:     {} ({}/{})", pct(flagged, n), flagged, n);
    println!("  flagged accuracy (CLM):{} ({}/{})", pct(flagged_clm_correct, flagged), flagged_clm_correct, flagged);
    println!("  deopt:                 {} ({}/{})", pct(deopt, n), deopt, n);
    println!("  ──────────────────────────");
    let overall = certain_correct + flagged_clm_correct;
    println!("  overall accuracy:      {:.1}% ({}/{})", 100.0 * overall as f64 / n as f64, overall, n);
    println!("  eval: {:.3}s ({:.0} docs/s)", eval_time, n as f64 / eval_time.max(0.001));
    println!();
    println!("  prior structural: 32.2% | Beam LoRA: 95.0% | psy-6.9m: 86.8% (CVE)");
}
