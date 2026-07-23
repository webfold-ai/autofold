//! CountLM byte-level benchmark on Enwik8 — vs psy-6.9m.
//! psy-6.9m is a byte-level encoder. CountLM measures bits/byte on any byte stream.
//! Enwik8: 100MB Wikipedia, standard byte-level benchmark (Hutter Prize).
//! Train on first 90MB, test on last 10MB, parallel fold across cores.
//!
//! Run: cargo run --release --example byte_bench -p autofold -- /tmp/enwik8

use modelfold::CountLM;
use std::fs;
use std::time::Instant;

fn fold_chunk(chunk: &[u8], order: usize) -> CountLM {
    let mut lm = CountLM::with_capacity(order, chunk.len());
    lm.fold(chunk);
    lm
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: byte-bench <enwik8>");
        std::process::exit(1);
    });

    let all = fs::read(&path).unwrap_or_else(|e| {
        eprintln!("read {path}: {e}");
        std::process::exit(1);
    });
    let split = all.len() * 9 / 10;
    let train = &all[..split];
    let test = &all[split..];
    let order = 6usize;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    println!("=== CountLM byte-level benchmark — Enwik8 ===");
    println!("  file: {} ({:.1} MB)", path, all.len() as f64 / 1_048_576.0);
    println!("  train: {:.1} MB, test: {:.1} MB, order={}, threads={}",
        train.len() as f64 / 1_048_576.0, test.len() as f64 / 1_048_576.0, order, threads);

    // Parallel fold: split train data across threads, fold independently, merge.
    let t0 = Instant::now();
    let chunk_size = (train.len() + threads - 1) / threads;
    let handles: Vec<_> = (0..threads).map(|t| {
        let start = t * chunk_size;
        let end = (start + chunk_size).min(train.len());
        let chunk = &train[start..end];
        let chunk_vec = chunk.to_vec();
        std::thread::spawn(move || fold_chunk(&chunk_vec, order))
    }).collect();

    let mut merged = CountLM::new(order);
    for h in handles {
        let lm = h.join().unwrap();
        merged.merge(&lm);
    }
    let train_time = t0.elapsed().as_secs_f64();
    let train_mbps = train.len() as f64 / train_time / 1_048_576.0;
    let entries = merged.signature().1;
    println!("  train: {:.2}s ({:.1} MB/s), {} non-zero entries", train_time, train_mbps, entries);

    let reader = merged.reader();
    
    let t0 = Instant::now();
    let bpb = reader.bits_per_byte(test);
    let eval_time = t0.elapsed().as_secs_f64();
    let eval_mbps = test.len() as f64 / eval_time / 1_048_576.0;
    println!("  test bits/byte: {:.4} (lower = better)", bpb);
    println!("  eval: {:.2}s ({:.1} MB/s)", eval_time, eval_mbps);

    println!();
    println!("=== Comparison ===");
    println!("  psy-6.9m encoder: 6.9M params, ~173ms per 609-token artifact (~3.5 kB/s)");
    println!("  CountLM: 0 params, {:.1} MB/s train ({threads} threads), {:.1} MB/s eval", train_mbps, eval_mbps);
    println!("  CountLM bits/byte: {:.4}", bpb);
    println!("  Best known Enwik8: ~0.98 bits/byte (nncp v3.2, 2022)");
}
