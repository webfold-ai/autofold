//! FSST (Fast Static Symbol Table) vs hashtrinity's context-mixing coder on a string column.
//! The string game (FSST/onpair). Ratio only (bytes); FSST also gives per-string random access, cm
//! gives a stronger global model — different tradeoffs, both reported honestly.
//! Run: cargo run --release --example fsst_strings --features codec,compress

use hashtrinity::codec::{compress, decompress};
use std::time::Instant;

fn main() {
    let n = 100_000;
    // A realistic short-string column with heavy shared substrings — FSST's home turf (URLs).
    let rows: Vec<String> = (0..n)
        .map(|i| format!("https://shop.example.com/product/{}/reviews?page={}", i % 5000, i % 20))
        .collect();
    let mut blob = Vec::new();
    for s in &rows {
        blob.extend_from_slice(s.as_bytes());
        blob.push(b'\n');
    }
    let raw = blob.len();
    println!("string column: {n} rows, {raw} raw bytes\n");

    // hashtrinity context-mixing coder
    let t = Instant::now();
    let ht = compress(&blob);
    let ht_enc = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let back = decompress(&ht);
    let ht_dec = t.elapsed().as_secs_f64();
    assert_eq!(back, blob, "cm round-trip");
    println!(
        "hashtrinity cm : {:>9} B  {:>6.1}x  enc {:>6.0} MB/s  dec {:>6.0} MB/s",
        ht.len(),
        raw as f64 / ht.len() as f64,
        (raw as f64 / 1e6) / ht_enc,
        (raw as f64 / 1e6) / ht_dec
    );

    // FSST
    let samples: Vec<&[u8]> = rows.iter().map(|s| s.as_bytes()).collect();
    let t = Instant::now();
    let compressor = fsst::Compressor::train(&samples);
    let mut fsst_total = 0usize;
    for s in &samples {
        fsst_total += compressor.compress(s).len();
    }
    let fsst_enc = t.elapsed().as_secs_f64();
    println!(
        "FSST           : {:>9} B  {:>6.1}x  enc {:>6.0} MB/s  (per-string random access)",
        fsst_total,
        raw as f64 / fsst_total as f64,
        (raw as f64 / 1e6) / fsst_enc
    );
}
