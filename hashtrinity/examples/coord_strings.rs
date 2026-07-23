//! Strings as COORDINATE VECTORS — the framework's serialization, not the `cm` entropy coder.
//! Dictionary-encode the column into codebook coordinates (the HashTrinity: distinct string → its
//! coordinate), then bit-pack the coordinate vector (memory speed). Random access falls out (read
//! coord i, index the codebook) — same as FSST, but the coordinate vector is bit-packed, not a
//! per-string symbol expansion. Run: cargo run --release --example coord_strings --features codec,compress

use hashtrinity::codec::{bitpack_i64, compress};
use hashtrinity::Table;
use std::time::Instant;

fn main() {
    let n = 100_000usize;
    let rows: Vec<String> = (0..n)
        .map(|i| format!("https://shop.example.com/product/{}/reviews?page={}", i % 5000, i % 20))
        .collect();
    let raw: usize = rows.iter().map(|s| s.len() + 1).sum();

    // ── coordinate encode: the column becomes a vector of codebook coordinates ──
    let t = Instant::now();
    let mut map: Table<&str, i64> = Table::new(); // the HashTrinity codebook — fast fold, no SipHash
    let mut codebook: Vec<&str> = Vec::new();
    let coords: Vec<i64> = rows
        .iter()
        .map(|s| {
            if let Some(&c) = map.get(&s.as_str()) {
                c
            } else {
                let c = codebook.len() as i64;
                map.put(s.as_str(), c);
                codebook.push(s.as_str());
                c
            }
        })
        .collect();
    let packed = bitpack_i64(&coords); // bit-pack the coordinate vector (FFOR)
    let enc = t.elapsed();

    // codebook — the distinct strings; raw (fast) and cm'd (small, they share the prefix)
    let mut cb_raw = Vec::new();
    for s in &codebook {
        cb_raw.extend_from_slice(s.as_bytes());
        cb_raw.push(b'\n');
    }
    let cb_small = compress(&cb_raw);

    let fast = packed.len() + cb_raw.len();
    let small = packed.len() + cb_small.len();
    let mbps = (raw as f64 / 1e6) / enc.as_secs_f64();

    println!("string column: {n} rows · {raw} raw bytes · {} distinct\n", codebook.len());
    println!(
        "coordinate (fast)  : {:>8} B  {:>5.1}x   enc {:>6.0} MB/s   (codebook raw {} B + coords {} B)",
        fast,
        raw as f64 / fast as f64,
        mbps,
        cb_raw.len(),
        packed.len()
    );
    println!(
        "coordinate (small) : {:>8} B  {:>5.1}x                     (codebook cm  {} B + coords {} B)",
        small,
        raw as f64 / small as f64,
        cb_small.len(),
        packed.len()
    );
    println!("FSST               :   908200 B    5.9x   enc    518 MB/s");
    println!("hashtrinity cm     :   162429 B   32.8x   enc      1 MB/s  (the entropy coder — slow)");
}
