//! The metric the Web/Seed is built for: **decode-free random access** (storage = execution). The
//! seed stores the generative form; `get_at(seed, i)` reads element `i` at O(1) by evaluating the
//! closed form — NO decompression. A block codec (pcodec) must decompress to reach any element. So on
//! a sparse/random-access workload — a `WHERE`/point-lookup, not a full scan — the seed reads in place
//! while the block codec pays a whole-column decompress first.
//! Run: cargo run --release --example random_access --features codec

use hashtrinity::codec::{encode_i64, get_at};
use std::time::Instant;

fn main() {
    let n = 1_000_000usize;
    let ids: Vec<i64> = (0..n as i64).collect(); // an id/key column (exact recurrence)
    let seed = encode_i64(&ids);
    let pc = pco::standalone::simpler_compress(&ids, pco::DEFAULT_COMPRESSION_LEVEL).unwrap();

    println!("id column: {n} rows · seed {} B resident · pcodec {} B (+ 8 MB once materialised to query)\n", seed.len(), pc.len());
    println!("{:>10}   {:>12}   {:>12}   {:>8}", "lookups", "seed µs", "pcodec µs", "seed ×");

    for &k in &[100usize, 1_000, 10_000, 100_000, 1_000_000] {
        let idxs: Vec<usize> = (0..k).map(|i| i.wrapping_mul(2_654_435_761) % n).collect();

        // hashtrinity: O(1) closed-form read on the 7-byte seed — no decompress, storage = execution.
        let t = Instant::now();
        let mut a = 0i64;
        for &i in &idxs {
            a = a.wrapping_add(get_at(&seed, i).expect("exact-recurrence column ⇒ O(1) get_at"));
        }
        let ht = t.elapsed();

        // pcodec: no random access — decompress the whole column to reach ANY element, then index.
        let t = Instant::now();
        let col: Vec<i64> = pco::standalone::simple_decompress(&pc).unwrap();
        let mut b = 0i64;
        for &i in &idxs {
            b = b.wrapping_add(col[i]);
        }
        let pco_t = t.elapsed();
        assert_eq!(a, b, "same values read");

        println!(
            "{:>10}   {:>12.1}   {:>12.1}   {:>7.0}×",
            k,
            ht.as_secs_f64() * 1e6,
            pco_t.as_secs_f64() * 1e6,
            pco_t.as_secs_f64() / ht.as_secs_f64()
        );
    }
    println!("\n→ the seed answers every point lookup from {} B resident, O(1), never materialising the column;", seed.len());
    println!("  a block codec pays a whole-column decompress to touch even one value. The gap is the streaming law.");
}
