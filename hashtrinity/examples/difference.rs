//! What `hashtrinity::Table` gives you that a raw `std::HashMap` does not — totality (absence is the
//! face identity, not `Option`) and fusion (commutative faces partition lawfully). The storage is the
//! substrate's own coordinate array, not a `HashMap`; these are the *semantic* differences.
//!
//!   cargo run --release --example difference

use hashtrinity::{FoldExt, Table};
use std::collections::HashMap;
use std::thread;
use std::time::Instant;

fn main() {
    // 1. TOTALITY — an absent key reads as the face identity (the NB=0 NullCell), never Option.
    let words = ["the", "cat", "sat", "the", "mat", "the"];
    let freq = words.iter().copied().count_by(|w| w);
    println!("1. totality (absent key = the NB=0 identity, no Option to unwrap):");
    println!(
        "   hashtrinity:  freq.count(\"the\") = {}   freq.count(\"dog\") = {}",
        freq.count(&"the"),
        freq.count(&"dog")
    );
    let mut raw: HashMap<&str, i64> = HashMap::new();
    for w in words {
        *raw.entry(w).or_insert(0) += 1;
    }
    println!(
        "   std HashMap:  raw.get(\"dog\")    = {:?}   (must .unwrap_or(0) at every read)",
        raw.get("dog")
    );

    // 2. FUSION — split the work, build partials in parallel, fuse. Lawful because the counter
    //    merge (+) is a commutative monoid; the result is identical to the sequential build
    //    (partition invariance / member_sovereign). std HashMap has no such operation.
    let n: u64 = 8_000_000;
    let gen = |lo: u64, hi: u64| (lo..hi).map(|i| i % 1000);

    let t0 = Instant::now();
    let seq = gen(0, n).count_by(|k| k);
    let seq_ms = t0.elapsed().as_secs_f64() * 1e3;

    let threads: u64 = 8;
    let chunk = n / threads;
    let t1 = Instant::now();
    let partials: Vec<Table<u64, i64>> = thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (lo, hi) = (
                    t * chunk,
                    if t == threads - 1 { n } else { (t + 1) * chunk },
                );
                s.spawn(move || gen(lo, hi).count_by(|k| k))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut par: Table<u64, i64> = Table::new();
    for p in partials {
        par.fuse(p, |a, b| a + b);
    }
    let par_ms = t1.elapsed().as_secs_f64() * 1e3;

    let identical = (0..1000u64).all(|k| par.count(&k) == seq.count(&k));
    println!("\n2. fusion (parallel partition + fuse, lawful because + is a commutative monoid):");
    println!("   sequential count over {n} items : {seq_ms:>6.1} ms");
    println!("   {threads}-thread partials + fuse        : {par_ms:>6.1} ms");
    println!("   identical to sequential          : {identical}");
    println!("   (std HashMap has no `fuse`; you'd hand-roll the merge and hope it's associative)");
}
