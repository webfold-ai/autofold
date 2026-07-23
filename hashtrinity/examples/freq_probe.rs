//! FreqMap vs hashbrown, the NB face, one process per launch — the workload the group probe
//! targets: opaque string keys, out-of-cache scale, hit AND miss streams. The miss stream is the
//! area we were losing (BENCHMARK.md: +58–80% out-of-cache before the group probe); this measures
//! whether the SWAR-winnow + first-empty stop (`GroupProbe.lean`) closes it.
//!
//! Usage:  freq_probe <backend> <n> <reps>   backend ∈ {freq, hashbrown}
//! Launch each backend as its OWN process, several times — the desktop's process-to-process
//! variance for this workload spans ~±10pp, so a single interleaved run is inside the noise, not
//! below it (the correction BENCHMARK.md records). Prints ns/op for hit and miss.

use hashbrown::HashMap as HbMap;
use hashtrinity::FreqMap;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let backend = std::env::args().nth(1).unwrap_or_else(|| "freq".to_owned());
    let n = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4_000_000usize);
    let reps = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(4usize);

    // members and a disjoint absent set, same shape (defeats any length/prefix shortcut).
    let keys: Vec<String> = (0..n)
        .map(|i| format!("key-{i:08}-{}", i.wrapping_mul(2654435761)))
        .collect();
    let miss: Vec<String> = (0..n)
        .map(|i| format!("absent-{i:08}-{}", i.wrapping_mul(0x9E3779B1)))
        .collect();
    let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
    let ms: Vec<&str> = miss.iter().map(String::as_str).collect();

    let (mut hit_ns, mut miss_ns) = (f64::MAX, f64::MAX);

    // build/insert domain: time filling the map from empty (with_capacity, no rehash) — hashbrown's
    // insert vs FreqMap's fold+route insert. min ns/insert over reps.
    if backend == "build" || backend == "hb-build" {
        let mut best = f64::MAX;
        for _ in 0..reps {
            if backend == "build" {
                let t = Instant::now();
                let mut m: FreqMap<&str, i64> = FreqMap::with_capacity(n);
                for &k in &ks {
                    m.insert(&k, 1);
                }
                best = best.min(t.elapsed().as_nanos() as f64 / n as f64);
                black_box(m.get(&ks[0]));
            } else {
                let t = Instant::now();
                let mut m: HbMap<&str, i64> = HbMap::with_capacity(n);
                for &k in &ks {
                    *m.entry(k).or_insert(0) += 1;
                }
                best = best.min(t.elapsed().as_nanos() as f64 / n as f64);
                black_box(m.get(ks[0]));
            }
        }
        println!("{backend:>10}  n={n:>8}  build {best:6.2} ns/op");
        return;
    }

    // hash-only microbench: isolate the key-fold cost (on the probe's critical path) from the
    // memory system. `fold` = the crate's Coord::coord (fold_bytes); `hbhash` = hashbrown's
    // default hasher over the same &str.
    if backend == "hashcost" {
        use hashtrinity::Coord;
        use std::hash::{BuildHasher, Hash};
        let bh = hashbrown::DefaultHashBuilder::default();
        for _ in 0..8 {
            let t = Instant::now();
            let mut s = 0u64;
            for &k in &ks {
                s ^= k.coord();
            }
            black_box(s);
            hit_ns = hit_ns.min(t.elapsed().as_nanos() as f64 / n as f64);

            let t = Instant::now();
            let mut s = 0u64;
            for &k in &ks {
                let mut h = bh.build_hasher();
                k.hash(&mut h);
                s ^= std::hash::Hasher::finish(&h);
            }
            black_box(s);
            miss_ns = miss_ns.min(t.elapsed().as_nanos() as f64 / n as f64);
        }
        println!("  hashcost  n={n:>8}  fold {hit_ns:6.2} ns/key   hbhash {miss_ns:6.2} ns/key");
        return;
    }

    // foldsweep: the fold ALONE, at several key lengths — where `FoldDepth.stacked_fold_forced`
    // predicts a win: the benchmark's own ~20-byte keys are m=3 words, already at the two-sheet
    // floor (unchanged by stacking further); longer keys (≥ 57 bytes = 8 words) reach the tree's
    // capped depth (`MAX_FOLD_DEPTH = 3`, "stack three") and should show the deeper win.
    if backend == "foldsweep" {
        use hashtrinity::Coord;
        for &len in &[8usize, 16, 24, 32, 48, 64, 96, 128, 192, 256] {
            let keys: Vec<String> = (0..n)
                .map(|i| {
                    let mut s = format!("k{i:08}-{}", i.wrapping_mul(2654435761));
                    s.truncate(len.min(s.len()));
                    while s.len() < len {
                        s.push('x');
                    }
                    s
                })
                .collect();
            let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
            let mut best = f64::MAX;
            for _ in 0..10 {
                let t = Instant::now();
                let mut acc = 0u64;
                for &k in &ks {
                    acc ^= k.coord();
                }
                black_box(acc);
                best = best.min(t.elapsed().as_nanos() as f64 / n as f64);
            }
            let words = if len % 8 == 0 { len / 8 } else { len / 8 + 1 };
            println!("  foldsweep  len={len:>4} (m={words:>2} words)  {best:6.3} ns/key");
        }
        return;
    }

    match backend.as_str() {
        "freq" | "trinity" | "freq-dense" => {
            let mut map: FreqMap<&str, i64> = if backend == "freq-dense" {
                FreqMap::stream_with_capacity(n)
            } else {
                FreqMap::with_capacity(n)
            };
            for &k in &ks {
                map.insert(&k, 1);
            }
            for _ in 0..reps {
                let t = Instant::now();
                let mut s = 0i64;
                for &k in &ks {
                    s += map.get(&k).copied().unwrap_or(0);
                }
                black_box(s);
                hit_ns = hit_ns.min(t.elapsed().as_nanos() as f64 / n as f64);

                let t = Instant::now();
                let mut c = 0i64;
                for &k in &ms {
                    c += map.get(&k).is_some() as i64;
                }
                black_box(c);
                miss_ns = miss_ns.min(t.elapsed().as_nanos() as f64 / n as f64);
            }
        }
        "hashbrown" | "hb" => {
            let mut map: HbMap<&str, i64> = HbMap::with_capacity(n);
            for &k in &ks {
                *map.entry(k).or_insert(0) += 1;
            }
            for _ in 0..reps {
                let t = Instant::now();
                let mut s = 0i64;
                for &k in &ks {
                    s += map.get(k).copied().unwrap_or(0);
                }
                black_box(s);
                hit_ns = hit_ns.min(t.elapsed().as_nanos() as f64 / n as f64);

                let t = Instant::now();
                let mut c = 0i64;
                for &k in &ms {
                    c += map.get(k).is_some() as i64;
                }
                black_box(c);
                miss_ns = miss_ns.min(t.elapsed().as_nanos() as f64 / n as f64);
            }
        }
        other => {
            eprintln!("unknown backend {other:?} (freq | hashbrown)");
            return;
        }
    }

    println!("{backend:>10}  n={n:>8}  hit {hit_ns:6.2} ns/op   miss {miss_ns:6.2} ns/op");
}
