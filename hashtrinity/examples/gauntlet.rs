//! The gauntlet — the release evidence run. One backend per PROCESS launch (the isolation
//! discipline: this machine's process-to-process variance is ~±10pp, so backends are compared
//! across many interleaved launches, never within one). `scripts/gauntlet.sh` drives the matrix;
//! `scripts/gauntlet-report.py` aggregates into the BENCHMARK.md tables.
//!
//! Steelmen, chosen per face — the strongest thing a competitor's user can actually write:
//!   * point lookup, opaque:   `hashbrown` (its designed sweet spot), and `hbid` = hashbrown
//!     keyed by OUR 64-bit fold through an identity hasher — the exact "keep no key" layout
//!     steelman for `FreqMap` (same 2⁻⁶⁴ semantics, SwissTable body).
//!   * bulk read / reduce:     serial hashbrown loop AND rayon-parallel hashbrown (`par_iter`,
//!     `par_values`) — nobody is compared against a strawman `for` loop.
//!   * keyless dedup:          `bloomfilter` (the classic), hashbrown `HashSet<String>` (owning:
//!     stream semantics force the copy), and `HashSet<u64>` over the fold (keyless steelman).
//!
//! Usage: gauntlet <backend> <n> <reps>
//! Output (machine-parseable):
//!   R <backend> <workload> <n> <rep> <ns_op>              rep 0 = the cold pass
//!   C <backend> <workload> <n> <rep> <cpu_ms> <wall_ms>   CPU vs wall (parallel accounting)
//!   M <backend> <n> <hwm_before_kb> <hwm_after_kb> <analytic_bytes>
//!   D <backend> <n> <distinct>                            dedup verification

use hashbrown::{HashMap as HbMap, HashSet as HbSet};
use hashtrinity::{Coord, CoordMap, FreqMap, Table};
use std::hash::{BuildHasherDefault, Hasher};
use std::hint::black_box;
use std::time::Instant;

// ── measurement plumbing ─────────────────────────────────────────────────────────────────────

/// Peak resident set size (VmHWM) in kB, from /proc/self/status.
fn vmhwm_kb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// Process CPU time (utime+stime, all threads) in ms. Linux CLK_TCK = 100 Hz.
fn cpu_ms() -> u64 {
    let s = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let rest = s.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ut: u64 = f.get(11).and_then(|v| v.parse().ok()).unwrap_or(0);
    let st: u64 = f.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
    (ut + st) * 10
}

/// Deterministic Fisher–Yates permutation of 0..n (LCG; no rand dep).
fn permutation(n: usize, seed: u64) -> Vec<u32> {
    let mut s = seed | 1;
    let mut lcg = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 33
    };
    let mut p: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = (lcg() as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

/// hashbrown with the key AS the hash — SwissTable body, our fold as identity. The layout
/// steelman for FreqMap: identical 2⁻⁶⁴ no-key semantics, hashbrown's probe.
#[derive(Default)]
struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("u64 keys only")
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}
type IdMap = HbMap<u64, i64, BuildHasherDefault<IdHasher>>;

fn keys_and_misses(n: usize) -> (Vec<String>, Vec<String>) {
    let keys = (0..n)
        .map(|i| format!("key-{i:08}-{}", i.wrapping_mul(2654435761)))
        .collect();
    let miss = (0..n)
        .map(|i| format!("absent-{i:08}-{}", i.wrapping_mul(0x9E37_79B1)))
        .collect();
    (keys, miss)
}

fn per_op(t: Instant, n: usize) -> f64 {
    t.elapsed().as_nanos() as f64 / n as f64
}

// ── the matrix ───────────────────────────────────────────────────────────────────────────────

#[allow(clippy::too_many_lines)]
fn main() {
    let backend = std::env::args().nth(1).unwrap_or_else(|| "freq".into());
    let n: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);
    let reps: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    let (keys, miss) = keys_and_misses(n);
    let ks: Vec<&str> = keys.iter().map(String::as_str).collect();
    let ms: Vec<&str> = miss.iter().map(String::as_str).collect();
    let hwm0 = vmhwm_kb();

    // Point lookups, opaque &str: build (rebuild per rep, drop-first), hit stream, miss stream.
    // A macro so each backend keeps its concrete type (no dyn dispatch on the hot path).
    macro_rules! point {
        ($build:expr, $get:expr, $analytic:expr) => {{
            let mut tbl = None;
            for rep in 0..reps {
                drop(tbl.take()); // drop before rebuild: peak RSS holds ONE structure
                let t = Instant::now();
                tbl = Some($build);
                println!("R {backend} build {n} {rep} {:.3}", per_op(t, n));
                black_box(&tbl);
            }
            let tb = tbl.as_ref().unwrap();
            for rep in 0..reps {
                let t = Instant::now();
                let mut s = 0i64;
                for &k in &ks {
                    s += $get(tb, k);
                }
                black_box(s);
                println!("R {backend} hit {n} {rep} {:.3}", per_op(t, n));
            }
            for rep in 0..reps {
                let t = Instant::now();
                let mut s = 0i64;
                for &k in &ms {
                    s += $get(tb, k);
                }
                black_box(s);
                println!("R {backend} miss {n} {rep} {:.3}", per_op(t, n));
            }
            println!("M {backend} {n} {hwm0} {} {}", vmhwm_kb(), $analytic(tb));
        }};
    }

    match backend.as_str() {
        // ── point lookup, opaque strings ──
        "freq" => point!(
            {
                let mut m: FreqMap<&str, i64> = FreqMap::with_capacity(n);
                for &k in &ks {
                    m.insert(&k, 1);
                }
                m
            },
            |m: &FreqMap<&str, i64>, k| m.get(&k).copied().unwrap_or(0),
            |m: &FreqMap<&str, i64>| m.capacity() * 17
        ),
        "hb" => point!(
            {
                let mut m: HbMap<&str, i64> = HbMap::with_capacity(n);
                for &k in &ks {
                    *m.entry(k).or_insert(0) += 1;
                }
                m
            },
            |m: &HbMap<&str, i64>, k| m.get(k).copied().unwrap_or(0),
            |m: &HbMap<&str, i64>| m.capacity() * (16 + 8 + 1)
        ),
        "table" => point!(
            {
                let mut m: Table<&str, i64> = Table::with_capacity(n);
                for &k in &ks {
                    m.add(k, 1);
                }
                m
            },
            |m: &Table<&str, i64>, k| m.get(&k).copied().unwrap_or(0),
            |m: &Table<&str, i64>| m.capacity() * (8 + 16 + 8)
        ),
        "hbid" => point!(
            {
                let mut m: IdMap = IdMap::with_capacity_and_hasher(n, Default::default());
                for &k in &ks {
                    *m.entry(k.coord()).or_insert(0) += 1;
                }
                m
            },
            |m: &IdMap, k: &str| m.get(&k.coord()).copied().unwrap_or(0),
            |m: &IdMap| m.capacity() * (8 + 8 + 1)
        ),

        // ── point lookup, dense u64 coordinate keys (shuffled access order) ──
        "coord" | "hbdense" => {
            let order = permutation(n, 0xF01D);
            let mut cm: Option<CoordMap<u64, i64>> = None;
            let mut hm: Option<HbMap<u64, i64>> = None;
            for rep in 0..reps {
                let t = Instant::now();
                if backend == "coord" {
                    drop(cm.take());
                    let mut m = CoordMap::coordinate_with_capacity(n);
                    for k in 0..n as u64 {
                        m.add(k, 1);
                    }
                    cm = Some(m);
                } else {
                    drop(hm.take());
                    let mut m = HbMap::with_capacity(n);
                    for k in 0..n as u64 {
                        *m.entry(k).or_insert(0) += 1;
                    }
                    hm = Some(m);
                }
                println!("R {backend} build {n} {rep} {:.3}", per_op(t, n));
            }
            for rep in 0..reps {
                let t = Instant::now();
                let mut s = 0i64;
                for &i in &order {
                    s += match backend.as_str() {
                        "coord" => cm.as_ref().unwrap().get(&(i as u64)).copied().unwrap_or(0),
                        _ => hm.as_ref().unwrap().get(&(i as u64)).copied().unwrap_or(0),
                    };
                }
                black_box(s);
                println!("R {backend} hit {n} {rep} {:.3}", per_op(t, n));
            }
            let analytic = match backend.as_str() {
                "coord" => cm.as_ref().unwrap().capacity() * 16,
                _ => hm.as_ref().unwrap().capacity() * 17,
            };
            println!("M {backend} {n} {hwm0} {} {analytic}", vmhwm_kb());
        }

        // ── sweep: read a stream of N present keys (bulk read) ──
        "getall" | "getsum" | "geteach" | "hbloop" | "hbrayon" => {
            let mut tb: Table<&str, i64> = Table::with_capacity(n);
            let mut hb: HbMap<&str, i64> = HbMap::with_capacity(n);
            for &k in &ks {
                tb.add(k, 1);
                *hb.entry(k).or_insert(0) += 1;
            }
            for rep in 0..reps {
                let (c0, t) = (cpu_ms(), Instant::now());
                let s: i64 = match backend.as_str() {
                    "getall" => tb.get_all(&ks).iter().filter_map(|v| v.copied()).sum(),
                    // the fair face of getall: fused parallel keyed map-reduce, no materialization
                    // (matches hbrayon's `par_iter().map(get).sum()` shape).
                    "getsum" => tb.get_reduce(&ks, 0i64, |v| v.copied().unwrap_or(0), |a, b| a + b),
                    "geteach" => {
                        let mut s = 0i64;
                        tb.get_each(&ks, |_, v| s += v.copied().unwrap_or(0));
                        s
                    }
                    "hbloop" => ks.iter().map(|k| hb.get(k).copied().unwrap_or(0)).sum(),
                    _ => {
                        use rayon::prelude::*;
                        ks.par_iter().map(|k| hb.get(k).copied().unwrap_or(0)).sum()
                    }
                };
                black_box(s);
                let wall = t.elapsed().as_millis() as u64;
                println!("R {backend} sweep {n} {rep} {:.3}", per_op(t, n));
                println!("C {backend} sweep {n} {rep} {} {wall}", cpu_ms() - c0);
            }
            println!("M {backend} {n} {hwm0} {} 0", vmhwm_kb());
        }

        // ── encircle: reduce the whole surface (sum + min) ──
        "encircle" | "hbiter" | "hbrayonred" => {
            let mut tb: Table<&str, i64> = Table::with_capacity(n);
            let mut hb: HbMap<&str, i64> = HbMap::with_capacity(n);
            for (i, &k) in ks.iter().enumerate() {
                tb.add(k, i as i64);
                *hb.entry(k).or_insert(0) += i as i64;
            }
            for rep in 0..reps {
                let (c0, t) = (cpu_ms(), Instant::now());
                let s: i64 = match backend.as_str() {
                    "encircle" => tb.encircle(0i64, |v| *v, |a, b| a + b),
                    "hbiter" => hb.values().sum(),
                    _ => {
                        use rayon::prelude::*;
                        hb.par_values().copied().sum()
                    }
                };
                black_box(s);
                let wall = t.elapsed().as_millis() as u64;
                println!("R {backend} reduce {n} {rep} {:.3}", per_op(t, n));
                println!("C {backend} reduce {n} {rep} {} {wall}", cpu_ms() - c0);
            }
            println!("M {backend} {n} {hwm0} {} 0", vmhwm_kb());
        }

        // ── keyless dedup: a stream of 4×n keys (n distinct, ×4), count distinct ──
        // Stream semantics: keys are transient, so an owning set MUST copy; keyless structures
        // (FreqMap, bloom, fold-set) store nothing per key. That asymmetry is the workload.
        "dedupfreq" | "dedupbloom" | "dedupset" | "dedupsetfold" => {
            let passes: Vec<Vec<u32>> = (0..4u64).map(|p| permutation(n, 0xD0D0 + p)).collect();
            let total = 4 * n;
            for rep in 0..reps.min(3) {
                let t = Instant::now();
                let distinct = match backend.as_str() {
                    "dedupfreq" => {
                        let mut m: FreqMap<&str, i64> = FreqMap::with_capacity(n);
                        for pass in &passes {
                            for &i in pass {
                                m.insert(&ks[i as usize], 1);
                            }
                        }
                        m.len()
                    }
                    "dedupbloom" => {
                        let mut b =
                            bloomfilter::Bloom::new_for_fp_rate(n, 1e-9).expect("bloom alloc");
                        let mut d = 0usize;
                        for pass in &passes {
                            for &i in pass {
                                let k = ks[i as usize];
                                if !b.check(&k) {
                                    b.set(&k);
                                    d += 1;
                                }
                            }
                        }
                        d
                    }
                    "dedupset" => {
                        let mut s: HbSet<String> = HbSet::with_capacity(n);
                        for pass in &passes {
                            for &i in pass {
                                let k = ks[i as usize];
                                if !s.contains(k) {
                                    s.insert(k.to_owned()); // stream semantics: must copy
                                }
                            }
                        }
                        s.len()
                    }
                    _ => {
                        let mut s: HbSet<u64> = HbSet::with_capacity(n);
                        for pass in &passes {
                            for &i in pass {
                                s.insert(ks[i as usize].coord());
                            }
                        }
                        s.len()
                    }
                };
                println!("R {backend} dedup {n} {rep} {:.3}", per_op(t, total));
                println!("D {backend} {n} {distinct}");
            }
            println!("M {backend} {n} {hwm0} {} 0", vmhwm_kb());
        }

        other => {
            eprintln!("unknown backend: {other}");
            std::process::exit(2);
        }
    }
}
