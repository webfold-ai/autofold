//! In-process A/B of three fold_bytes implementations — two-sheet (f1b71da), golden-128-serial
//! (80872a8), and the synthesis (HEAD: golden quality in two-sheet's parallel m=3 structure,
//! `FoldDepth.synthFold`). ALL compiled into one binary, timed INTERLEAVED on the same keys in the
//! same process, so cross-run thermal/scheduling drift (which makes the criterion cross-run
//! baseline swing ±20-40% on even unchanged code) cannot hide in the delta. LATENCY-bound: each
//! fold's output picks the next key (a pointer-chase through fold + the address multiply), so this
//! measures the serial fold→address latency that the in-cache miss quadrant is bound by — not
//! throughput. Reports min ns/op over many rounds (min = least-contended = truest).

use std::hint::black_box;
use std::time::Instant;

const PHI: u64 = 0x9E37_79B9_7F4A_7C15;
const PHI_HI: u64 = 0xF39C_C060_5CED_C835;

// ── golden-128 (HEAD) ──────────────────────────────────────────────────────────────────────────
#[inline]
fn folded_mul(a: u64, b: u64) -> u64 {
    let wide = (a as u128).wrapping_mul(b as u128);
    (wide as u64) ^ ((wide >> 64) as u64)
}
#[inline]
fn fold_golden128(b: &[u8]) -> u64 {
    let len = b.len();
    let seed = PHI ^ (len as u64).wrapping_mul(PHI_HI);
    if len >= 8 {
        return if len <= 16 {
            let a = u64::from_le_bytes(b[..8].try_into().unwrap());
            let c = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            folded_mul(a ^ seed, c ^ PHI_HI)
        } else if len <= 24 {
            let a = u64::from_le_bytes(b[..8].try_into().unwrap());
            let mid = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let c = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            let h = folded_mul(a ^ seed, mid ^ PHI_HI);
            folded_mul(h, c ^ PHI_HI)
        } else {
            let mut acc = seed;
            let mut s = b;
            while s.len() > 16 {
                let x = u64::from_le_bytes(s[..8].try_into().unwrap());
                let y = u64::from_le_bytes(s[8..16].try_into().unwrap());
                acc = folded_mul(acc ^ x, y ^ PHI_HI);
                s = &s[16..];
            }
            let x = u64::from_le_bytes(b[len - 16..len - 8].try_into().unwrap());
            let y = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            folded_mul(acc ^ x, y ^ PHI_HI)
        };
    }
    let raw = if len >= 4 {
        let lo = u32::from_le_bytes(b[..4].try_into().unwrap()) as u64;
        let hi = u32::from_le_bytes(b[len - 4..].try_into().unwrap()) as u64;
        (lo << 32) | hi
    } else if len > 0 {
        (b[0] as u64) | ((b[len / 2] as u64) << 16) | ((b[len - 1] as u64) << 32)
    } else {
        0
    };
    let x = raw ^ seed;
    x ^ (x >> 32)
}

// ── two-sheet (shipped f1b71da) ──────────────────────────────────────────────────────────────────
#[inline]
fn fold_twosheet(b: &[u8]) -> u64 {
    let len = b.len();
    let raw = if len >= 8 {
        let (mut e, mut o) = (0u64, 0u64);
        let mut s = b;
        let mut odd = false;
        while s.len() >= 8 {
            let w = u64::from_le_bytes(s[..8].try_into().unwrap());
            if odd {
                o = (o.rotate_left(5) ^ w).wrapping_mul(PHI);
            } else {
                e = (e.rotate_left(5) ^ w).wrapping_mul(PHI);
            }
            odd = !odd;
            s = &s[8..];
        }
        if !s.is_empty() {
            let last = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            if odd {
                o = (o.rotate_left(5) ^ last).wrapping_mul(PHI);
            } else {
                e = (e.rotate_left(5) ^ last).wrapping_mul(PHI);
            }
        }
        e.rotate_left(5) ^ o
    } else if len >= 4 {
        let lo = u32::from_le_bytes(b[..4].try_into().unwrap()) as u64;
        let hi = u32::from_le_bytes(b[len - 4..].try_into().unwrap()) as u64;
        (lo << 32) | hi
    } else if len > 0 {
        (b[0] as u64) | ((b[len / 2] as u64) << 16) | ((b[len - 1] as u64) << 32)
    } else {
        0
    };
    let x = raw ^ (len as u64).wrapping_mul(PHI);
    x ^ (x >> 32)
}

// ── synthesis (HEAD, shipped) — golden quality, two-sheet PARALLEL structure (FoldDepth.synthFold) ─
// Identical to golden-128 EXCEPT the 17–24-byte (m=3) path: two INDEPENDENT folded_muls (depth 1)
// joined by an asymmetric rotate-xor, instead of golden's two DEPENDENT folded_muls (depth 2).
#[inline]
fn fold_synth(b: &[u8]) -> u64 {
    let len = b.len();
    let seed = PHI ^ (len as u64).wrapping_mul(PHI_HI);
    if len >= 8 {
        return if len <= 16 {
            let a = u64::from_le_bytes(b[..8].try_into().unwrap());
            let c = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            folded_mul(a ^ seed, c ^ PHI_HI)
        } else if len <= 24 {
            let a = u64::from_le_bytes(b[..8].try_into().unwrap());
            let mid = u64::from_le_bytes(b[8..16].try_into().unwrap());
            let c = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            let s0 = folded_mul(a ^ seed, mid ^ PHI_HI); // reads head — independent of s1
            let s1 = folded_mul(c ^ seed, mid ^ PHI_HI); // reads tail — separate port
            s0.rotate_left(5) ^ s1 // zero-multiply join, deferred into the probe's ·PHI
        } else {
            let mut acc = seed;
            let mut s = b;
            while s.len() > 16 {
                let x = u64::from_le_bytes(s[..8].try_into().unwrap());
                let y = u64::from_le_bytes(s[8..16].try_into().unwrap());
                acc = folded_mul(acc ^ x, y ^ PHI_HI);
                s = &s[16..];
            }
            let x = u64::from_le_bytes(b[len - 16..len - 8].try_into().unwrap());
            let y = u64::from_le_bytes(b[len - 8..].try_into().unwrap());
            folded_mul(acc ^ x, y ^ PHI_HI)
        };
    }
    let raw = if len >= 4 {
        let lo = u32::from_le_bytes(b[..4].try_into().unwrap()) as u64;
        let hi = u32::from_le_bytes(b[len - 4..].try_into().unwrap()) as u64;
        (lo << 32) | hi
    } else if len > 0 {
        (b[0] as u64) | ((b[len / 2] as u64) << 16) | ((b[len - 1] as u64) << 32)
    } else {
        0
    };
    let x = raw ^ seed;
    x ^ (x >> 32)
}

/// LATENCY-bound: the fold's output (× the address multiply, as the probe does) selects the next
/// key. Serial dependency chain ⇒ measures fold→address latency (the serial-dependent-lookup case).
/// CAVEAT (see `foldwalk.rs`): this is a FUNCTIONAL iteration — it collapses into a short cycle
/// (181–426 distinct keys, 0.0% of n) and never actually leaves cache, so the n=2M "OUT-OF-CACHE"
/// latency row measures a short cycle's L1-vs-L2 FOOTPRINT (a more-uniform-hash artifact), NOT
/// memory latency. Trust the THROUGHPUT rows for the real workload; the latency rows are diagnostic.
#[inline]
fn chase(keys: &[&[u8]], f: impl Fn(&[u8]) -> u64) -> f64 {
    let n = keys.len();
    let mut idx = 0usize;
    let t = Instant::now();
    for _ in 0..n {
        let h = f(keys[idx]).wrapping_mul(PHI);
        idx = (h >> 40) as usize % n;
    }
    black_box(idx);
    t.elapsed().as_nanos() as f64 / n as f64
}

/// THROUGHPUT-bound: independent folds, no cross-iteration dependency ⇒ the OOO engine overlaps
/// them. This is what a batch of independent `map.get(k)` calls (dedup/join/count/the benchmark
/// loop) actually is.
#[inline]
fn tput(keys: &[&[u8]], f: impl Fn(&[u8]) -> u64) -> f64 {
    let n = keys.len();
    let mut acc = 0u64;
    let t = Instant::now();
    for &k in keys {
        acc ^= f(k).wrapping_mul(PHI);
    }
    black_box(acc);
    t.elapsed().as_nanos() as f64 / n as f64
}

#[allow(clippy::type_complexity)] // a diagnostic example; the fn-ptr-of-fn-ptr is the A/B harness shape
fn measure(ks: &[&[u8]], rounds: usize, kind: &str, bench: fn(&[&[u8]], fn(&[u8]) -> u64) -> f64) {
    // Three folds, interleaved every round (rotating order so none owns the cold slot), min over all.
    let (mut t, mut g, mut y) = (f64::MAX, f64::MAX, f64::MAX);
    let folds: [fn(&[u8]) -> u64; 3] = [fold_twosheet, fold_golden128, fold_synth];
    for r in 0..rounds {
        for k in 0..3 {
            let (m, f) = match (r + k) % 3 {
                0 => (&mut t, folds[0]),
                1 => (&mut g, folds[1]),
                _ => (&mut y, folds[2]),
            };
            *m = m.min(bench(ks, f));
        }
    }
    // Deltas are vs two-sheet (the parallel-latency incumbent) — synth aims to match it AND keep
    // golden's throughput. Negative = faster than two-sheet.
    println!(
        "  {kind:10}  two-sheet {t:6.3}   golden {g:6.3} ({:+.1}%)   synth {y:6.3} ({:+.1}% vs 2sheet, {:+.1}% vs golden)",
        (g / t - 1.0) * 100.0,
        (y / t - 1.0) * 100.0,
        (y / g - 1.0) * 100.0,
    );
}

fn main() {
    let rounds = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(300usize);
    // both regimes: in-cache (8k keys ≈ L2) and out-of-cache (2M keys ≈ 55 MB)
    for &n in &[8_192usize, 2_000_000usize] {
        let keys: Vec<String> = (0..n)
            .map(|i| format!("key-{i:08}-{}", i.wrapping_mul(2654435761)))
            .collect();
        let ks: Vec<&[u8]> = keys.iter().map(|s| s.as_bytes()).collect();
        let where_ = if n <= 8_192 {
            "IN-CACHE"
        } else {
            "OUT-OF-CACHE"
        };
        println!("n={n} ({where_}), keys ~23-29B (m=3-4), {rounds} interleaved rounds, min ns/op:");
        measure(&ks, rounds, "latency", chase);
        measure(&ks, rounds, "throughput", tput);
    }
}
