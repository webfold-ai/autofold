//! What IS the ≈0.5 ns out-of-cache latency gap between the golden-family folds and two-sheet?
//! In-cache, golden is FASTER than two-sheet; out-of-cache it is SLOWER — the sign flips, so it
//! cannot be compute. The only thing that changes across the regimes is memory access. The suspect:
//! the latency chase `idx = (fold·PHI >> 40) % n` lets EACH FOLD DETERMINE ITS OWN pointer-chase
//! sequence through the 2M keys, so a different fold = a different access pattern = different TLB/
//! cache behaviour. This binary isolates that:
//!   mode `chase` — fold-DETERMINED walk (the original; walk quality depends on the fold)
//!   mode `fixed` — fold-INDEPENDENT walk (a precomputed permutation); the fold only feeds a sink,
//!                  so the memory access pattern is IDENTICAL for every fold. Any remaining ns
//!                  difference under `fixed` is pure fold compute; if the `chase` gap is absent here,
//!                  the gap was the WALK, not the fold.
//! Select ONE fold by arg so `perf stat` can attribute misses cleanly.
//! Usage: foldwalk <chase|fixed> <twosheet|golden|synth> <n> <reps>

use std::hint::black_box;
use std::time::Instant;

const PHI: u64 = 0x9E37_79B9_7F4A_7C15;
const PHI_HI: u64 = 0xF39C_C060_5CED_C835;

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
            let s0 = folded_mul(a ^ seed, mid ^ PHI_HI);
            let s1 = folded_mul(c ^ seed, mid ^ PHI_HI);
            s0.rotate_left(5) ^ s1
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

/// Fold-DETERMINED walk: the fold's output picks the next key (the original latency chase).
#[inline]
fn chase(keys: &[&[u8]], f: fn(&[u8]) -> u64) -> f64 {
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

/// Fold-INDEPENDENT walk: a precomputed permutation drives the pointer chase (memory pattern fixed,
/// same for every fold); the fold is computed on the visited key and folded into a sink only.
#[inline]
fn fixed(keys: &[&[u8]], perm: &[usize], f: fn(&[u8]) -> u64) -> f64 {
    let n = keys.len();
    let mut idx = 0usize;
    let mut sink = 0u64;
    let t = Instant::now();
    for _ in 0..n {
        sink = sink.wrapping_add(f(keys[idx]));
        idx = perm[idx];
    }
    black_box((idx, sink));
    t.elapsed().as_nanos() as f64 / n as f64
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "chase".into());
    let which = std::env::args().nth(2).unwrap_or_else(|| "golden".into());
    let n = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_000_000usize);
    let reps = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200usize);

    let keys: Vec<String> = (0..n)
        .map(|i| format!("key-{i:08}-{}", i.wrapping_mul(2654435761)))
        .collect();
    let ks: Vec<&[u8]> = keys.iter().map(|s| s.as_bytes()).collect();

    // A fold-INDEPENDENT permutation for `fixed` mode: a full-cycle LCG walk over 0..n (Sattolo-ish
    // via a coprime stride is simplest and gives a single cycle when stride is odd and n even-ish;
    // here just a random-looking permutation built by an LCG-shuffle so locality ≈ a real hash walk).
    let mut perm: Vec<usize> = (0..n).collect();
    let mut st = 0x243F_6A88_85A3_08D3u64; // fixed seed — fold-independent, identical across runs
    for i in (1..n).rev() {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = (st >> 33) as usize % (i + 1);
        perm.swap(i, j);
    }

    let f: fn(&[u8]) -> u64 = match which.as_str() {
        "twosheet" => fold_twosheet,
        "synth" => fold_synth,
        _ => fold_golden128,
    };

    if mode == "count" {
        // Working-set size of the fold-determined walk: how many DISTINCT keys does the chase touch
        // in n steps? A more uniform fold spreads further before cycling ⇒ larger working set ⇒ more
        // cache/TLB misses ⇒ slower chase. This turns "the walk is worse" into a counted number.
        let mut seen = vec![false; n];
        let mut idx = 0usize;
        let mut distinct = 0usize;
        for _ in 0..n {
            if !seen[idx] {
                seen[idx] = true;
                distinct += 1;
            }
            let h = f(ks[idx]).wrapping_mul(PHI);
            idx = (h >> 40) as usize % n;
        }
        println!(
            "mode=count  fold={which:9} n={n}  distinct visited {distinct} ({:.1}% of {n})",
            distinct as f64 / n as f64 * 100.0
        );
        return;
    }

    let mut best = f64::MAX;
    for _ in 0..reps {
        let ns = match mode.as_str() {
            "fixed" => fixed(&ks, &perm, f),
            _ => chase(&ks, f),
        };
        best = best.min(ns);
    }
    println!("mode={mode:6} fold={which:9} n={n} reps={reps}  min {best:.3} ns/op");
}
