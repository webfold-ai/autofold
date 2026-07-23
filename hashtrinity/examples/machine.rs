//! machine — pin the corpus `MemModel`'s free parameters to THIS machine.
//!
//! The Lean foundation (`MemoryLevelParallelism.lean`) is a cost model with free parameters:
//! miss latency `L`, per-core MLP width `w`, and the aggregate bandwidth ceiling. This binary
//! measures them, so the model's predictions (`latency_hidden`, `optimalDepth = ⌈L/work⌉`,
//! `sharedConc` saturation) can be checked against reality instead of assumed.
//!
//! Measurements:
//!   1. `lat`  — dependent pointer-chase latency per access, at L2 / L3 / DRAM footprints.
//!   2. `mlp`  — k independent chases on one thread: per-access time vs k. The knee is the
//!               per-core width `w`; the ratio lat/step(k) is the effective concurrency.
//!   3. `surf` — T threads × k-deep chases: the aggregate saturation surface. This directly
//!               tests `get_all`'s code comment ("N×P over-saturates the controller") and pins
//!               `sharedConc` empirically.
//!   4. `bw`   — sequential streaming sum, 1 thread and T threads: the bandwidth ceiling.
//!
//! Run pinned to compare core types (hybrid: P-cores CPU 0-15, E-cores 16-31 on i9-14900KF):
//!   cargo run --release -p hashtrinity --example machine            # scheduler's choice
//!   taskset -c 0-15  target/release/examples/machine                # P-cores
//!   taskset -c 16-31 target/release/examples/machine                # E-cores
//!
//! Methodology: single-cycle random permutation (Sattolo), so the chase is one dependent chain
//! with no shortcut; warm-up rep then min over 3 reps; plain text rows for the gauntlet log.

use std::hint::black_box;
use std::time::Instant;

/// One cache line: the next-pointer plus padding to exactly 64 bytes.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Node {
    next: u64,
    _pad: [u64; 7],
}

fn splitmix64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A random single cycle over `n` nodes: Sattolo's algorithm yields a permutation with exactly
/// one cycle, so `p = next[p]` visits every node — a dependent chain of length `n`.
fn make_cycle(n: usize, seed: u64) -> Vec<Node> {
    let mut next: Vec<u64> = (0..n as u64).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        let j = (splitmix64(&mut s) % i as u64) as usize; // j < i: Sattolo ⇒ single cycle
        next.swap(i, j);
    }
    next.into_iter()
        .map(|nx| Node { next: nx, _pad: [0; 7] })
        .collect()
}

/// K independent cursors chased in lockstep on one thread. Each cursor is its own dependent
/// chain; across cursors the loads are independent, so out-of-order hardware can keep up to
/// min(K, w) misses in flight. Returns ns per access.
///
/// `phase0`/`stride` place the cursors on the shared cycle. Callers must give every cursor in
/// the whole measurement a globally distinct phase: with even spacing, the time between two
/// visits to the same line equals one full traversal of the array (≫ L3), so every access is
/// honestly cold. (Colliding phases put cursors in lockstep on identical addresses — free cache
/// hits that once inflated this benchmark past the streaming ceiling.)
#[inline(never)]
fn chase_k<const K: usize>(nodes: &[Node], steps: usize, phase0: usize, stride: usize) -> f64 {
    let n = nodes.len();
    let mut cur = [0u64; K];
    for (i, c) in cur.iter_mut().enumerate() {
        *c = ((phase0 + i * stride) % n) as u64;
    }
    let t = Instant::now();
    for _ in 0..steps {
        for c in cur.iter_mut() {
            // SAFETY: `next` values are a permutation of 0..n by construction.
            *c = unsafe { nodes.get_unchecked(*c as usize).next };
        }
    }
    let dt = t.elapsed().as_secs_f64();
    black_box(cur);
    dt * 1e9 / (steps * K) as f64
}

fn chase(k: usize, nodes: &[Node], steps: usize, phase0: usize, stride: usize) -> f64 {
    match k {
        1 => chase_k::<1>(nodes, steps, phase0, stride),
        2 => chase_k::<2>(nodes, steps, phase0, stride),
        4 => chase_k::<4>(nodes, steps, phase0, stride),
        8 => chase_k::<8>(nodes, steps, phase0, stride),
        12 => chase_k::<12>(nodes, steps, phase0, stride),
        16 => chase_k::<16>(nodes, steps, phase0, stride),
        24 => chase_k::<24>(nodes, steps, phase0, stride),
        32 => chase_k::<32>(nodes, steps, phase0, stride),
        _ => unreachable!("unsupported k"),
    }
}

/// Min-of-reps (after one warm-up) of a measurement closure.
fn min_of(reps: usize, mut f: impl FnMut() -> f64) -> f64 {
    let _ = f(); // warm-up
    (0..reps).map(|_| f()).fold(f64::INFINITY, f64::min)
}

/// T threads, each chasing k independent cursors. Every one of the T·k cursors gets a globally
/// distinct phase at spacing n/(T·k), so no two cursors ever run the same address stream and the
/// revisit distance is a full array traversal (≫ L3): all accesses are honestly cold.
/// Returns (aggregate ns per access, effective GB/s of line traffic).
fn surface(nodes: &[Node], t_threads: usize, k: usize, steps: usize) -> (f64, f64) {
    let n = nodes.len();
    let stride = n / (t_threads * k);
    let t = Instant::now();
    std::thread::scope(|s| {
        for ti in 0..t_threads {
            let phase = ti * k * stride;
            s.spawn(move || {
                black_box(chase(k, nodes, steps, phase, stride));
            });
        }
    });
    let dt = t.elapsed().as_secs_f64();
    let total = (t_threads * k * steps) as f64;
    (dt * 1e9 / total, total * 64.0 / dt / 1e9)
}

/// Streaming sum bandwidth over `buf`, split across T threads. Returns GB/s.
fn bw_stream(buf: &[u64], t_threads: usize) -> f64 {
    let n = buf.len();
    let t = Instant::now();
    std::thread::scope(|s| {
        for ti in 0..t_threads {
            let lo = ti * (n / t_threads);
            let hi = if ti + 1 == t_threads {
                n
            } else {
                (ti + 1) * (n / t_threads)
            };
            let ch = &buf[lo..hi];
            s.spawn(move || {
                let mut acc = [0u64; 4];
                let mut it = ch.chunks_exact(4);
                for q in &mut it {
                    acc[0] = acc[0].wrapping_add(q[0]);
                    acc[1] = acc[1].wrapping_add(q[1]);
                    acc[2] = acc[2].wrapping_add(q[2]);
                    acc[3] = acc[3].wrapping_add(q[3]);
                }
                for &v in it.remainder() {
                    acc[0] = acc[0].wrapping_add(v);
                }
                black_box(acc);
            });
        }
    });
    (n * 8) as f64 / t.elapsed().as_secs_f64() / 1e9
}

fn main() {
    let governor = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let hw = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    println!("# machine: governor={governor} hw_threads={hw}");

    // ── 1. latency per footprint (dependent chase, k=1) ──────────────────────
    // 1 MB → P-core L2; 24 MB → L3 (36 MB part-resident); 512 MB → DRAM.
    let regimes: &[(&str, usize, usize)] = &[
        ("L2:1MB", 1 << 20, 8_000_000),
        ("L3:24MB", 24 << 20, 4_000_000),
        ("DRAM:512MB", 512 << 20, 1_000_000),
    ];
    let mut dram_lat = 0.0;
    let mut dram_nodes: Option<Vec<Node>> = None;
    for &(name, bytes, steps) in regimes {
        let nodes = make_cycle(bytes / 64, 0xC0FFEE);
        let n = nodes.len();
        let lat = min_of(3, || chase(1, &nodes, steps, 0, n));
        println!("L {name} {lat:.2} ns/access");
        if name.starts_with("DRAM") {
            dram_lat = lat;
            dram_nodes = Some(nodes);
        }
    }
    let nodes = dram_nodes.expect("DRAM regime ran");
    let n = nodes.len();

    // ── 2. per-core MLP width: k-sweep, one thread, DRAM ─────────────────────
    println!("# mlp: step(k) should fall as L/k until the width w, then flatten (latency_hidden)");
    for &k in &[1usize, 2, 4, 8, 12, 16, 24, 32] {
        let step = min_of(3, || chase(k, &nodes, 1_000_000, 0, n / k));
        let conc = dram_lat / step; // effective misses in flight
        println!("W k={k:<2} {step:>7.2} ns/access  conc={conc:.1}");
    }
    if std::env::var("MACHINE_ONLY").as_deref() == Ok("latmlp") {
        return;
    }

    // ── 3. the saturation surface: T threads × k-deep, DRAM ──────────────────
    // Tests get_all's comment ("N threads × P pipeline over-saturates"): if true, ns/access at
    // (T=hw, k=16) ≫ (T=hw, k=1); if the fabric has headroom, deeper k keeps helping.
    println!("# surf: aggregate over T threads x k cursors");
    for &t in &[1usize, 8, 16, 24, 32] {
        if t > hw {
            continue;
        }
        for &k in &[1usize, 4, 16] {
            let steps = (12_000_000 / (t * k)).max(50_000);
            let (ns, gbs) = {
                // one warm + min of 2 (the surface is 15 configs; keep the budget sane)
                let _ = surface(&nodes, t, k, steps / 2);
                let a = surface(&nodes, t, k, steps);
                let b = surface(&nodes, t, k, steps);
                if a.0 < b.0 { a } else { b }
            };
            println!("S T={t:<2} k={k:<2} {ns:>6.2} ns/access  {gbs:>6.1} GB/s");
        }
    }

    // ── 4. bandwidth ceiling: streaming sum ───────────────────────────────────
    let buf: Vec<u64> = (0..(512 << 20) / 8).map(|i| i as u64).collect();
    for &t in &[1usize, 8, 16, 32] {
        if t > hw {
            continue;
        }
        let gbs = min_of(2, || bw_stream(&buf, t));
        println!("B T={t:<2} {gbs:>6.1} GB/s stream");
    }
}
