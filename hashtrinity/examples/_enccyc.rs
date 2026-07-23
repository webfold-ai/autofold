//! The encode-cycles instrument: 20 encodes under `perf stat` — the encoder twin of `_deccyc`
//! (cycles/byte, P-core-pinned via `taskset -c 2 perf stat -e cpu_core/cpu-cycles/`; wall-clock
//! swings ±10-15% with thermals on this box).
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut a = 0usize;
    for _ in 0..20 { a = a.wrapping_add(std::hint::black_box(hashtrinity::codec::lz::compress(std::hint::black_box(&d))).len()); }
    std::hint::black_box(a);
}
