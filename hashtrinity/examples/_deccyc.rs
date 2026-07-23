//! The decode-cycles instrument: 100 decodes under `perf stat -e cpu-cycles,instructions`.
//! CYCLES/BYTE is the measurement unit for decode work — wall-clock MB/s on this box swings
//! ±10-15% with thermals (measured 2026-07-10), which hid a 1 ms delta and nearly shipped a
//! ratio regression. Baseline (prose8, Dense): 8.2 cyc/B, 29 insn/B; zstd-class is ~2.5 cyc/B.
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let z = hashtrinity::codec::lz::compress(&d);
    let mut a = 0usize;
    for _ in 0..100 { a = a.wrapping_add(std::hint::black_box(hashtrinity::codec::lz::decompress(std::hint::black_box(&z))).len()); }
    std::hint::black_box(a);
}
