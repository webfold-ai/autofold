//! `Web::extend` (LCE / the run) throughput — the run primitive's speed, the LZ class.
use hashtrinity::codec::web::extend;
use std::time::Instant;
fn main() {
    let n = 256usize << 20; // 256 MiB, one long agreement with a flaw at the end
    let mut a = vec![0x5Au8; n];
    *a.last_mut().unwrap() = 0xFF;
    let t = Instant::now();
    let mut acc = 0usize;
    for _ in 0..8 {
        acc = acc.wrapping_add(extend(&a, 1, 0)); // scans ~n bytes each call
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "extend: LCE={} B, {:.1} GB/s (8x{} MiB scanned, acc {})",
        n - 2, 8.0 * (n as f64) / 1e9 / dt, n >> 20, acc
    );
}
