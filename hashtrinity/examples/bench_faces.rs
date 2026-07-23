//! Our codec faces on a file, in the format `scripts/bench.sh` merges with the incumbents into ONE
//! ratio×throughput frontier. Emits: `OURS <name> <ratio> <enc MB/s> <dec MB/s> <lossless>`.
//! The point is the frontier position, not a single number — the LZ face is the throughput class
//! (vs lz4/zstd-fast), the codec face is the density crown (vs brotli/xz/zstd-max).
use std::time::Instant;
fn bench(name: &str, data: &[u8], c: &dyn Fn(&[u8]) -> Vec<u8>, d: &dyn Fn(&[u8]) -> Vec<u8>) {
    let n = data.len() as f64;
    // warm once, time once; repeat only if the face is fast (<0.5s) so the slow CM face stays cheap
    let t = Instant::now();
    let mut z = c(data);
    let mut best_e = t.elapsed().as_secs_f64();
    if best_e < 0.5 {
        for _ in 0..3 {
            let t = Instant::now();
            z = c(data);
            best_e = best_e.min(t.elapsed().as_secs_f64());
        }
    }
    // decode: same adaptive best-of-N (a single observation is not a measurement)
    let t = Instant::now();
    let mut x = d(&z);
    let mut best_d = t.elapsed().as_secs_f64();
    if best_d < 0.5 {
        for _ in 0..3 {
            let t = Instant::now();
            x = d(&z);
            best_d = best_d.min(t.elapsed().as_secs_f64());
        }
    }
    let ok = x == data;
    println!(
        "OURS {:<8} {:.4} {:.1} {:.1} {}",
        name,
        n / z.len() as f64,
        n / 1e6 / best_e.max(1e-9),
        n / 1e6 / best_d.max(1e-9),
        ok
    );
}
fn main() {
    let path = std::env::args().nth(1).expect("usage: bench_faces <file> [faces,csv]");
    let only = std::env::args().nth(2); // e.g. "turbo,lz" — skip the slow faces when iterating
    let want = |f: &str| only.as_deref().is_none_or(|s| s.split(',').any(|x| x == f));
    let data = std::fs::read(&path).unwrap();
    use hashtrinity::codec::{self, lz};
    if want("turbo") {
        bench("turbo", &data, &lz::compress_turbo, &lz::decompress_turbo);
    }
    if want("seqf") {
        bench("seq-fast", &data, &lz::compress_seq_fast, &lz::decompress_seq);
    }
    if want("lz") {
        bench("lz", &data, &lz::compress, &lz::decompress); // = seq Dense since 2026-07-10
    }
    if want("max") {
        bench("max", &data, &lz::compress_max, &lz::decompress); // cost-optimal parse, same decode
    }
    if want("hybrid") {
        bench("hybrid", &data, &lz::compress_hybrid, &lz::decompress_hybrid);
    }
    if want("codec") {
        bench("codec", &data, &|d| codec::compress(d), &|z| codec::decompress(z));
    }
}
