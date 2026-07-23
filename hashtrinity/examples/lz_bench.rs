//! LZ face + hybrid throughput/ratio vs the CM codec and zstd.
use std::time::Instant;
fn run(name: &str, data: &[u8], c: impl Fn(&[u8])->Vec<u8>, d: impl Fn(&[u8])->Vec<u8>) {
    let n = data.len() as f64;
    let t0 = Instant::now(); let z = c(data); let e = t0.elapsed().as_secs_f64().max(1e-9);
    let t1 = Instant::now(); let x = d(&z); let de = t1.elapsed().as_secs_f64().max(1e-9);
    assert_eq!(x, data, "{name} roundtrip");
    println!("  {:<8} {:.2}x  enc {:>6.1}  dec {:>6.1} MB/s", name, n/z.len() as f64, n/1e6/e, n/1e6/de);
}
fn main() {
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    use hashtrinity::codec::{lz, cm};
    run("lz", &data, lz::compress, lz::decompress);
    run("hybrid", &data, lz::compress_hybrid, lz::decompress_hybrid);
    run("cm", &data, |d| cm::compress(5,d), cm::decompress);
}
