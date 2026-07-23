//! The hashtrinity codec (the .seed collapse, lossless face) on a file — size, ratio, throughput.
//! Bench vs the incumbents with scripts/bench_compress.sh.
use std::time::Instant;
fn main() {
    let path = std::env::args().nth(1).expect("usage: codec_bench <file>");
    let data = std::fs::read(&path).unwrap();
    let t0 = Instant::now();
    let c = hashtrinity::codec::compress(&data);
    let enc = t0.elapsed().as_secs_f64().max(1e-9);
    let t1 = Instant::now();
    let d = hashtrinity::codec::decompress(&c);
    let dec = t1.elapsed().as_secs_f64().max(1e-9);
    assert_eq!(d, data, "roundtrip must be lossless");
    println!("codec   {:>9} -> {:>9} B   {:.2}x   enc {:>6.1} MB/s   dec {:>6.1} MB/s",
        data.len(), c.len(), data.len() as f64 / c.len() as f64,
        data.len() as f64 / 1e6 / enc, data.len() as f64 / 1e6 / dec);
}
