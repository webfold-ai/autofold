//! The face-selector: which face each bias routes to per data shape, and the ratio/speed it lands.
use hashtrinity::codec::{compress_shaped, decompress_shaped, Bias};
use std::time::Instant;

fn face(enc: &[u8]) -> &'static str {
    match enc.first() {
        Some(0) => "cm",
        Some(1) => "lz",
        Some(2) => "hybrid",
        _ => "?",
    }
}

fn run(name: &str, data: &[u8]) {
    let n = data.len() as f64;
    println!("== {name} ({} bytes) ==", data.len());
    for bias in [Bias::Dense, Bias::Balanced, Bias::Fast] {
        let t0 = Instant::now();
        let enc = compress_shaped(bias, data);
        let e = t0.elapsed().as_secs_f64().max(1e-9);
        let t1 = Instant::now();
        let dec = decompress_shaped(&enc);
        let de = t1.elapsed().as_secs_f64().max(1e-9);
        assert_eq!(dec, data, "{name}/{bias:?} roundtrip");
        println!(
            "  {:<9} -> {:<6}  {:>8.2}x  enc {:>7.1}  dec {:>7.1} MB/s",
            format!("{bias:?}"),
            face(&enc),
            n / enc.len() as f64,
            n / 1e6 / e,
            n / 1e6 / de
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    while let Some(p) = args.next() {
        let data = std::fs::read(&p).unwrap();
        run(&p, &data);
    }
}
