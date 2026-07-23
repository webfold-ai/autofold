//! cm bits/byte + speed on a file — the ratio-gap iteration probe.
use hashtrinity::codec::cm;
use std::time::Instant;
fn main() {
    let f = std::env::args().nth(1).unwrap();
    let data = std::fs::read(&f).unwrap();
    let n = data.len();
    let t = Instant::now();
    let c = cm::compress(6, &data);
    let e = t.elapsed().as_secs_f64();
    assert_eq!(cm::decompress(&c), data, "roundtrip");
    println!("{}: {} -> {} B  {:.4} bits/byte  @ {:.2} MB/s", f, n, c.len(),
        c.len() as f64 * 8.0 / n as f64, n as f64/1e6/e);
}
