//! Byte-pinned ratio probe: prints `len(input) len(compress_seq) ratio` for a file.
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let z = hashtrinity::codec::lz::compress(&d);
    assert_eq!(hashtrinity::codec::lz::decompress(&z), d, "roundtrip");
    println!("{} {} {:.4}", d.len(), z.len(), d.len() as f64 / z.len() as f64);
}
