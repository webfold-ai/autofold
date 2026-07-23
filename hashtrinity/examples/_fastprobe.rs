//! Fast-face probe: ratio + roundtrip for compress_seq_fast on a file.
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let z = hashtrinity::codec::lz::compress_seq_fast(&d);
    assert_eq!(hashtrinity::codec::lz::decompress_seq(&z), d, "roundtrip");
    println!("{} {} {:.4}", d.len(), z.len(), d.len() as f64 / z.len() as f64);
}
