//! Turbo pin: size + roundtrip.
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let z = hashtrinity::codec::lz::compress_turbo(&d);
    assert_eq!(hashtrinity::codec::lz::decompress_turbo(&z), d);
    println!("{}", z.len());
}
