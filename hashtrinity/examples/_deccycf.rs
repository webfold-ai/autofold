//! Decode-cycles instrument for the FAST face (twin of _deccyc).
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let z = hashtrinity::codec::lz::compress_seq_fast(&d);
    let mut a = 0usize;
    for _ in 0..100 { a = a.wrapping_add(std::hint::black_box(hashtrinity::codec::lz::decompress_seq(std::hint::black_box(&z))).len()); }
    std::hint::black_box(a);
}
