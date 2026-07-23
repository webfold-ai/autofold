//! Encode-cycles instrument for the FAST face (twin of _enccyc).
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut a = 0usize;
    for _ in 0..20 { a = a.wrapping_add(std::hint::black_box(hashtrinity::codec::lz::compress_seq_fast(std::hint::black_box(&d))).len()); }
    std::hint::black_box(a);
}
