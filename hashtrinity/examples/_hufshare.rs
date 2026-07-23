//! Measure the huf literal loop's ACTUAL share of fast-face decode: standalone
//! decompress4h cyc vs whole decompress_seq cyc on the same file.
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mode = std::env::args().nth(2).unwrap();
    if mode == "huf" {
        let z = hashtrinity::codec::huf::compress4h(&d);
        let mut a = 0usize;
        for _ in 0..100 { a = a.wrapping_add(std::hint::black_box(hashtrinity::codec::huf::decompress4h(std::hint::black_box(&z))).len()); }
        std::hint::black_box(a);
    } else {
        let z = hashtrinity::codec::lz::compress_seq_fast(&d);
        let mut a = 0usize;
        for _ in 0..100 { a = a.wrapping_add(std::hint::black_box(hashtrinity::codec::lz::decompress_seq(std::hint::black_box(&z))).len()); }
        std::hint::black_box(a);
    }
}
