//! Router probe introspection: coded size of each generator arm at several sample sizes.
fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    for kib in [16usize, 64, 256, 1024] {
        let n = (kib * 1024).min(d.len());
        let s = &d[..n];
        print!("{kib:>5} KiB:");
        for (name, g) in [("id", 0u8), ("d1", 1), ("d4", 2), ("p4", 3), ("p8", 4)] {
            let t = match g {
                0 => s.to_vec(),
                1 => hashtrinity::codec::gen::delta_encode(s, 1),
                2 => hashtrinity::codec::gen::delta_encode(s, 4),
                3 => hashtrinity::codec::gen::planes_encode(s, 4),
                _ => hashtrinity::codec::gen::planes_encode(s, 8),
            };
            print!("  {name} {}", hashtrinity::codec::lz::compress_seq_fast(&t).len());
        }
        println!();
    }
}
