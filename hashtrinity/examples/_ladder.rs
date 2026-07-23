//! The face ladder: turbo / fast / dense — enc + dec cyc/B (via internal repeat) + ratio, one shot.
//! `taskset -c 2 perf stat -e cpu_core/cpu-cycles/ _ladder <file> <face> <enc|dec>`.
use hashtrinity::codec::lz;
use std::hint::black_box;

fn main() {
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let face = std::env::args().nth(2).unwrap();
    let dir = std::env::args().nth(3).unwrap_or_default();
    let comp: fn(&[u8]) -> Vec<u8> = match face.as_str() {
        "turbo" => lz::compress_turbo,
        "fast" => lz::compress_seq_fast,
        "max" => lz::compress_max,
        _ => lz::compress,
    };
    let decomp: fn(&[u8]) -> Vec<u8> = match face.as_str() {
        "turbo" => lz::decompress_turbo,
        "fast" => lz::decompress, // fast shares the seq decoder
        _ => lz::decompress,
    };
    let z = comp(&d);
    assert_eq!(decomp(&z), d, "roundtrip {face}");
    if dir == "enc" {
        let mut a = 0usize;
        for _ in 0..20 {
            a = a.wrapping_add(black_box(comp(black_box(&d))).len());
        }
        black_box(a);
    } else if dir == "dec" {
        let iters: usize = std::env::var("DECN").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
        let mut a = 0usize;
        for _ in 0..iters {
            a = a.wrapping_add(black_box(decomp(black_box(&z))).len());
        }
        black_box(a);
    } else {
        println!("{} {} ratio {:.4}", face, z.len(), d.len() as f64 / z.len() as f64);
    }
}
