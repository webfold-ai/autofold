//! Codec shootout — hashtrinity `encode_i64` vs pcodec on realistic integer columns (TPC-H-shaped).
//! Measures compression ratio (vs raw 8·N bytes) and encode/decode throughput; every round-trip is
//! verified byte-exact. The first rung of the "beat the columnar codecs with one codec" climb — the
//! ratio game (pcodec/FastLanes/ALP), where `encode_i64`'s quadSeq collapse + context-mixing is the
//! weapon. Float/ALP and string/FSST are later rungs.
//!
//! Run: `cargo run --release --example codec_shootout --features codec`

use hashtrinity::codec::{bitpack_i64, bitunpack_i64, decode_i64, encode_i64};
use std::time::Instant;

const N: usize = 100_000;

fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}

fn mbps(bytes: usize, secs: f64) -> f64 {
    (bytes as f64 / 1e6) / secs
}

/// xorshift64 — a genuine PRNG, so the "random" columns are actually high-entropy (a `i*mult%range`
/// sequence is *periodic*, which would hand the collapse a structure real data doesn't have).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn main() {
    let raw = (N * 8) as f64;
    let mut rq = Rng(0x1234_5678_9abc_def0);
    let mut rp = Rng(0x0fed_cba9_8765_4321);
    let cols: Vec<(&str, Vec<i64>)> = vec![
        ("ids (0..N)", (0..N).map(|i| i as i64).collect()),
        ("dates (monotonic)", (0..N).map(|i| 19_000 + (i as i64) / 64).collect()),
        ("lowcard (rand%5)", (0..N).map(|_| (rq.next() % 5) as i64).collect()),
        ("qty (rand 1..50)", (0..N).map(|_| 1 + (rq.next() % 50) as i64).collect()),
        ("price cents (rand)", (0..N).map(|_| 10_000 + (rp.next() % 90_000) as i64).collect()),
    ];

    println!("N = {N} per column · raw = {} B/column · ratio = raw/compressed (higher better)\n", N * 8);
    println!("{:<22} {:>10} {:>8} {:>10} {:>10}", "column / codec", "bytes", "ratio", "enc MB/s", "dec MB/s");

    // Dump each column's raw LE bytes so the real ecosystem compressor (`sang clone`, the lossless
    // fold) can be run on the identical data and compared to pcodec/hashtrinity in-process.
    if let Ok(dir) = std::env::var("DUMP_COLS") {
        std::fs::create_dir_all(&dir).unwrap();
        for (name, vals) in &cols {
            let mut bytes = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let fname = name.split_whitespace().next().unwrap();
            std::fs::write(format!("{dir}/{fname}.bin"), bytes).unwrap();
        }
        eprintln!("dumped {} columns to {dir}", cols.len());
    }

    for (name, vals) in &cols {
        println!("── {name} ──");

        let (enc, et) = timed(|| encode_i64(vals));
        let (dec, dt) = timed(|| decode_i64(&enc));
        assert_eq!(&dec, vals, "hashtrinity round-trip [{name}]");
        println!(
            "{:<22} {:>10} {:>7.1}x {:>10.0} {:>10.0}",
            "  ht/entropy",
            enc.len(),
            raw / enc.len() as f64,
            mbps(N * 8, et),
            mbps(N * 8, dt)
        );

        let (bp, bt) = timed(|| bitpack_i64(vals));
        let (bd, bdt) = timed(|| bitunpack_i64(&bp));
        assert_eq!(&bd, vals, "bitpack round-trip [{name}]");
        println!(
            "{:<22} {:>10} {:>7.1}x {:>10.0} {:>10.0}",
            "  ht/bitpack (FFOR)",
            bp.len(),
            raw / bp.len() as f64,
            mbps(N * 8, bt),
            mbps(N * 8, bdt)
        );

        let (pc, pet) = timed(|| pco::standalone::simpler_compress(vals, pco::DEFAULT_COMPRESSION_LEVEL).unwrap());
        let (pd, pdt): (Vec<i64>, f64) = timed(|| pco::standalone::simple_decompress(&pc).unwrap());
        assert_eq!(&pd, vals, "pco round-trip [{name}]");
        println!(
            "{:<22} {:>10} {:>7.1}x {:>10.0} {:>10.0}",
            "  pcodec",
            pc.len(),
            raw / pc.len() as f64,
            mbps(N * 8, pet),
            mbps(N * 8, pdt)
        );
    }
}
