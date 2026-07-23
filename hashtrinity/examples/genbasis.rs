//! The GeneratorBasis experiment (sanguine 4cb93bd): does the first basis coordinate past {copy}
//! — the lag-k byte delta — move the measured floor where the theorem says it must?
//! For each corpus x lag x face: transform -> compress -> size; decompress -> inverse -> verify.
use std::time::Instant;
fn main() {
    for f in std::env::args().skip(1) {
        let d = std::fs::read(&f).unwrap();
        let n = d.len() as f64;
        let name = f.rsplit('/').next().unwrap().to_string();
        println!("== {name} ({} B) ==", d.len());
        let gens: Vec<(String, Box<dyn Fn(&[u8]) -> Vec<u8>>, Box<dyn Fn(&[u8]) -> Vec<u8>>)> = vec![
            ("id".into(), Box::new(|d: &[u8]| d.to_vec()), Box::new(|d: &[u8]| d.to_vec())),
            ("d1".into(), Box::new(|d: &[u8]| hashtrinity::codec::gen::delta_encode(d, 1)), Box::new(|d: &[u8]| hashtrinity::codec::gen::delta_decode(d, 1))),
            ("d4".into(), Box::new(|d: &[u8]| hashtrinity::codec::gen::delta_encode(d, 4)), Box::new(|d: &[u8]| hashtrinity::codec::gen::delta_decode(d, 4))),
            ("p2".into(), Box::new(|d: &[u8]| hashtrinity::codec::gen::planes_encode(d, 2)), Box::new(|d: &[u8]| hashtrinity::codec::gen::planes_decode(d, 2))),
            ("p4".into(), Box::new(|d: &[u8]| hashtrinity::codec::gen::planes_encode(d, 4)), Box::new(|d: &[u8]| hashtrinity::codec::gen::planes_decode(d, 4))),
            ("p8".into(), Box::new(|d: &[u8]| hashtrinity::codec::gen::planes_encode(d, 8)), Box::new(|d: &[u8]| hashtrinity::codec::gen::planes_decode(d, 8))),
        ];
        for (gname, ge, gd) in &gens {
            for (fname, c, x) in [
                ("seq", hashtrinity::codec::lz::compress as fn(&[u8]) -> Vec<u8>,
                 hashtrinity::codec::lz::decompress as fn(&[u8]) -> Vec<u8>),
                ("seq-fast", hashtrinity::codec::lz::compress_seq_fast, hashtrinity::codec::lz::decompress_seq),
                ("turbo", hashtrinity::codec::lz::compress_turbo, hashtrinity::codec::lz::decompress_turbo),
            ] {
                let mut be = 0.0;
                let mut z = Vec::new();
                for _ in 0..4 {
                    let t = Instant::now();
                    let r = ge(std::hint::black_box(&d));
                    z = c(&r);
                    let e = n / 1e6 / t.elapsed().as_secs_f64();
                    if e > be { be = e; }
                }
                let mut bd = 0.0;
                let mut ok = false;
                for _ in 0..4 {
                    let t = Instant::now();
                    let r = x(std::hint::black_box(&z));
                    let back = gd(&r);
                    let e = n / 1e6 / t.elapsed().as_secs_f64();
                    if e > bd { bd = e; }
                    ok = back == d;
                }
                println!("  {gname} {fname:<9} ratio {:>7.4}  enc {:>6.0}  dec {:>6.0} MB/s  lossless {ok}",
                    n / z.len() as f64, be, bd);
            }
        }
    }
}
