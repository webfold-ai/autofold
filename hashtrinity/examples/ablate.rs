use hashtrinity::codec::lz;
use std::time::Instant;
fn main(){ let d=std::fs::read(std::env::args().nth(1).unwrap()).unwrap(); let n=d.len() as f64;
  let mut bf=0.0; for _ in 0..15 { let t=Instant::now(); std::hint::black_box(lz::parse_bench(std::hint::black_box(&d))); let e=n/1e6/t.elapsed().as_secs_f64(); if e>bf{bf=e;} }
  let mut bc=0.0; for _ in 0..8 { let t=Instant::now(); std::hint::black_box(lz::compress(std::hint::black_box(&d))); let e=n/1e6/t.elapsed().as_secs_f64(); if e>bc{bc=e;} }
  println!("finder-only: {:.0} MB/s   full compress: {:.0} MB/s", bf, bc); }
