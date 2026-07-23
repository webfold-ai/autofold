use hashtrinity::codec::lz;
fn main(){ let d=std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
  for _ in 0..40 { std::hint::black_box(lz::parse_bench(std::hint::black_box(&d))); } }
