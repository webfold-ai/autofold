// best-of-N warmed encode throughput (metal protocol)
use hashtrinity::codec::lz;
use std::time::Instant;
fn main(){
  let d=std::fs::read(std::env::args().nth(1).unwrap()).unwrap(); let n=d.len() as f64;
  let mut best=0f64; let mut sz=0usize;
  for _ in 0..12 { let t=Instant::now(); let z=lz::compress(&d); let e=t.elapsed().as_secs_f64(); sz=z.len();
    let mbps=n/1e6/e; if mbps>best {best=mbps;} }
  println!("lz {:.3}x  enc best {:.1} MB/s", n/sz as f64, best);
}
