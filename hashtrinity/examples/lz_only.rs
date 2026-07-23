use hashtrinity::codec::lz;
use std::time::Instant;
fn main(){
  let d=std::fs::read(std::env::args().nth(1).unwrap()).unwrap(); let n=d.len() as f64;
  let t=Instant::now(); let z=lz::compress(&d); let e=t.elapsed().as_secs_f64();
  assert_eq!(lz::decompress(&z),d);
  println!("lz {:.3}x {:.3} b/B  enc {:.1} MB/s", n/z.len() as f64, z.len() as f64*8.0/n, n/1e6/e);
}
