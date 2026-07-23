use hashtrinity::codec::tans;
use std::time::Instant;
fn main(){
  let d=std::fs::read(std::env::args().nth(1).unwrap()).unwrap(); let n=d.len() as f64;
  let t=Instant::now(); let z=tans::compress(&d); let e=t.elapsed().as_secs_f64();
  let t=Instant::now(); let x=tans::decompress(&z); let de=t.elapsed().as_secs_f64();
  assert_eq!(x,d,"roundtrip");
  println!("tANS(order-0): {:.3}x {:.3} b/B  enc {:.0} MB/s  dec {:.0} MB/s",
    n/z.len() as f64, z.len() as f64*8.0/n, n/1e6/e, n/1e6/de);
}
