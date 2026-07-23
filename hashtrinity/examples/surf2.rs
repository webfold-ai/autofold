use hashtrinity::codec::{cm, lz, tans, readout, compress_shaped, decompress_shaped, Bias};
fn faces(name:&str,d:&[u8]){ let n=d.len().max(1) as f64;
  macro_rules! rt{($l:expr,$c:expr,$dec:expr)=>{{let z=$c(d);assert_eq!($dec(&z),d,"FAIL {} {}",name,$l);format!("{}={:.2}x",$l,n/z.len().max(1) as f64)}};}
  let r=[rt!("lz",|x:&[u8]|lz::compress(x),|z:&[u8]|lz::decompress(z)),
         rt!("cm",|x:&[u8]|cm::compress(5,x),|z:&[u8]|cm::decompress(z)),
         rt!("hyb",|x:&[u8]|lz::compress_hybrid(x),|z:&[u8]|lz::decompress_hybrid(z)),
         rt!("read",|x:&[u8]|readout::compress(x),|z:&[u8]|readout::decompress(z)),
         rt!("shD",|x:&[u8]|compress_shaped(Bias::Dense,x),|z:&[u8]|decompress_shaped(z))];
  println!("  {:<10} {}",name,r.join("  ")); }
fn main(){ let sp=std::env::args().nth(1).unwrap();
  for (nm,f) in [("lean","lean_1m.txt"),("repeat","repeat_1m.txt"),("image","img_gray.raw"),("video","video.raw")]{
    let d=std::fs::read(format!("{sp}/{f}")).unwrap_or_default(); if !d.is_empty(){faces(nm,&d);} }
  println!("ALL LOSSLESS"); }
