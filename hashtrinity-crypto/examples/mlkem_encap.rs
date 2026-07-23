use std::io::Write;
fn main(){
    let ek=std::fs::read("/tmp/mlkem/ek.bin").unwrap();
    let (k,c)=hashtrinity_crypto::mlkem::encaps(&ek,&[42u8;32]);
    std::fs::File::create("/tmp/mlkem/our_ct.bin").unwrap().write_all(&c).unwrap();
    std::fs::File::create("/tmp/mlkem/our_ss.bin").unwrap().write_all(&k).unwrap();
    println!("our encaps: ss {} bytes, ct {} bytes", k.len(), c.len());
}
