use std::io::Write;
fn unhex(s:&str)->Vec<u8>{let s=s.trim();(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn main(){
    let a:Vec<String>=std::env::args().collect();
    let n=unhex(&std::fs::read_to_string(&a[1]).unwrap());
    let d=unhex(&std::fs::read_to_string(&a[2]).unwrap());
    let msg=std::fs::read(&a[3]).unwrap();
    let h=hashtrinity_crypto::sha256(&msg);
    let sig=hashtrinity_crypto::rsa_pkcs1_sha256_sign(&n,&d,&h);
    std::fs::File::create(&a[4]).unwrap().write_all(&sig).unwrap();
    println!("signed {} bytes", sig.len());
}
