use std::io::Write;
fn unhex(s:&str)->Vec<u8>{(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn a<const N:usize>(v:&[u8])->[u8;N]{let mut x=[0u8;N];x.copy_from_slice(v);x}
fn main(){
    let key:[u8;32]=a(&unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"));
    let iv:[u8;16]=a(&unhex("00112233445566778899aabbccddeeff"));
    let pt=std::fs::read("/tmp/cbc/pt.bin").unwrap();
    match std::env::args().nth(1).unwrap().as_str(){
        "enc"=>{ let ct=hashtrinity_crypto::aes_cbc::aes256_cbc_encrypt(&key,&iv,&pt); std::fs::File::create("/tmp/cbc/our_ct.bin").unwrap().write_all(&ct).unwrap(); println!("encrypted {} bytes", ct.len()); }
        "dec"=>{ let ct=std::fs::read("/tmp/cbc/os_ct.bin").unwrap(); let d=hashtrinity_crypto::aes_cbc::aes256_cbc_decrypt(&key,&iv,&ct); println!("our decrypt of openssl CBC matches: {}", d.as_deref()==Some(&pt[..])); }
        _=>{}
    }
}
