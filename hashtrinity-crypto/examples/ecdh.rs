fn unhex(s:&str)->Vec<u8>{let s=s.trim();(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn a<const N:usize>(v:&[u8])->[u8;N]{let mut x=[0u8;N];x.copy_from_slice(v);x}
fn main(){let d=|p|std::fs::read_to_string(p).unwrap();
    let sk:[u8;32]=a(&unhex(&d("/tmp/ecdh/a_priv.hex"))); let peer:[u8;64]=a(&unhex(&d("/tmp/ecdh/b_pub.hex")));
    let s=hashtrinity_crypto::ecdh_p256(&sk,&peer).unwrap();
    let os=std::fs::read("/tmp/ecdh/ossl_secret.bin").unwrap();
    println!("our ECDH == openssl ECDH: {}", s[..]==os[..]);
}
