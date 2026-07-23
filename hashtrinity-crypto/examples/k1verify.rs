fn unhex(s:&str)->Vec<u8>{let s=s.trim();(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn a<const N:usize>(v:&[u8])->[u8;N]{let mut x=[0u8;N];x.copy_from_slice(v);x}
fn main(){let d=|p|std::fs::read_to_string(p).unwrap();
    let pk:[u8;64]=a(&unhex(&d("/tmp/k1/pk.hex"))); let sig:[u8;64]=a(&unhex(&d("/tmp/k1/sig.hex"))); let h:[u8;32]=a(&unhex(&d("/tmp/k1/h.hex")));
    println!("our verify of openssl secp256k1 sig: {}", hashtrinity_crypto::secp256k1::verify(&pk,&h,&sig));
}
