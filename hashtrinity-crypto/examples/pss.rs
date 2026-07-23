use std::io::Write;
fn unhex(s:&str)->Vec<u8>{let s=s.trim();(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn a<const N:usize>(v:&[u8])->[u8;N]{let mut x=[0u8;N];x.copy_from_slice(v);x}
fn main(){let d=|p|std::fs::read_to_string(p).unwrap();
    let n=unhex(&d("/tmp/pss/n.hex")); let dd=unhex(&d("/tmp/pss/d.hex"));
    let h:[u8;32]=a(&hashtrinity_crypto::sha256(&std::fs::read("/tmp/pss/m.txt").unwrap()));
    match std::env::args().nth(1).unwrap().as_str(){
        "sign"=>{ let sig=hashtrinity_crypto::rsa_pss_sha256_sign(&n,&dd,&h,&[]); std::fs::File::create("/tmp/pss/sig.bin").unwrap().write_all(&sig).unwrap(); println!("signed"); }
        "verify"=>{ let sig=std::fs::read("/tmp/pss/os.bin").unwrap(); println!("our verify of openssl PSS: {}", hashtrinity_crypto::rsa_pss_sha256_verify(&n,65537,&sig,&h,32)); }
        _=>{}
    }
}
