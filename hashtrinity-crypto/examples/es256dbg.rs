fn unhex(s:&str)->Vec<u8>{(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn a<const N:usize>(v:&[u8])->[u8;N]{let mut a=[0u8;N];a.copy_from_slice(v);a}
fn main(){
    let pk:[u8;64]=a(&unhex("7fcdce2770f6c45d4183cbee6fdb4b7b580733357be9ef13bacf6e3c7bd15445c7f144cd1bbd9b7e872cdfedb9eeb9f4b3695d6ea90b24ad8a4623288588e5ad"));
    let hash:[u8;32]=a(&hashtrinity_crypto::sha256(b"eyJhbGciOiJFUzI1NiJ9.eyJpc3MiOiJqb2UiLCJleHAiOjEzMDA4MTkzODAsImh0dHA6Ly9leGFtcGxlLmNvbS9pc19yb290Ijp0cnVlfQ"));
    let sig:[u8;64]=a(&unhex(&std::env::args().nth(1).unwrap()));
    println!("ecdsa_p256_verify = {}", hashtrinity_crypto::ecdsa_p256_verify(&pk,&hash,&sig));
}
