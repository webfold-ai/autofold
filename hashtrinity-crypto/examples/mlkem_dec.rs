fn a<const N:usize>(v:&[u8])->[u8;N]{let mut x=[0u8;N];x.copy_from_slice(v);x}
fn main(){
    let seed=std::fs::read("/tmp/mlkem/seed.bin").unwrap();
    let d:[u8;32]=a(&seed[..32]); let z:[u8;32]=a(&seed[32..64]);
    let (ek,dk)=hashtrinity_crypto::mlkem::keygen(&d,&z);
    let ossl_ek=std::fs::read("/tmp/mlkem/ek.bin").unwrap();
    println!("our keygen ek == openssl ek: {}", ek==ossl_ek);
    let ct=std::fs::read("/tmp/mlkem/ossl_ct.bin").unwrap();
    let ss=hashtrinity_crypto::mlkem::decaps(&dk,&ct);
    let ossl_ss=std::fs::read("/tmp/mlkem/ossl_enc_ss.bin").unwrap();
    println!("our decaps of openssl ct == openssl ss: {}", ss==ossl_ss);
}
