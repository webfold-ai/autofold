use std::io::Write;
fn main(){
    let sk=[8u8;32];
    let der=hashtrinity_crypto::certgen::csr_ed25519(&sk, &["example.org","www.example.org"]);
    std::fs::File::create("/tmp/req.der").unwrap().write_all(&der).unwrap();
    println!("CSR {} bytes", der.len());
}
