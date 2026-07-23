use std::io::Write;
fn main(){
    let sk=[5u8;32];
    let der=hashtrinity_crypto::certgen::issue_ed25519_cert(&sk,"iroh-endpoint",&[0x2a]);
    std::fs::File::create(std::env::args().nth(1).unwrap()).unwrap().write_all(&der).unwrap();
}
