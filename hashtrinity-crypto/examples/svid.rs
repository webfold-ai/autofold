use std::io::Write;
fn main(){
    let sk=[6u8;32]; let id="spiffe://example.org/ns/prod/sa/database";
    let der=hashtrinity_crypto::certgen::issue_ed25519_svid(&sk,id,&[0x11]);
    std::fs::File::create("/tmp/svid.der").unwrap().write_all(&der).unwrap();
    println!("extracted SAN: {:?}", hashtrinity_crypto::x509::extract_uri_san(&der));
    assert_eq!(hashtrinity_crypto::x509::extract_uri_san(&der).as_deref(), Some(id));
}
