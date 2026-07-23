use hashtrinity_crypto::{to_hex, aes_gcm::_block256};
fn unhex(s:&str)->Vec<u8>{ (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i+2],16).unwrap()).collect() }
fn main(){
    // FIPS 197 C.3 AES-256
    let mut k=[0u8;32]; k.copy_from_slice(&unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"));
    let mut b=[0u8;16]; b.copy_from_slice(&unhex("00112233445566778899aabbccddeeff"));
    let c=_block256(&k,&b);
    println!("AES-256 block: {}  want 8ea2b7ca516745bfeafc49904b496089  {}", to_hex(&c),
        if to_hex(&c)=="8ea2b7ca516745bfeafc49904b496089" {"OK"} else {"FAIL"});
}
