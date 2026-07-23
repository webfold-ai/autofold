fn unhex(s:&str)->Vec<u8>{(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn main(){
    let mut k=[0u8;16]; k.copy_from_slice(&unhex("000102030405060708090a0b0c0d0e0f"));
    let mut b=[0u8;16]; b.copy_from_slice(&unhex("00112233445566778899aabbccddeeff"));
    let c=hashtrinity_crypto::aes_gcm::aes128_ecb_block(&k,&b);
    let got:String=c.iter().map(|x|format!("{x:02x}")).collect();
    println!("AES-128 ECB: {}  want 69c4e0d86a7b0430d8cdb78070b4c55a  {}", got,
        if got=="69c4e0d86a7b0430d8cdb78070b4c55a"{"OK (FIPS 197)"}else{"FAIL"});
}
