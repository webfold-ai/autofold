fn main(){
    let (ek,dk)=hashtrinity_crypto::mlkem::keygen(&[7u8;32],&[9u8;32]);
    let (k,c)=hashtrinity_crypto::mlkem::encaps(&ek,&[42u8;32]);
    use hashtrinity::hex::ToHex;
    let h:String=hashtrinity_crypto::keccak::sha3_256(&ek).encode_hex();
    let hc:String=hashtrinity_crypto::keccak::sha3_256(&c).encode_hex();
    let hk:String=hashtrinity_crypto::keccak::sha3_256(&k).encode_hex();
    let hd:String=hashtrinity_crypto::keccak::sha3_256(&dk).encode_hex();
    println!("EKH={}",h); println!("CTH={}",hc); println!("KH={}",hk); println!("DKH={}",hd);
}
