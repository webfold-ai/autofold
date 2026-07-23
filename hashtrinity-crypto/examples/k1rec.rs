use hashtrinity_crypto::secp256k1;
fn main(){
    let sk=[0x11u8;32]; let pk=secp256k1::pubkey(&sk);
    let hash=hashtrinity_crypto::sha256(b"secp256k1 sign/verify/recover");
    let (sig,recid)=secp256k1::sign(&sk,&hash);
    println!("sign recid = {}", recid);
    for r in 0..4u8 {
        match secp256k1::recover(&sig,r,&hash){
            Some(q)=>println!("recid {} -> match={}", r, q==pk),
            None=>println!("recid {} -> None", r),
        }
    }
}
