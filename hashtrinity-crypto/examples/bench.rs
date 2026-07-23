use hashtrinity_crypto::*;
use hashtrinity_crypto::aes_gcm::aes256_gcm_encrypt;
use std::time::Instant;
fn t(name:&str, n:usize, mut f: impl FnMut()->u8){ let s=Instant::now(); let mut a=0u8; for _ in 0..n{a^=f();} let d=s.elapsed().as_secs_f64(); println!("{:<30} {:>8.0} op/s {:>8.1} µs/op (acc {})", name, n as f64/d, d*1e6/n as f64, a); }
fn main(){
    let sk=[7u8;32]; let msg=b"tls handshake transcript";
    let _=ed25519_sign(&sk,msg); let pk=ed25519_pubkey(&sk); let sig=ed25519_sign(&sk,msg);
    t("ed25519 sign (comb)", 3000, || ed25519_sign(&sk,msg)[0]);
    t("ed25519 verify", 3000, || ed25519_verify(&pk,msg,&sig) as u8);
    let u=[9u8;32]; t("x25519 (ECDH)", 3000, || x25519(&sk,&u)[0]);
    // AES-256-GCM throughput on a 16 KiB record
    let buf=vec![0u8;16384]; let key=[1u8;32]; let iv=[2u8;12];
    let s=Instant::now(); let mut acc=0u8; let nn=2000;
    for _ in 0..nn { let (c,tg)=aes256_gcm_encrypt(&key,&iv,&buf,b""); acc^=c[0]^tg[0]; }
    let d=s.elapsed().as_secs_f64(); let mib=nn as f64*16384.0/1048576.0/d;
    println!("{:<30} {:>8.1} MiB/s  {:>8.1} µs/16KiB (acc {})", "aes256-gcm (16 KiB record)", mib, d*1e6/nn as f64, acc);
}
