use hashtrinity_crypto::pwhash::{client_derive, server_store, server_verify};
use std::time::Instant;
fn main(){
    let (mem, passes) = (16384, 3); // 512 KiB working set × 3 passes
    let salt = b"per-user-salt-16";
    // registration: client folds once, server stores O(1)
    let h = client_derive(b"correct horse battery staple", salt, mem, passes);
    let stored = server_store(&h);
    // 1) the honest CLIENT fold cost (== the attacker's per-guess cost)
    let n=200; let s=Instant::now(); let mut a=0u8;
    for _ in 0..n { a^=client_derive(b"correct horse battery staple", salt, mem, passes)[0]; }
    let fold_us = s.elapsed().as_secs_f64()*1e6/n as f64;
    // 2) the SERVER verify cost (the hot path)
    let s=Instant::now(); let mut ok=0u64;
    for _ in 0..1_000_000 { if server_verify(&h,&stored){ok+=1;} }
    let verify_us = s.elapsed().as_secs_f64()*1e6/1_000_000.0;
    // 3) an attacker brute-forcing the stolen DB: each guess pays the full fold
    let s=Instant::now(); let mut hit=false;
    for g in 0..50u32 { let gh=client_derive(format!("guess{g}").as_bytes(), salt, mem, passes); if server_verify(&gh,&stored){hit=true;} }
    let attack_s = s.elapsed().as_secs_f64();
    println!("client fold (attacker per-guess): {:>9.1} µs   (acc {})", fold_us, a);
    println!("SERVER verify (the hot path):     {:>9.3} µs   ({} ok)", verify_us, ok);
    println!("speedup server vs bearing-the-fold: {:>7.0}×", fold_us/verify_us);
    println!("attacker: 50 wrong guesses took {:.3}s = {:.1} ms/guess (brute-force cost intact, hit={})", attack_s, attack_s*1000.0/50.0, hit);
}
