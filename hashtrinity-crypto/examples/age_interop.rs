use hashtrinity_crypto::age::*;
use std::io::{Read, Write};
fn hx(b:&[u8])->String{ b.iter().map(|x|format!("{x:02x}")).collect() }
fn unhx(s:&str)->Vec<u8>{ (0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect() }
fn a32(s:&[u8])->[u8;32]{let mut a=[0u8;32];a.copy_from_slice(s);a}
fn main(){
    let args:Vec<String>=std::env::args().collect();
    match args[1].as_str() {
        "keygen" => { let (sk,pk)=age_keygen();
            println!("SK={}",hx(&sk)); println!("PK={}",hx(&pk));
            println!("AGE1={}",age_pubkey_string(&pk)); println!("SEC={}",age_secret_string(&sk)); }
        "encrypt" => { let pk=a32(&unhx(&args[2])); let mut pt=Vec::new(); std::fs::File::open(&args[3]).unwrap().read_to_end(&mut pt).unwrap();
            std::fs::File::create(&args[4]).unwrap().write_all(&age_encrypt(&pk,&pt)).unwrap(); }
        "decrypt" => { let sk=a32(&unhx(&args[2])); let mut f=Vec::new(); std::fs::File::open(&args[3]).unwrap().read_to_end(&mut f).unwrap();
            match age_decrypt(&sk,&f){ Some(pt)=>std::io::stdout().write_all(&pt).unwrap(), None=>{eprintln!("DECRYPT FAILED");std::process::exit(1);} } }
        _ => {}
    }
}
