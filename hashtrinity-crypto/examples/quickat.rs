use hashtrinity_crypto::quic::{hkdf_expand_label, quic_initial_secret};
fn hx(b:&[u8])->String{b.iter().map(|x|format!("{x:02x}")).collect()}
fn unhex(s:&str)->Vec<u8>{(0..s.len()).step_by(2).map(|i|u8::from_str_radix(&s[i..i+2],16).unwrap()).collect()}
fn main(){
    let dcid=unhex("8394c8f03e515708");
    let init=quic_initial_secret(&dcid);
    println!("initial_secret = {}  (RFC: 7db5df06e7a69e432496adedb00851921595f6395a2e6f372acdbea9a71a1cbc)", hx(&init));
    let client=hkdf_expand_label(&init,"client in",&[],32);
    println!("client_secret  = {}", hx(&client));
    println!("quic key       = {}  (RFC: 1f369613dd76d5467730efcbe3b1a22d)", hx(&hkdf_expand_label(&client,"quic key",&[],16)));
    println!("quic iv        = {}  (RFC: fa044b2f42a3fd3b46fb255c)", hx(&hkdf_expand_label(&client,"quic iv",&[],12)));
    println!("quic hp        = {}  (RFC: 9f50449e04a0e810283a1e9933adedd2)", hx(&hkdf_expand_label(&client,"quic hp",&[],16)));
}
