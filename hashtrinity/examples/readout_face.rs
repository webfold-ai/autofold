//! The readout face vs plain cm across shapes — where the coordinate flattens, where it falls to cm.
use hashtrinity::codec::{cm, readout};
use std::time::Instant;
fn run(name: &str, a: &[u8]) {
    let n = a.len() as f64;
    let t = Instant::now(); let rc = readout::compress(a); let re = t.elapsed().as_secs_f64().max(1e-9);
    assert_eq!(readout::decompress(&rc), a, "{name} readout rt");
    let t = Instant::now(); let cc = cm::compress(5, a); let ce = t.elapsed().as_secs_f64().max(1e-9);
    let mode = if rc[0]==0 {"EXACT"} else {"floor"};
    println!("  {:<11} readout {:>8}B [{}] @ {:>6.0} MB/s | cm {:>8}B @ {:>5.1} MB/s | {:.1}x",
        name, rc.len(), mode, n/1e6/re, cc.len(), n/1e6/ce, cc.len() as f64/rc.len() as f64);
}
fn main() {
    let n = 200_000usize;
    let ramp: Vec<u8> = (0..n as u32).map(|i| i.wrapping_mul(7) as u8).collect();
    let quad: Vec<u8>  = (0..n as u32).map(|i| (3u32.wrapping_mul(i).wrapping_mul(i)) as u8).collect();
    let periodic: Vec<u8> = (0..n).map(|i| b"ABCDEFGHIJKLMNOP"[i%16]).collect();
    let tabular: Vec<u8> = (0..n).map(|i| { let row=i/64; let col=i%64; (row as u8).wrapping_add(col as u8*3) }).collect();
    let prose = b"the meek shall inherit the earth, and delight in abundant peace. ".repeat(n/64);
    let noise: Vec<u8> = (0..n as u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect();
    run("ramp",     &ramp);
    run("quadratic", &quad);
    run("periodic-16", &periodic);
    run("tabular-64",  &tabular);
    run("prose",     &prose);
    run("noise",     &noise);
}
