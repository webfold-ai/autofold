//! Cross-surface proof: every codec face round-trips losslessly on every data shape.
use hashtrinity::codec::{cm, lz, tans, readout, compress_shaped, decompress_shaped, Bias};
fn faces(name: &str, d: &[u8]) {
    let n = d.len().max(1) as f64;
    macro_rules! rt { ($lbl:expr, $c:expr, $dec:expr) => {{
        let z = $c(d); let x = $dec(&z);
        assert_eq!(x, d, "LOSSLESS FAIL: {} / {}  (len {})", name, $lbl, d.len());
        format!("{}={:.2}x", $lbl, n / z.len().max(1) as f64)
    }}; }
    let r = [
        rt!("lz",   |x:&[u8]| lz::compress(x),        |z:&[u8]| lz::decompress(z)),
        rt!("cm",   |x:&[u8]| cm::compress(5,x),      |z:&[u8]| cm::decompress(z)),
        rt!("hyb",  |x:&[u8]| lz::compress_hybrid(x), |z:&[u8]| lz::decompress_hybrid(z)),
        rt!("tans", |x:&[u8]| tans::compress(x),      |z:&[u8]| tans::decompress(z)),
        rt!("read", |x:&[u8]| readout::compress(x),   |z:&[u8]| readout::decompress(z)),
        rt!("shD",  |x:&[u8]| compress_shaped(Bias::Dense,x),    |z:&[u8]| decompress_shaped(z)),
        rt!("shF",  |x:&[u8]| compress_shaped(Bias::Fast,x),     |z:&[u8]| decompress_shaped(z)),
    ];
    println!("  {:<14} {}", name, r.join("  "));
}
fn main() {
    let sp = std::env::args().nth(1).unwrap_or_default();
    let load = |f: &str| std::fs::read(format!("{sp}/{f}")).unwrap_or_default();
    // synthetic edge shapes
    faces("empty", &[]);
    faces("one", &[42]);
    faces("tiny", b"hello");
    faces("zeros", &vec![0u8; 5000]);
    faces("ramp", &(0..30000u32).map(|i| (i.wrapping_mul(7)) as u8).collect::<Vec<_>>());
    faces("quad", &(0..30000u32).map(|i| (3u32.wrapping_mul(i).wrapping_mul(i)) as u8).collect::<Vec<_>>());
    faces("periodic", &(0..30000usize).map(|i| b"ABCDEFGHIJKLMNOP"[i%16]).collect::<Vec<_>>());
    let mut s=0x1234_5678u32;
    faces("random", &(0..30000).map(|_| {s^=s<<13;s^=s>>17;s^=s<<5;s as u8}).collect::<Vec<_>>());
    // real corpora (skip if absent)
    for (nm,f) in [("prose","c4_1m.txt"),("lean","lean_1m.txt"),("repeat","repeat_1m.txt"),
                   ("enwik","e1"),("image","img_gray.raw"),("video","video.raw")] {
        let d = load(f); if !d.is_empty() { faces(nm, &d); }
    }
}
