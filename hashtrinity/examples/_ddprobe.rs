//! Composed-coordinate probe: does the SECOND difference (affine with unknown slope) beat the
//! first anywhere? Blocked-Shannon gate metric + fast-face size, per corpus.
//!
//! VERDICT (2026-07-11, audio/weights/prose): NO — dd{1,2,4} lose to d4/p4 everywhere (second
//! difference amplifies the noise floor once lag-4 structure is captured); p4∘d compositions
//! win the entropy GATE on audio but lose at the face (they destroy the match structure) — the
//! router's confirm stage rejects them, which is why it exists. No new arms added.
//! CAVEAT: the `fast` column below calls the PUBLIC routed compressor, so it measures
//! router∘arm — read the shannon column for clean arm separation.
fn shannon(t: &[u8]) -> f64 {
    let mut bits = 0.0f64;
    for ch in t.chunks(1 << 16) {
        let mut h = [0u32; 256];
        for &b in ch { h[usize::from(b)] += 1; }
        let n = ch.len() as f64;
        for &c in &h { if c > 0 { bits -= f64::from(c) * (f64::from(c) / n).log2(); } }
    }
    bits / 8.0
}
fn main() {
    use hashtrinity::codec::gen::{delta_encode, planes_encode};
    let d = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let s = &d[..d.len().min(1 << 20)];
    for (name, t) in [
        ("id", s.to_vec()),
        ("d1", delta_encode(s, 1)),
        ("d2", delta_encode(s, 2)),
        ("d4", delta_encode(s, 4)),
        ("dd1", delta_encode(&delta_encode(s, 1), 1)),
        ("dd2", delta_encode(&delta_encode(s, 2), 2)),
        ("dd4", delta_encode(&delta_encode(s, 4), 4)),
        ("p4", planes_encode(s, 4)),
        ("p4d1", delta_encode(&planes_encode(s, 4), 1)),
        ("d4p4", planes_encode(&delta_encode(s, 4), 4)),
    ] {
        println!("  {name:<5} shannon {:>9.0}  fast {:>9}", shannon(&t), hashtrinity::codec::lz::compress_seq_fast(&t).len());
    }
}
