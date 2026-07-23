//! Residual-per-basis probe: is our generator a frozen corner? For a file, report order-0
//! blocked entropy (route_gen's own metric) of: raw; each fixed arm; the best arm THEN a second
//! arm (basis-completeness — does a second coordinate still pay?); and a lag-k delta sweep.
//! Plus the coefficient test: delta fixes a=1; measure whether a fractional linear predictor
//! `round(a·x[i-k])` at the sample's autocorrelation coefficient beats it (the corner test).
//!
//! FINDINGS (2026-07-11, weights_real.f32 + audio8.bin):
//!   * The coefficient corner is NOT the leak: the LS predictor a≈0.75 (weights), a≈0.84 (audio)
//!     LOSES to delta's a=1 at coded grain — byte-field wrapping breaks fractional prediction.
//!   * Order-0 entropy LIES for a copy-face codec. planes4+delta1 cuts audio's order-0 entropy
//!     37.79→33.37 (`ent` col) but coded size WORSENS (1.7218→1.6938 `coded`): delta whitens the
//!     symbols and shatters the matches the copy face was harvesting. `Kfam_cons_le` makes
//!     composition free ALGEBRAICALLY (lossless) but not INFORMATIONALLY — the generator stage
//!     and the copy face compete for the same redundancy. Same lesson as byte-BPE (−29% raw,
//!     +coded).
//!   * The one real gap: a GATED second routing pass (route the residual again, confirm-gate it)
//!     reaches audio 1.7218 (+0.8% vs the single-coordinate 1.7075) via planes4→delta1; weights
//!     correctly declines (gen=0), stays 1.1636. A THIRD coordinate regresses (the order-0 metric
//!     over-picks on a whitened residual). Two gated coordinates, not three. Marginal + format-cost.
use hashtrinity::codec::gen::{delta_encode, planes_encode};

const B: usize = 1 << 18; // LIT_BLOCK, matching route_gen

fn ent(t: &[u8]) -> f64 {
    let mut bits = 0.0f64;
    for ch in t.chunks(B / 4) {
        let mut h = [0u32; 256];
        for &b in ch {
            h[b as usize] += 1;
        }
        let n = ch.len() as f64;
        for &c in &h {
            if c > 0 {
                bits -= f64::from(c) * (f64::from(c) / n).log2();
            }
        }
    }
    bits / (t.len().max(1) as f64) // bits per byte
}

fn arm(g: u8, d: &[u8]) -> Vec<u8> {
    match g {
        1 => delta_encode(d, 1),
        2 => delta_encode(d, 4),
        3 => planes_encode(d, 4),
        4 => planes_encode(d, 8),
        _ => d.to_vec(),
    }
}
const NAMES: [&str; 5] = ["raw", "delta1", "delta4", "planes4", "planes8"];

// The general lag-k linear predictor in the byte field: r[i] = x[i] - round(a * x[i-k]) mod 256,
// with `a` the least-squares coefficient on the sample (delta is the corner a=1). Bytes are the
// f32 lane values; the regression is per whole stream (a coarse read — enough to see a != 1).
fn coeff_residual_ent(d: &[u8], k: usize) -> (f64, f64) {
    let s = d.len().min(B);
    let (mut sxy, mut sxx) = (0.0f64, 0.0f64);
    for i in k..s {
        let (x, xk) = (f64::from(d[i]), f64::from(d[i - k]));
        sxy += x * xk;
        sxx += xk * xk;
    }
    let a = if sxx > 0.0 { sxy / sxx } else { 1.0 };
    let mut r = Vec::with_capacity(d.len());
    r.extend_from_slice(&d[..k]);
    for i in k..d.len() {
        let pred = (a * f64::from(d[i - k])).round() as i64;
        r.push((i64::from(d[i]) - pred).rem_euclid(256) as u8);
    }
    (a, ent(&r))
}

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let d = std::fs::read(&path).unwrap();
    if std::env::args().nth(2).as_deref() == Some("coded") { coded_probe(&d); return; }
    if std::env::args().nth(2).as_deref() == Some("gen") { gen_probe(&d); return; }
    if std::env::args().nth(2).as_deref() == Some("gen2") { gen2_probe(&d); return; }
    let s = &d[..d.len().min(B)];
    println!("== {} ({} B) ==", path, d.len());
    // 1. each fixed arm's residual entropy (bits/byte), route_gen's own metric
    let mut best = (0u8, ent(s));
    println!("  raw          {:.4}", best.1);
    for g in 1..=4u8 {
        let e = ent(&arm(g, s));
        if e < best.1 {
            best = (g, e);
        }
        println!("  {:<12} {:.4}", NAMES[g as usize], e);
    }
    println!("  -> best arm: {} @ {:.4}", NAMES[best.0 as usize], best.1);
    // 2. basis-completeness: apply best arm, then re-probe a SECOND coordinate on the residual
    if best.0 != 0 {
        let res = arm(best.0, s);
        println!("  second coordinate on {}'s residual:", NAMES[best.0 as usize]);
        for g in 1..=4u8 {
            println!("    +{:<11} {:.4}", NAMES[g as usize], ent(&arm(g, &res)));
        }
    }
    // 3. delta lag sweep: is 4 the min, how deep the well
    print!("  delta lag sweep:");
    for k in [1usize, 2, 3, 4, 5, 6, 8, 12, 16] {
        print!(" k{}={:.3}", k, ent(&delta_encode(s, k)));
    }
    println!();
    // 4. the corner test: fractional coefficient vs delta's a=1, at the best delta lag
    for k in [1usize, 4, 8] {
        let (a, e) = coeff_residual_ent(s, k);
        println!("  coeff k={}: a={:.4}  residual {:.4}  (delta a=1: {:.4})", k, a, e, ent(&delta_encode(s, k)));
    }
}

// real end-to-end coded size (Dense face), invoked as `_genprobe <file> coded`
#[allow(dead_code)]
fn coded_probe(d: &[u8]) {
    use hashtrinity::codec::gen::{delta_encode, planes_encode};
    let raw = hashtrinity::codec::lz::compress(d).len();
    let p4 = planes_encode(d, 4);
    let p4c = hashtrinity::codec::lz::compress(&p4).len();
    let p4d1 = delta_encode(&p4, 1);
    let p4d1c = hashtrinity::codec::lz::compress(&p4d1).len();
    let p4d4 = delta_encode(&p4, 4);
    let p4d4c = hashtrinity::codec::lz::compress(&p4d4).len();
    println!("  CODED (Dense, bytes / ratio vs {}):", d.len());
    println!("    router-as-is        {:>9}  {:.4}", raw, d.len() as f64 / raw as f64);
    println!("    planes4 pre-applied {:>9}  {:.4}", p4c, d.len() as f64 / p4c as f64);
    println!("    planes4+delta1      {:>9}  {:.4}", p4d1c, d.len() as f64 / p4d1c as f64);
    println!("    planes4+delta4      {:>9}  {:.4}", p4d4c, d.len() as f64 / p4d4c as f64);
}

// what does the router pick? decode the frame header's gen byte. `_genprobe <file> gen`
#[allow(dead_code)]
fn gen_probe(d: &[u8]) {
    let z = hashtrinity::codec::lz::compress(d);
    // frame: uvarint n, uvarint nseq, uvarint ntrail, u8 lit_mode, u8 gen, ...
    let mut p = 0usize;
    let mut uv = || { let mut v = 0u64; let mut s = 0; loop { let b = z[p]; p += 1; v |= u64::from(b & 0x7f) << s; if b & 0x80 == 0 { break; } s += 7; } v };
    let (_n, _nseq, _ntrail) = (uv(), uv(), uv());
    let lit_mode = z[p]; p += 1;
    let gen = z[p];
    let names = ["raw(0)", "delta1", "delta4", "planes4", "planes8"];
    println!("  router picked: lit_mode={} gen={} ({})", lit_mode, gen, names.get(gen as usize).unwrap_or(&"?"));
}

// what does the router pick on planes4's RESIDUAL? `_genprobe <file> gen2`
#[allow(dead_code)]
fn gen2_probe(d: &[u8]) {
    let r = hashtrinity::codec::gen::planes_encode(d, 4);
    print!("  on planes4 residual:");
    gen_probe(&r);
}
