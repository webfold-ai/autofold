//! Translation = readout (fuzzy coordinate) + CONFIRM (similarity) — the depth-2 spinor readout.
//! A fuzzy coordinate is non-injective (partial_tag_false_positive), so a hit is a candidate, not a
//! proof: confirm it (hamming below threshold) or fall to raw. The exact readout is depth-1 (injective,
//! no confirm); the fuzzy readout is depth-2 (confirm on the fine content) -- one law, two depths.
use hashtrinity::codec::{cm, lz};
const W: usize = 16;
const CONFIRM: u32 = 3; // max hamming to accept a candidate reference (the fine confirm)
fn fp(w: &[u8]) -> u32 {
    let g = |i: usize| u32::from(*w.get(i).unwrap_or(&0));
    g(0) | (g(W/4) << 8) | (g(W/2) << 16) | (g(3*W/4) << 24)
}
fn hamming(a: &[u8], b: &[u8]) -> u32 { a.iter().zip(b).filter(|(x,y)| x!=y).count() as u32 }
fn main() {
    let src = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let a = src[..src.len().min(80_000)].to_vec();
    let mut b = a.clone();
    for i in (0..b.len()).step_by(64) { b[i] ^= 0x20; }
    let data = { let mut v = a.clone(); v.extend_from_slice(&b); v };
    let n = data.len();
    let mut coord = std::collections::HashMap::new();
    for s in (0..a.len().saturating_sub(W)).step_by(W) { coord.entry(fp(&a[s..s+W])).or_insert(s); }
    let mut residual = Vec::with_capacity(b.len());
    let (mut confirmed, mut wins) = (0usize, 0usize);
    for s in (0..b.len().saturating_sub(W)).step_by(W) {
        wins += 1; let w = &b[s..s+W];
        let hit = coord.get(&fp(w)).copied().filter(|&r| hamming(w, &a[r..r+W]) <= CONFIRM);
        if let Some(r) = hit { confirmed += 1; for k in 0..W { residual.push(w[k] ^ a[r+k]); } }
        else { residual.extend_from_slice(w); }
    }
    let nz = residual.iter().filter(|&&x| x != 0).count();
    let tr = cm::compress(5, &a).len() + cm::compress(5, &residual).len();
    println!("near-dup real prose {} bytes: confirmed {}/{} refs, delta {:.1}% nonzero",
        n, confirmed, wins, 100.0*nz as f64/residual.len().max(1) as f64);
    println!("  lz(exact)     {:>8}B  {:.2}x", lz::compress(&data).len(), n as f64/lz::compress(&data).len() as f64);
    println!("  cm            {:>8}B  {:.2}x", cm::compress(5,&data).len(), n as f64/cm::compress(5,&data).len() as f64);
    println!("  translation   {:>8}B  {:.2}x  (cm(A) + cm(confirmed-sparse delta))", tr, n as f64/tr as f64);
}
