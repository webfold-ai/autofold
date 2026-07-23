// The o1 decision probe: entropy of the parse's literal residue under o0 / o1-full / o1-bucketed.
fn h(counts: &[u32]) -> f64 {
    let n: u64 = counts.iter().map(|&c| u64::from(c)).sum();
    if n == 0 { return 0.0; }
    counts.iter().filter(|&&c| c > 0).map(|&c| { let p = c as f64 / n as f64; -p * p.log2() }).sum()
}
fn main() {
    for f in std::env::args().skip(1) {
        let d = std::fs::read(&f).unwrap();
        let lits = hashtrinity::codec::lz::parse_lits(&d);
        let n = lits.len() as f64;
        let mut o0 = [0u32; 256];
        for &b in &lits { o0[b as usize] += 1; }
        // o1-full: 256 contexts
        let mut o1 = vec![[0u32; 256]; 256];
        let mut prev = 0usize;
        for &b in &lits { o1[prev][b as usize] += 1; prev = b as usize; }
        let h0 = h(&o0);
        let h1: f64 = o1.iter().map(|c| { let cn: u64 = c.iter().map(|&x| u64::from(x)).sum(); h(c) * cn as f64 }).sum::<f64>() / n;
        // bucketed: map prev -> class by frequency rank (top C-1 bytes get own class, rest pooled)
        for cbits in [2u32, 3, 4, 5] {
            let cc = (1usize << cbits) - 1;
            let mut rank: Vec<usize> = (0..256).collect();
            rank.sort_by_key(|&b| std::cmp::Reverse(o0[b]));
            let mut cls = [0usize; 256];
            for (r, &b) in rank.iter().enumerate() { cls[b] = if r < cc { r + 1 } else { 0 }; }
            let mut ob = vec![[0u32; 256]; cc + 1];
            let mut prev = 0usize;
            for &b in &lits { ob[cls[prev]][b as usize] += 1; prev = b as usize; }
            let hb: f64 = ob.iter().map(|c| { let cn: u64 = c.iter().map(|&x| u64::from(x)).sum(); h(c) * cn as f64 }).sum::<f64>() / n;
            print!("  C={} bucketed {:.3}", cc + 1, hb);
        }
        println!();
        println!("{}: lits {} ({:.0}% of input)  H(o0) {:.3}  H(o1-full) {:.3} b/B", f.rsplit('/').next().unwrap(), lits.len(), 100.0 * n / d.len() as f64, h0, h1);
    }
}
