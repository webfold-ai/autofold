//! Readout vs search, in the metal — the shadow of ReadoutIsNotSearch.
//! A generator-predictable stream (a quadratic column) seen two ways:
//!  * as BYTES by the adaptive cm coder — it SEARCHES (one model update per byte);
//!  * as its COORDINATE by encode_i64 — the exact-recurrence READOUT, O(1) in N.
use hashtrinity::codec::{cm, encode_i64, decode_i64, get_at};
use std::time::Instant;

fn bytes_of(col: &[i64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(col.len() * 8);
    for &v in col { b.extend_from_slice(&v.to_le_bytes()); }
    b
}

fn main() {
    for &n in &[10_000usize, 100_000, 1_000_000] {
        // a quadratic generator: v[i] = 3i^2 - 5i + 11 (degree-2 recurrence, residual 0).
        let col: Vec<i64> = (0..n as i64).map(|i| 3*i*i - 5*i + 11).collect();
        let raw = bytes_of(&col);

        let t = Instant::now();
        let cmc = cm::compress(5, &raw);           // the adaptive SEARCH (per-byte)
        let cm_e = t.elapsed().as_secs_f64().max(1e-9);
        assert_eq!(cm::decompress(&cmc), raw);

        let t = Instant::now();
        let rd = encode_i64(&col);                 // the READOUT (exact recurrence, O(1))
        let rd_e = t.elapsed().as_secs_f64().max(1e-9);
        assert_eq!(decode_i64(&rd), col);
        // random access by coordinate, no decode:
        assert_eq!(get_at(&rd, n/2), Some(col[n/2]));

        println!("n={:>9}  raw {:>9}B | cm(search) {:>7}B @ {:>6.1} MB/s | readout {:>3}B @ {:>7.0} MB/s  -> {:.0}x denser",
            n, raw.len(), cmc.len(), raw.len() as f64/1e6/cm_e,
            rd.len(), raw.len() as f64/1e6/rd_e, cmc.len() as f64/rd.len() as f64);
    }
}
