use hashtrinity_crypto::quic::{quic_seal, quic_seal_batch};
use std::time::Instant;
fn main() {
    let key = [3u8; 32]; let iv = [5u8; 12];
    let n = 60000usize; // ~72 MB of QUIC packets at 1200 B MTU
    let pkts: Vec<(u64, Vec<u8>, Vec<u8>)> =
        (0..n as u64).map(|i| (i, vec![i as u8; 16], vec![(i * 13) as u8; 1200])).collect();
    let bytes = (n * 1200) as f64 / 1048576.0;
    let cores = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1);

    let t = Instant::now();
    let seq: Vec<Vec<u8>> = pkts.iter().map(|(pn, h, p)| quic_seal(&key, &iv, *pn, h, p)).collect();
    let ds = t.elapsed().as_secs_f64();
    let acc1 = seq[0][0];

    let t = Instant::now();
    let par = quic_seal_batch(&key, &iv, &pkts);
    let dp = t.elapsed().as_secs_f64();

    assert_eq!(seq, par);
    println!("sequential (one node at a time): {:>7.1} MiB/s  ({:.3}s)", bytes / ds, ds);
    println!("Web pmapAt over {:>2} cores (Federation order-free): {:>7.1} MiB/s  ({:.3}s)", cores, bytes / dp, dp);
    println!("speedup: {:.2}x   (acc {})", ds / dp, acc1 ^ par[0][0]);
}
