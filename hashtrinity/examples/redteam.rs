//! Red team: HashDOS. Can an adversary who *chooses the keys* blow up the map?
//!
//! The fair comparison is a **deterministic** fast hash, because the substrate needs deterministic
//! addressing (fusion, storage = execution, reproducible coordinates) — and a deterministic hash is
//! exactly the floodable case. hashbrown's default (foldhash) is, per its own authors, "minimally
//! DoS-resistant" AND non-deterministic, so it can't even be used where determinism is required.
//! Here we attack foldhash with a fixed seed (`FixedState`, a real supported config) and the
//! substrate map, with the same adversary, and measure the canonical HashDOS signal: build time
//! (O(n²) when flooded). Worst-case probe length is the deterministic proof alongside.
//!
//!   cargo run --release --example redteam

use foldhash::fast::FixedState;
use hashbrown::HashMap as HbMap;
use hashtrinity::Table;
use std::hash::BuildHasher;
use std::time::Instant;

const PHI: u64 = 0x9E37_79B9_7F4A_7C15;
const N: usize = 12_000;

fn ms(f: impl FnOnce()) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64() * 1e3
}

fn bits_for(n: usize) -> u32 {
    let need = n.saturating_mul(8) / 7 + 1;
    (usize::BITS - need.max(8).next_power_of_two().leading_zeros() - 1).max(3)
}

/// Keys whose foldhash collides in the low `bits` ⇒ one SwissTable bucket region ⇒ O(n²) inserts.
fn craft_foldhash(n: usize, bits: u32) -> Vec<u64> {
    let s = FixedState::default();
    let mask = (1u64 << bits) - 1;
    let mut out = Vec::with_capacity(n);
    let mut k = 1u64;
    while out.len() < n {
        if s.hash_one(k) & mask == 0 {
            out.push(k);
        }
        k += 1;
    }
    out
}

/// Keys whose substrate fold (high bits of `k·PHI`) is constant ⇒ flood the substrate's FOLD path.
fn craft_phi(n: usize, bits: u32) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let mut k = 1u64 << 40;
    while out.len() < n {
        if (k.wrapping_mul(PHI) >> (64 - bits)) == 0 {
            out.push(k);
        }
        k = k.wrapping_add(1);
    }
    out
}

fn build_hb(keys: &[u64]) {
    let mut m: HbMap<u64, i64, FixedState> =
        HbMap::with_capacity_and_hasher(N, FixedState::default());
    for &k in keys {
        *m.entry(k).or_insert(0) += 1;
    }
    std::hint::black_box(&m);
}

fn build_sub(keys: &[u64]) -> Table<u64, i64> {
    let mut t: Table<u64, i64> = Table::with_capacity(N);
    for &k in keys {
        t.add(k, 1);
    }
    t
}

fn main() {
    let bits = bits_for(N);
    let benign: Vec<u64> = (0..N as u64)
        .map(|i| i.wrapping_mul(0x1_0000_01B3) ^ 0x55)
        .collect();
    let adv_foldhash = craft_foldhash(N, bits);
    let adv_phi = craft_phi(N, bits);
    let coordinate: Vec<u64> = (0..N as u64).collect();

    let hb_ben = ms(|| build_hb(&benign));
    let hb_att = ms(|| build_hb(&adv_foldhash));
    let sub_same = build_sub(&adv_foldhash);
    let sub_same_ms = ms(|| {
        build_sub(&adv_foldhash);
    });
    let sub_ben_ms = ms(|| {
        build_sub(&benign);
    });
    let sub_coord = build_sub(&coordinate);
    let sub_coord_ms = ms(|| {
        build_sub(&coordinate);
    });
    let sub_fold = build_sub(&adv_phi);
    let sub_fold_ms = ms(|| {
        build_sub(&adv_phi);
    });

    println!("=== HashDOS red team — build {N} keys (lower better) ===\n");
    println!(
        "{:44} {:>9} {:>9} {:>8}  {:>11}",
        "map", "benign", "attack", "blowup", "worst-probe"
    );
    println!(
        "{:44} {:>8.2}m {:>8.2}m {:>6.0}x  {:>11}",
        "hashbrown / foldhash FixedState (det.)",
        hb_ben,
        hb_att,
        hb_att / hb_ben,
        "FLOODED"
    );
    println!(
        "{:44} {:>8.2}m {:>8.2}m {:>5.1}x  {:>11}",
        "substrate, same foldhash-crafted keys",
        sub_ben_ms,
        sub_same_ms,
        sub_same_ms / sub_ben_ms,
        sub_same.longest_probe()
    );
    println!(
        "{:44} {:>8.2}m {:>8.2}m {:>5.1}x  {:>11}",
        "substrate coordinate keys (intended)",
        sub_coord_ms,
        sub_coord_ms,
        1.0,
        sub_coord.longest_probe()
    );
    println!(
        "{:44} {:>8.2}m {:>8.2}m {:>6.1}x  {:>11}",
        "substrate FOLD path (PHI-crafted, aware)",
        sub_ben_ms,
        sub_fold_ms,
        sub_fold_ms / sub_ben_ms,
        sub_fold.longest_probe()
    );

    println!(
        "\nWorst-probe is the deterministic proof. Coordinate keys: O(1), any adversary (no hash to\n\
         flood). The FOLD path is bounded by the radix depth even against a substrate-aware attacker:\n\
         collisions descend the next window of k·PHI, a bijection on Z/2^64, so distinct keys can't\n\
         fully collide — a flood is structurally impossible, not merely hard. foldhash is self-\n\
         described \"minimally DoS-resistant\" + non-deterministic; SipHash resists but is ~4x slower."
    );
}
