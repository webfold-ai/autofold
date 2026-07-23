//! Red team — every HashDOS vector that breaks a hash table, defeated by construction.
//!
//! A hash table maps a large key space into a small slot space through a hash, so collisions are
//! inevitable; an adversary who controls keys and knows the (deterministic) hash piles them into one
//! bucket → O(n) chains → denial of service. std pays SipHash *just* to make that probabilistically
//! infeasible (≈4× slower); standalone hashbrown/foldhash is fast but documents itself as NOT
//! adversary-resistant, and is non-deterministic besides. The substrate defeats the whole class
//! structurally, not probabilistically:
//!
//!   1. coordinate keys have NO hash — `home(c)=c`, worst-probe 1 for any pattern (`coordinate_*`).
//!   2. the fold path scatters by the HIGH bits of `c·PHI` (Fibonacci) — the classic `&mask` attack
//!      dissolves (`fold_resists_the_multiples_attack`).
//!   3. even a fold-aware flood is bounded by the radix depth, because `c·PHI` is a bijection on
//!      ℤ/2⁶⁴ so distinct keys cannot fully collide (`fold_flood_is_bounded_by_radix_depth`).
//!   4. the 1-byte tag adds no O(n) surface — a tag-aware flood is still radix-bounded
//!      (`tag_collision_flood_is_bounded`).
//!   5. the keys that flood hashbrown leave the substrate bounded (`foldhash_flood_leaves_*`), and
//!      the map is deterministic — no per-process seed to leak or to break fusion (`deterministic_*`).
//!
//! Theorem of record: `sanguine .../Security/RadixDescent.lean` — `fold_injective`,
//! `chain_separates_within_radix`. The empirical O(n²) blow-up of a real flooded hashbrown is the
//! `cargo run --release --example redteam` demo; here we assert the structural guarantees.

use hashtrinity::Table;

/// Coordinate keys are HashDOS-immune *by construction*: `home(c) = c`, so distinct keys land at
/// distinct slots and the worst-case probe is 1 for ANY adversarial pattern. No hash, no flood.
#[test]
fn coordinate_keys_are_immune() {
    let n = 4000u64;
    let patterns: [Vec<u64>; 4] = [
        (0..n).collect(),                    // sequential
        (0..n).map(|i| i * 2).collect(),     // strided (floods a low-bit mask)
        (0..n).rev().collect(),              // reversed
        (0..n).map(|i| i ^ 0xA5A).collect(), // xor-scrambled but still dense + distinct
    ];
    for keys in patterns {
        let mut t: Table<u64, i64> = Table::new();
        for &k in &keys {
            t.add(k, 1);
        }
        assert_eq!(t.len(), n as usize);
        // The proof: the adversary cannot make the lookup cost grow. Worst-case probe = 1.
        assert_eq!(
            t.longest_probe(),
            1,
            "coordinate keys must stay probe-1 regardless of the (adversarial) pattern"
        );
    }
}

/// The classic HashDOS payload — keys that are all multiples of a power of two — collides in EVERY
/// `hash & mask` table (the low bits are identical), degrading it to a single O(n) chain. The
/// substrate folds by the HIGH bits of the golden-ratio product (Fibonacci hashing), which scatters
/// them: the worst-case probe stays tiny while the naive map would be O(n).
#[test]
fn fold_resists_the_multiples_attack() {
    let n = 4000usize;
    let stride = 1u64 << 20; // exceeds every table here ⇒ exercises the fold path
    let keys: Vec<u64> = (1..=n as u64).map(|i| i * stride).collect();

    // A `hash & mask` table puts every one of these in the same bucket: an O(n) probe chain.
    let naive_worst = n;

    let mut t: Table<u64, i64> = Table::new();
    for &k in &keys {
        t.add(k, 1);
    }
    let substrate_worst = t.longest_probe();

    assert_eq!(t.len(), n);
    assert!(
        substrate_worst * 50 < naive_worst,
        "Fibonacci fold resists the multiples attack: substrate worst probe {substrate_worst} \
         vs naive {naive_worst}"
    );
}

/// The *substrate-aware* flood: an attacker who knows the fold crafts keys whose home window of
/// `k·PHI` is all the same, forcing every key onto one slot. A linear-probe table degrades to an
/// O(n) chain (worst probe = n). The radix descent (`Table::descend`) bounds it: on collision the
/// probe consumes the NEXT product window, and since `k·PHI` is a bijection on ℤ/2⁶⁴ distinct keys
/// must differ in some window — they separate within `64/bits` of them. So the worst case is the
/// radix depth, not n. There is no full collision to find (it would be the same key): not SHA-hard.
#[test]
fn fold_flood_is_bounded_by_radix_depth() {
    const PHI: u64 = 0x9E37_79B9_7F4A_7C15;
    let n = 12_000usize;
    let bits = 14u32; // home window the attacker pins (table holds 12k at < 7/8 load)

    // Every key here homes to window 0 — a linear probe would chain all n into one slot.
    let keys: Vec<u64> = {
        let mut v = Vec::with_capacity(n);
        let mut k = 1u64 << 40;
        while v.len() < n {
            if (k.wrapping_mul(PHI) >> (64 - bits)) == 0 {
                v.push(k);
            }
            k += 1;
        }
        v
    };

    let mut t: Table<u64, i64> = Table::new();
    for &k in &keys {
        t.add(k, 1);
    }
    assert_eq!(t.len(), n);

    // Bounded by the radix depth (a few dozen), NOT O(n) = 12000. The flood is structurally impossible.
    let worst = t.longest_probe();
    assert!(
        worst < 128,
        "substrate-aware flood must stay bounded by radix depth, got worst probe {worst} (n = {n})"
    );
}

/// The *tag-aware* flood — the surface the 1-byte h2 tag adds. The tag is only 7 bits, so an attacker
/// can craft keys that collide on the tag AND the home window, forcing a *key compare* at every
/// occupied slot in the chain (a full 64-bit coord filter would have rejected them without touching
/// the key). This must still be bounded: addressing (`home`/`descend`) is unchanged, so the chain is
/// radix-bounded — and since every key here shares the tag, the worst key-compare count per lookup
/// EQUALS the probe length, so bounding `longest_probe` bounds the adversarial key-compare cost too.
#[test]
fn tag_collision_flood_is_bounded() {
    const PHI: u64 = 0x9E37_79B9_7F4A_7C15;
    // PHI⁻¹ mod 2⁶⁴ (Newton iteration; PHI is odd ⇒ a unit) — lets us build keys whose product k·PHI
    // has exactly the bits we choose, so we can pin BOTH the home window and the tag.
    let phiinv = {
        let mut x = 1u64;
        for _ in 0..6 {
            x = x.wrapping_mul(2u64.wrapping_sub(PHI.wrapping_mul(x)));
        }
        x
    };
    assert_eq!(PHI.wrapping_mul(phiinv), 1, "PHI⁻¹");

    let n = 12_000usize;
    // product p = i << 14: top bits (home window) are 0 AND bits [7,14) (the tag = (p>>7)&0x7F) are 0,
    // so every key shares both home and tag. k = p·PHI⁻¹ ⇒ k·PHI = p; the bijection keeps keys distinct.
    let keys: Vec<u64> = (0..n as u64)
        .map(|i| (i << 14).wrapping_mul(phiinv))
        .collect();

    let mut t: Table<u64, i64> = Table::new();
    for &k in &keys {
        t.add(k, 1);
    }
    assert_eq!(t.len(), n);
    for &k in &keys {
        assert_eq!(t.count(&k), 1, "present under tag collision");
    }

    // Same home, same tag — yet the radix descent still separates them. Worst probe (= worst
    // key-compare count per lookup) bounded by the radix depth, not O(n) = 12000.
    let worst = t.longest_probe();
    assert!(
        worst < 128,
        "tag-aware flood must stay radix-bounded, got worst probe {worst} (n = {n})"
    );
}

/// **The keys that flood hashbrown leave the substrate bounded.** We craft keys whose foldhash
/// (the real default hasher, `FixedState` so the attack is deterministic) collides in the low bits —
/// the canonical SwissTable flood, O(n²) build, demonstrated in `examples/redteam.rs`. Built into the
/// substrate the *same* keys stay radix-bounded: addressing is `home`/`descend`, which never consult
/// foldhash, so the foldhash collision is irrelevant to where they land.
#[test]
fn foldhash_flood_leaves_substrate_bounded() {
    use foldhash::fast::FixedState;
    use std::hash::BuildHasher;

    let n = 12_000usize;
    let bits = 14u32;
    let s = FixedState::default();
    let mask = (1u64 << bits) - 1;

    // the adversary's set: every key collides foldhash in the low `bits` (one SwissTable region).
    let mut keys = Vec::with_capacity(n);
    let mut k = 1u64;
    while keys.len() < n {
        if s.hash_one(k) & mask == 0 {
            keys.push(k);
        }
        k += 1;
    }
    // the attack is genuine: every crafted key really does collide foldhash here.
    assert!(
        keys.iter().all(|&k| s.hash_one(k) & mask == 0),
        "crafted keys must flood foldhash"
    );

    let mut t: Table<u64, i64> = Table::with_capacity(n);
    for &k in &keys {
        t.add(k, 1);
    }
    assert_eq!(t.len(), n);
    // foldhash piles these into one region; the substrate does not — worst probe stays radix-bounded.
    assert!(
        t.longest_probe() < 128,
        "foldhash-flooding keys must stay radix-bounded in the substrate, got {}",
        t.longest_probe()
    );
}

/// **Deterministic by construction — no seed to leak, no seed to break fusion.** A randomized hasher
/// (std's SipHash, hashbrown's default foldhash) gives a *different* layout every process, so it
/// cannot be used where storage = execution (fusion, reproducible coordinates) — and its safety rests
/// on the seed staying secret. The substrate has no seed: the same keys always produce the same
/// coordinates, the same probe structure, the same answers. Reproducibility IS the security model.
#[test]
fn deterministic_layout_and_reads() {
    let keys: Vec<u64> = (0..5000u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let build = || {
        let mut t: Table<u64, i64> = Table::with_capacity(keys.len());
        for &k in &keys {
            t.add(k, 1);
        }
        t
    };
    let a = build();
    let b = build();
    // identical structure (probe geometry) and identical reads, every run, no seed.
    assert_eq!(a.longest_probe(), b.longest_probe());
    assert_eq!(a.capacity(), b.capacity());
    for &k in &keys {
        assert_eq!(a.get(&k), b.get(&k));
    }
    // and the iteration multiset is stable (slot layout is a pure function of the keys).
    let mut va: Vec<_> = a.iter().map(|(k, _)| *k).collect();
    let mut vb: Vec<_> = b.iter().map(|(k, _)| *k).collect();
    va.sort_unstable();
    vb.sort_unstable();
    assert_eq!(va, vb);
}
