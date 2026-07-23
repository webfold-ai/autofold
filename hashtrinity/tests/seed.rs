//! The coordinate seed, wired to the live table. `SeedSizing.lean` proves the codec; these tests
//! prove it is *consistent with the table it is a seed for* — same geometry, same fold, and it
//! regrows every key a `CoordMap` actually holds.

use hashtrinity::{CoordMap, CoordSeed, Table};

/// The seed the table hands out is matched to the table's own window: `2^bits == capacity`, so the
/// seed's `home` split is the table's addressing, not an unrelated codec.
#[test]
fn coord_seed_matches_table_geometry() {
    for cap in [0usize, 1, 10, 1000, 100_000] {
        let t: CoordMap<u64, i64> = Table::coordinate_with_capacity(cap);
        let s = t.coord_seed();
        assert_eq!(
            1u64 << s.bits,
            t.capacity() as u64,
            "seed window 2^{} != table capacity {}",
            s.bits,
            t.capacity()
        );
    }
}

/// Every key a `CoordMap` holds regrows from its seed `(home, residual)` — the stored-residual /
/// regrow round trip (`SeedSizing.decode_homeSlot_residual`) on the keys the table actually contains,
/// at the table's own `bits`. Sparse keys (≫ capacity) exercise the fold path, not direct indexing.
#[test]
fn table_keys_regrow_from_their_seed() {
    let mut t: CoordMap<u64, i64> = Table::coordinate_with_capacity(4096);
    // sparse keys: large, so home is the golden fold window, not a direct index.
    let keys: Vec<u64> = (0..3000u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        .collect();
    for &k in &keys {
        t.put(k, k as i64);
    }
    let s: CoordSeed = t.coord_seed();
    for &k in &keys {
        let (home, residual) = s.seed_of(&k);
        assert!(
            residual < (1u64 << (64 - s.bits)),
            "residual wider than the seed width"
        );
        let regrown: u64 = s.regrow(home, residual);
        assert_eq!(regrown, k, "seed lost a key the table holds: {k}");
        // and the table still reads it back — the seed is a companion, not a replacement.
        assert_eq!(t.get(&k).copied(), Some(k as i64));
    }
}

/// The seed's `home` equals the coordinate's fold window at the table's `bits` — the same top-bits
/// split the sparse addressing uses. (Reassembly with the residual is exactly `fold(c)`.)
#[test]
fn seed_home_is_the_fold_window() {
    let s = CoordSeed::new(18);
    for c in [1u64, 999, 100_000, u64::MAX, 0xDEAD_BEEF] {
        let (home, residual) = (s.home(c), s.residual(c));
        assert_eq!((home << (64 - 18)) | residual, hashtrinity::seed::fold(c));
    }
}
