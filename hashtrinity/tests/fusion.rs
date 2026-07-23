//! The two things that actually differ from std HashMap:
//! 1. totality — an absent key reads as the face identity (the NB=0 NullCell), never `Option`.
//! 2. fusion — commutative-monoid faces are partition-invariant (lawful map-reduce); the map/replace
//!    face is the documented non-commutative exception.

use hashtrinity::{set, Face, FoldExt, Species, Table};

#[test]
fn trinity_species_is_the_fusibility_law() {
    // three faces {NB, B, B/U}; Link is the reflexive fourth (B/U·self), a door back — not a 5th.
    // The Being/Null species (MonadTrinity: max vs imax) is exactly which faces fuse lawfully.
    assert_eq!(Face::Keep.species(), Species::Being); // NB,  ∨  — commutative → fusible
    assert_eq!(Face::Count.species(), Species::Being); // B/U, +  — commutative → fusible
    assert_eq!(Face::Set.species(), Species::Null); // B,   replace — directional → not
    assert_eq!(Face::Link.species(), Species::Null); // loop, ++ — directional (arrow)
}

#[test]
fn totality_absence_is_identity() {
    let counts = ["a", "a", "b"].iter().copied().count_by(|w| w);
    assert_eq!(counts.count(&"a"), 2);
    assert_eq!(counts.count(&"never-inserted"), 0); // identity, not None

    let seen = ["x"].iter().copied().set_by(|w| w);
    assert!(!seen.has(&"never-inserted")); // false, not None

    let g: Table<&str, Vec<i32>> = Table::new();
    assert_eq!(g.neighbors(&"never-inserted"), &[] as &[i32]); // [], not None

    // generic total read over any commutative monoid
    let m: Table<&str, u64> = [("k", 5u64)].into_iter().collect::<Table<_, _>>();
    assert_eq!(m.fold(&"k"), 5);
    assert_eq!(m.fold(&"absent"), 0); // identity
}

// build the same data three different ways and prove fuse is partition-invariant.
fn data() -> Vec<u64> {
    (0..3000).map(|i| (i * 2654435761) % 11).collect()
}

#[test]
fn counter_face_is_partition_invariant() {
    let d = data();
    let whole = d.iter().copied().count_by(|k| k);

    // arbitrary, uneven 3-way split
    let mut fused = d[..400].iter().copied().count_by(|k| k);
    fused.fuse(d[400..1900].iter().copied().count_by(|k| k), |a, b| a + b);
    fused.fuse(d[1900..].iter().copied().count_by(|k| k), |a, b| a + b);

    for k in 0..11u64 {
        assert_eq!(fused.count(&k), whole.count(&k), "key {k}");
    }
}

#[test]
fn set_face_is_partition_invariant() {
    let d = data();
    let whole = d.iter().copied().set_by(|k| k);
    let mut fused = d[..1500].iter().copied().set_by(|k| k);
    fused.fuse(d[1500..].iter().copied().set_by(|k| k), |a, b| a || b);
    for k in 0..13u64 {
        assert_eq!(fused.has(&k), whole.has(&k), "key {k}");
    }
}

#[test]
fn graph_face_invariant_as_multiset() {
    // `++` is associative but not commutative: fusing partitions preserves the *set* of edges,
    // not their order. So compare sorted neighbours.
    let d: Vec<(u64, u64)> = (0..2000u64).map(|i| (i % 5, i)).collect();
    let whole = d.iter().copied().group_by(|e| e);
    let mut fused = d[..900].iter().copied().group_by(|e| e);
    fused.fuse(d[900..].iter().copied().group_by(|e| e), |mut a, mut b| {
        a.append(&mut b);
        a
    });
    for k in 0..5u64 {
        let mut x = fused.neighbors(&k).to_vec();
        let mut y = whole.neighbors(&k).to_vec();
        x.sort_unstable();
        y.sort_unstable();
        assert_eq!(x, y, "key {k}");
    }
}

#[test]
fn map_face_is_not_fusible() {
    // replace/last-write-wins is order-dependent — the documented exception. Fusing the same two
    // partitions in opposite order gives different answers, so map partitions must NOT be fused.
    let mut a: Table<&str, i32> = Table::new();
    a.put("k", 1);
    let mut b: Table<&str, i32> = Table::new();
    b.put("k", 2);

    let mut left = a.clone();
    left.fuse(b.clone(), set); // b wins -> 2
    let mut right = b.clone();
    right.fuse(a.clone(), set); // a wins -> 1
    assert_ne!(left.get(&"k"), right.get(&"k"));
}
