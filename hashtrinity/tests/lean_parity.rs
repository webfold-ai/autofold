//! Differential parity with the Lean reference: every test here mirrors a specific theorem or
//! `#guard` from the proven core, so the Rust primitive is checked against the same cases Lean
//! proves. Sources:
//!   - proof/HashTrinity/Core.lean     (the four-face theorems)
//!   - proof/HashTrinity/Song/Table.lean  (the `run` #guards)

use hashtrinity::*;

// ── HashTrinityCore.lean: the four-face theorems ─────────────────────────────────────────────

/// `set_member`: insertWith merge_NB k true ∅ → get k = true.
#[test]
fn set_member() {
    let mut t = Table::new();
    t.mark("k");
    assert!(t.has(&"k"));
    assert!(!t.has(&"x")); // absence = identity (false)
}

/// `map_lookup`: insertWith merge_B k v d → get k = v (last write wins).
#[test]
fn map_lookup() {
    let mut t = Table::new();
    t.put("k", 7);
    t.put("k", 9);
    assert_eq!(t.get(&"k"), Some(&9));
}

/// `count_two`: insertWith merge_BU k 1 (insertWith merge_BU k 1 ∅) → get k = 2.
#[test]
fn count_two() {
    let mut t = Table::new();
    t.add("k", 1);
    t.add("k", 1);
    assert_eq!(t.count(&"k"), 2);
}

/// `graph_edge`: insertWith merge_loop k [t] ∅ → get k = [t].
#[test]
fn graph_edge() {
    let mut t = Table::new();
    t.link("k", "a");
    assert_eq!(t.neighbors(&"k"), &["a"]);
}

/// `merge_is_the_only_freedom`: two merges agreeing pointwise give the same result.
#[test]
fn merge_is_the_only_freedom() {
    let f = |a: i64, b: i64| a + b;
    let g = |a: i64, b: i64| b + a; // agrees with f for all a,b
    let mut tf = Table::new();
    tf.insert_with("k", 2, f);
    tf.insert_with("k", 3, f);
    let mut tg = Table::new();
    tg.insert_with("k", 2, g);
    tg.insert_with("k", 3, g);
    assert_eq!(tf.get(&"k"), tg.get(&"k"));
}

// ── song/Song/Table.lean: the `run` #guards (sequential put-with-merge = insert_with) ─────────

/// `#guard get (run count 0 [("the",1),("cat",1),("the",1)]) "the" == 2`
#[test]
fn run_count_word_freq() {
    let mut t = Table::new();
    for (k, v) in [("the", 1), ("cat", 1), ("the", 1)] {
        t.add(k, v);
    }
    assert_eq!(t.count(&"the"), 2);
    assert_eq!(t.count(&"cat"), 1);
}

/// `#guard get (run set 0 [("x",1),("x",2)]) "x" == 2`
#[test]
fn run_set_last_write() {
    let mut t = Table::new();
    for (k, v) in [("x", 1), ("x", 2)] {
        t.put(k, v);
    }
    assert_eq!(t.get(&"x"), Some(&2));
}

/// `#guard get (run keep false [("a",true),("a",true)]) "a" == true`
#[test]
fn run_keep_idempotent() {
    let mut t = Table::new();
    t.mark("a");
    t.mark("a");
    assert!(t.has(&"a"));
}

/// `#guard get (run Nat.max 0 [("m",3),("m",7),("m",4)]) "m" == 7` — same merge, a different monoid.
#[test]
fn run_count_with_max() {
    let mut t: Table<&str, i64> = Table::new();
    for v in [3, 7, 4] {
        t.insert_with("m", v, |new, old| new.max(old));
    }
    assert_eq!(t.get(&"m"), Some(&7));
}

/// `#guard get (run link [] [("a",["b"]),("a",["c"])]) "a" == ["c","b"]` — newest-first (`v ++ old`).
#[test]
fn run_link_newest_first() {
    let mut t = Table::new();
    t.link("a", "b");
    t.link("a", "c");
    assert_eq!(t.neighbors(&"a"), &["c", "b"]);
}

/// The accumulator is an order-free commutative monoid (`fusion_is_commutative_monoid`).
#[test]
fn monoid_order_free() {
    let mut a = Table::new();
    a.add("k", 3);
    a.add("k", 5);
    let mut b = Table::new();
    b.add("k", 5);
    b.add("k", 3);
    assert_eq!(a.count(&"k"), b.count(&"k"));
    // a non-integer commutative monoid (u64 product would need its own impl; here we show the
    // generic `accumulate` path over the integer monoid is identical to `add`).
    let mut g: Table<&str, i64> = Table::new();
    g.accumulate("k", 4);
    g.accumulate("k", 6);
    assert_eq!(g.count(&"k"), 10);
}

// ── RadixDescent.lean: the depth-2 readout — two windows, then exact confirm ──────────────────

/// The depth-2 coordinate readout: verdict + count of stored-identity touches. Two radix windows,
/// then the key is compared only if both collide.
#[allow(clippy::if_same_then_else)] // the two early-outs are distinct windows, kept separate on purpose
fn resolve2<K: Eq, C: Eq>(
    f1: impl Fn(&K) -> C,
    f2: impl Fn(&K) -> C,
    stored: &K,
    q: &K,
) -> (bool, usize) {
    if f1(stored) != f1(q) {
        (false, 0)
    } else if f2(stored) != f2(q) {
        (false, 0)
    } else {
        (stored == q, 1)
    }
}

/// `RadixDescent.per_pair_double_collision_prob` on the crate's two windows: window one = the top
/// `b`-bit window of `c·PHI` (the home slot), window two = the window beneath it (`digit1`). Exact
/// verdict for every pair; the stored key is touched iff BOTH windows collide (mass `2⁻²ᵇ`).
#[test]
fn spinor_resolve2_parity() {
    const B: u32 = 6; // a small table: 64 slots, windows of 6 bits
    let flaw1 = |k: &u64| k.wrapping_mul(PHI) >> (64 - B);
    let flaw2 = |k: &u64| (k.wrapping_mul(PHI) >> (64 - 2 * B)) & ((1 << B) - 1);
    // a mixed key set: small, large, adjacent, and PHI-structured keys
    let keys: Vec<u64> = (0..64u64)
        .chain((0..64u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .chain((0..64u64).map(|i| u64::MAX - i))
        .collect();
    let mut double_collisions = 0usize;
    for s in &keys {
        for q in &keys {
            let (verdict, touches) = resolve2(flaw1, flaw2, s, q);
            // resolve₂_correct: the verdict IS the exact membership test — for every pair.
            assert_eq!(verdict, s == q, "verdict wrong for {s} vs {q}");
            // resolve₂_touch_iff_double_collision: one touch iff both flaws collide.
            let double = flaw1(s) == flaw1(q) && flaw2(s) == flaw2(q);
            assert_eq!(touches == 1, double, "touch count wrong for {s} vs {q}");
            double_collisions += (double && s != q) as usize;
        }
    }
    // the double-collision mass is small (per_pair_double_collision_prob: 2^-12 per uniform
    // pair) but MUST be nonzero here — 192 keys into 2^12 pair-buckets guarantees the confirm
    // path is exercised, so the assertion above isn't vacuous on the interesting branch.
    assert!(
        double_collisions > 0,
        "test set never exercised the double-collision confirm"
    );
}
