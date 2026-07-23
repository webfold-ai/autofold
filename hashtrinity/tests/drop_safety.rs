//! The `vals` value is a `MaybeUninit<V>` with occupancy carried by `coord != EMPTY` alone — no
//! `Option` discriminant. That trades a safe wrapper for an invariant the code must uphold by hand:
//! **`vals[i]` is initialized iff `coords[i] != EMPTY`.** These tests exercise every path that
//! moves, drops, or overwrites a value with a `Drop`-carrying `V` (the integer tests never do, since
//! `needs_drop::<i64>()` is false) and assert the live count returns to zero — no leak, no double
//! free. Run under Miri (`cargo +nightly miri test --test drop_safety`) to validate the raw reads.

use hashtrinity::Table;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

/// A value that bumps a shared counter on construction/clone and decrements on drop. If the table
/// leaks a value the counter ends positive; if it double-drops, the counter goes negative (and Miri
/// reports the UB directly). Net zero after every owner is dropped is the correctness condition.
struct Tracked {
    _payload: u64,
    alive: Arc<AtomicI64>,
}
impl Tracked {
    fn new(payload: u64, alive: &Arc<AtomicI64>) -> Self {
        alive.fetch_add(1, Ordering::Relaxed);
        Tracked {
            _payload: payload,
            alive: alive.clone(),
        }
    }
}
impl Clone for Tracked {
    fn clone(&self) -> Self {
        self.alive.fetch_add(1, Ordering::Relaxed);
        Tracked {
            _payload: self._payload,
            alive: self.alive.clone(),
        }
    }
}
impl Drop for Tracked {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Build past several `grow` rehashes (each moves every live value into a bigger array), then drop
/// the table. Every value must be dropped exactly once — the grow move-out must leave the source slot
/// blanked so the old array's `Drop` skips it.
#[test]
fn build_grow_and_drop_balances() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<u64, Tracked> = Table::new(); // starts at 8 slots ⇒ many grows to 2000
        for i in 0..2000u64 {
            t.put(i, Tracked::new(i, &alive));
        }
        assert_eq!(
            alive.load(Ordering::Relaxed),
            2000,
            "one live value per key after build"
        );
    }
    assert_eq!(
        alive.load(Ordering::Relaxed),
        0,
        "drop released every value exactly once"
    );
}

/// Overwriting a present key routes through `insert_with`'s merge: read the old value out, blank the
/// coord, run `f`, re-occupy. The replaced value must drop exactly once and nothing else.
#[test]
fn overwrite_drops_the_old_value_once() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<u64, Tracked> = Table::new();
        t.put(7, Tracked::new(1, &alive));
        assert_eq!(alive.load(Ordering::Relaxed), 1);
        t.put(7, Tracked::new(2, &alive)); // last-write merge drops the old value
        assert_eq!(alive.load(Ordering::Relaxed), 1, "old dropped, new live");
        // a merge that keeps the OLD and drops the NEW is the other direction
        t.insert_with(7, Tracked::new(3, &alive), |_new, old| old);
        assert_eq!(alive.load(Ordering::Relaxed), 1, "new dropped, old kept");
    }
    assert_eq!(alive.load(Ordering::Relaxed), 0);
}

/// The manual `Clone` copies live values and leaves empties uninitialized. Both tables must drop
/// independently and completely.
#[test]
fn clone_is_deep_and_drops_both() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut a: Table<u64, Tracked> = Table::new();
        for i in 0..500u64 {
            a.put(i, Tracked::new(i, &alive));
        }
        assert_eq!(alive.load(Ordering::Relaxed), 500);
        let b = a.clone();
        assert_eq!(
            alive.load(Ordering::Relaxed),
            1000,
            "clone copied every live value"
        );
        drop(b);
        assert_eq!(
            alive.load(Ordering::Relaxed),
            500,
            "one table's values released"
        );
    }
    assert_eq!(alive.load(Ordering::Relaxed), 0);
}

/// `fuse` moves each value out of `other` (blanking the source coord) and merges into `self`. The
/// consumed table must drop nothing twice; the merge-dropped values must drop once.
#[test]
fn fuse_moves_without_double_free() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut a: Table<u64, Tracked> = Table::new();
        let mut b: Table<u64, Tracked> = Table::new();
        for i in 0..300u64 {
            a.put(i, Tracked::new(i, &alive));
        }
        for i in 150..450u64 {
            b.put(i, Tracked::new(i, &alive));
        }
        // 300 + 300 = 600 live; overlap [150,300) will merge (one side dropped) → 450 distinct keys.
        assert_eq!(alive.load(Ordering::Relaxed), 600);
        a.fuse(b, |new, _old| new); // last-write: the 150 overlapping olds drop
        assert_eq!(
            alive.load(Ordering::Relaxed),
            450,
            "overlap merged, one side dropped once"
        );
        assert_eq!(a.len(), 450);
    }
    assert_eq!(alive.load(Ordering::Relaxed), 0);
}

/// `remove` reads the value out (returned to the caller) and tombstones the slot. The returned value
/// drops exactly once when the caller drops it; the tombstoned slot must be skipped by the table's
/// `Drop` (its value is uninitialized). Net live returns to zero.
#[test]
fn remove_drops_the_value_once() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<u64, Tracked> = Table::new();
        for i in 0..100u64 {
            t.put(i, Tracked::new(i, &alive));
        }
        assert_eq!(alive.load(Ordering::Relaxed), 100);
        let removed = t.remove(&42).expect("present");
        assert_eq!(
            alive.load(Ordering::Relaxed),
            100,
            "removed value still live (held by caller)"
        );
        drop(removed);
        assert_eq!(alive.load(Ordering::Relaxed), 99, "dropped exactly once");
        assert!(t.remove(&42).is_none(), "second remove is None");
        assert_eq!(
            alive.load(Ordering::Relaxed),
            99,
            "no phantom drop on absent remove"
        );
    }
    assert_eq!(
        alive.load(Ordering::Relaxed),
        0,
        "table Drop skipped the tombstone, released the rest"
    );
}

/// Remove-then-reinsert churn (crossing several resize rebuilds, which drop tombstones and move live
/// values) must never leak or double-free a `Drop`-carrying value.
#[test]
fn churn_remove_reinsert_balances() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<u64, Tracked> = Table::new();
        for i in 0..500u64 {
            t.put(i, Tracked::new(i, &alive));
        }
        // churn: remove and reinsert a fresh value at fresh keys, forcing tombstone build-up + reclaim
        for round in 0..3000u64 {
            let gone = round % 500;
            drop(t.remove(&gone)); // caller drops the removed value
            let fresh = 500 + round;
            t.put(fresh, Tracked::new(fresh, &alive));
        }
        assert_eq!(
            alive.load(Ordering::Relaxed),
            t.len() as i64,
            "one live value per live key"
        );
    }
    assert_eq!(
        alive.load(Ordering::Relaxed),
        0,
        "every value released exactly once across churn"
    );
}

/// An owned, `Drop`-carrying KEY (not value) that folds to its payload's bits — exercises `Stored`'s
/// `clone_live`/`drop_live`, which is a distinct code path from the value array's drop/clone.
struct TrackedKey {
    payload: u64,
    alive: Arc<AtomicI64>,
}
impl TrackedKey {
    fn new(payload: u64, alive: &Arc<AtomicI64>) -> Self {
        alive.fetch_add(1, Ordering::Relaxed);
        TrackedKey {
            payload,
            alive: alive.clone(),
        }
    }
}
impl PartialEq for TrackedKey {
    fn eq(&self, other: &Self) -> bool {
        self.payload == other.payload
    }
}
impl Eq for TrackedKey {}
impl hashtrinity::Coord for TrackedKey {
    fn coord(&self) -> u64 {
        self.payload
    }
}
impl Clone for TrackedKey {
    fn clone(&self) -> Self {
        self.alive.fetch_add(1, Ordering::Relaxed);
        TrackedKey {
            payload: self.payload,
            alive: self.alive.clone(),
        }
    }
}
impl Drop for TrackedKey {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::Relaxed);
    }
}

/// `remove` on the `Stored` (opaque-key) path must drop exactly one KEY per removal — not zero (a
/// leak, if `drop_live` skips a tombstone's already-taken slot the way it should, but then something
/// else fails to release it) and not two (a double-drop, if `drop_live`/`clone_live` mistake a
/// tombstone's stale bit-pattern for a still-live key and touch it again). `Table::remove` itself
/// takes ownership of the key via `take_key` and drops it as part of returning `(K, V)`... here we
/// only get `V` back, so the removed key must be dropped exactly once, on the spot, by `remove` — not
/// again later by the table's own `Drop`.
#[test]
fn remove_drops_the_key_exactly_once_on_stored_path() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<TrackedKey, i64> = Table::new();
        for i in 0..64u64 {
            t.put(TrackedKey::new(i, &alive), i as i64);
        }
        assert_eq!(alive.load(Ordering::Relaxed), 64, "64 keys constructed");
        for i in 0..32u64 {
            // Each iteration constructs one temporary lookup key (+1), `remove` takes and immediately
            // drops the ORIGINAL stored key via the discarded `take_key` result (-1), and the
            // temporary lookup key drops at the end of the statement (-1) — net -1 per removal.
            assert!(
                t.remove(&TrackedKey::new(i, &alive)).is_some(),
                "present key removed"
            );
        }
        // 32 survivors remain stored (i=32..64); the 32 removed originals and their 32 lookup
        // temporaries were each dropped exactly once above — not zero (a leak) and not two (double).
        assert_eq!(
            alive.load(Ordering::Relaxed),
            32,
            "each removed key released exactly once"
        );
    }
    assert_eq!(
        alive.load(Ordering::Relaxed),
        0,
        "table Drop released the 32 survivors and skipped every tombstone — no leak, no double-drop"
    );
}

/// `Table::clone()` after `remove()` must clone only the live keys — a tombstone's already-taken slot
/// must not be re-cloned from its stale bit pattern (`Stored::clone_live` must key off `is_live`,
/// which excludes `TOMB`, not merely `!= EMPTY`).
#[test]
fn clone_after_remove_excludes_tombstoned_keys() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<TrackedKey, i64> = Table::new();
        for i in 0..64u64 {
            t.put(TrackedKey::new(i, &alive), i as i64);
        }
        for i in 0..32u64 {
            t.remove(&TrackedKey::new(i, &alive));
        }
        let before_clone = alive.load(Ordering::Relaxed);
        let cloned = t.clone();
        assert_eq!(cloned.len(), 32, "clone carries exactly the 32 survivors");
        assert_eq!(
            alive.load(Ordering::Relaxed),
            before_clone + 32,
            "clone constructed exactly one new key per survivor — none from a tombstone"
        );
        drop(cloned);
        assert_eq!(
            alive.load(Ordering::Relaxed),
            before_clone,
            "the clone's keys released cleanly"
        );
    }
    assert_eq!(
        alive.load(Ordering::Relaxed),
        0,
        "original table released its survivors, no leak"
    );
}

/// A panic inside the merge closure must not leak or double-drop: the value was read out and the slot
/// blanked before `f` ran, so the unwinding closure drops its arguments once and `Drop` skips the slot.
#[test]
fn panic_in_merge_is_leak_and_double_free_free() {
    let alive = Arc::new(AtomicI64::new(0));
    {
        let mut t: Table<u64, Tracked> = Table::new();
        t.put(42, Tracked::new(1, &alive));
        for i in 0..50u64 {
            t.put(i, Tracked::new(i, &alive)); // some neighbours, unaffected by the panic
        }
        let live_before = alive.load(Ordering::Relaxed);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // merge on a present key: reads old out, blanks coord, then panics inside f.
            t.insert_with(42, Tracked::new(99, &alive), |_new, _old| {
                panic!("merge blew up")
            });
        }));
        assert!(r.is_err(), "the merge panicked");
        // f took ownership of both new and old; unwinding drops both once. Net: the key 42 slot is now
        // empty (its old value gone), so live dropped by exactly 1 vs before.
        assert_eq!(
            alive.load(Ordering::Relaxed),
            live_before - 1,
            "old + new dropped once each, no leak"
        );
        // the table is still usable and its remaining values still drop cleanly
        assert!(
            t.get(&42).is_none(),
            "the panicked slot is empty, not corrupt"
        );
        assert!(t.get(&7).is_some());
    }
    assert_eq!(
        alive.load(Ordering::Relaxed),
        0,
        "no double free on final drop"
    );
}
