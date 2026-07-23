//! `get_each` — the software-pipelined bulk read — must denote exactly the same `K → V` as a loop
//! of `get`. The pipeline reorders *when* each independent lookup's cache miss is issued, never the
//! answers: reads are node-independent (`sanguine .../Web/Web.lean : node_independent` — a read of
//! `i` is invisible to `j ≠ i`) and the resolution is order-free (`preduce_schedule_free`), which is
//! exactly the licence to overlap them. So `get_each` is `get`, faster — these tests pin that.

use hashtrinity::Table;

/// Across both branches (the small-table fallback AND the pipelined path) and present + absent keys,
/// `get_each` agrees with `get` key-for-key.
#[test]
fn get_each_equals_get_loop() {
    for n in [1usize, 8, 17, 1000, 50_000] {
        let mut t: Table<u64, i64> = Table::with_capacity(n);
        for i in 0..n as u64 {
            t.add(i, i as i64);
        }
        // a query stream mixing present (even) and absent (odd, out of range) keys, in a scrambled
        // order so the pipeline's P-step lag is actually exercised.
        let queries: Vec<u64> = (0..2 * n as u64)
            .map(|i| i.wrapping_mul(2654435761) % (2 * n as u64))
            .collect();

        let mut piped = Vec::with_capacity(queries.len());
        t.get_each(&queries, |_, v| piped.push(v.copied()));

        let loop_: Vec<Option<i64>> = queries.iter().map(|k| t.get(k).copied()).collect();
        assert_eq!(piped, loop_, "get_each != get loop at n = {n}");
    }
}

/// The pipeline is schedule-free: resolving the same key set in any order gives the same multiset of
/// answers (the order-free read, `preduce_schedule_free`). Here, summing values is order-independent.
#[test]
fn get_each_is_order_free() {
    let n = 40_000u64;
    let mut t: Table<u64, i64> = Table::with_capacity(n as usize);
    for i in 0..n {
        t.add(i, 1);
    }
    let fwd: Vec<u64> = (0..n).collect();
    let rev: Vec<u64> = (0..n).rev().collect();

    let mut a = 0i64;
    t.get_each(&fwd, |_, v| a += v.copied().unwrap_or(0));
    let mut b = 0i64;
    t.get_each(&rev, |_, v| b += v.copied().unwrap_or(0));
    assert_eq!(a, b);
    assert_eq!(a, n as i64);
}

/// `get_all` (the across-cores parallel face) must denote the same `K → V` as a `get` loop, order
/// preserved — the disjoint-output parallelism is `node_independent` (lane writes don't interfere).
/// `n` here crosses the single-thread fallback into the genuinely threaded path.
#[test]
fn get_all_equals_get_loop() {
    for n in [100usize, 100_000] {
        let keys: Vec<String> = (0..n).map(|i| format!("k-{i}-{}", i * 7919)).collect();
        let ks: Vec<&str> = keys.iter().map(|s| s.as_str()).collect();
        let mut t: Table<&str, i64> = Table::with_capacity(n);
        for (i, k) in ks.iter().enumerate() {
            t.put(*k, i as i64);
        }
        // query stream includes absent keys (suffixed), in scrambled order
        let q: Vec<String> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    format!("absent-{i}")
                } else {
                    keys[i].clone()
                }
            })
            .collect();
        let qk: Vec<&str> = q.iter().map(|s| s.as_str()).collect();

        let par: Vec<Option<i64>> = t.get_all(&qk).iter().map(|v| v.copied()).collect();
        let seq: Vec<Option<i64>> = qk.iter().map(|k| t.get(k).copied()).collect();
        assert_eq!(par, seq, "get_all != get loop at n = {n}");
    }
}

/// Works on the string (fold) path too, not just dense coordinate keys.
#[test]
fn get_each_on_string_keys() {
    let keys: Vec<String> = (0..30_000).map(|i| format!("node-{i}")).collect();
    let ks: Vec<&str> = keys.iter().map(|s| s.as_str()).collect();
    let mut t: Table<&str, i64> = Table::with_capacity(ks.len());
    for (i, k) in ks.iter().enumerate() {
        t.put(*k, i as i64);
    }
    let mut piped = Vec::new();
    t.get_each(&ks, |_, v| piped.push(v.copied()));
    let loop_: Vec<Option<i64>> = ks.iter().map(|k| t.get(k).copied()).collect();
    assert_eq!(piped, loop_);
}
