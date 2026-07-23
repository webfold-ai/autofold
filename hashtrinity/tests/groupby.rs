//! `FreqMap::count_par` — the parallel two-level GROUP BY count on the group-probe engine must agree,
//! key for key, with the serial aggregation, across the serial-fallback and parallel branches.

use hashtrinity::FreqMap;

#[test]
fn count_par_matches_serial() {
    // both branches: small (serial fallback) and large (the two-level parallel path).
    for &n in &[1_000usize, 50_000, 300_000] {
        let card = (n as u64 / 3).max(1);
        // deterministic key stream (LCG), some cardinality ⇒ real per-key counts > 1.
        let mut s = 1u64;
        let keys: Vec<u64> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s % card
            })
            .collect();

        // serial reference
        let mut serial: FreqMap<u64, i64> = FreqMap::with_capacity(card as usize);
        for &k in &keys {
            serial.add(&k, 1);
        }

        // parallel two-level
        let maps = FreqMap::<u64, i64>::count_par(&keys);

        // distinct matches (buckets are disjoint ⇒ a key is in exactly one).
        let par_distinct: usize = maps.iter().map(FreqMap::len).sum();
        assert_eq!(par_distinct, serial.len(), "distinct groups (n={n})");

        // per-key: the count from the one bucket that holds it equals the serial count; and the
        // parallel total (summed over the sample's coverage) matches key by key.
        for &k in keys.iter().step_by((n / 200).max(1)) {
            let par: i64 = maps.iter().filter_map(|m| m.get(&k)).copied().sum();
            assert_eq!(par, *serial.get(&k).unwrap(), "count of {k} (n={n})");
        }
    }
}

#[test]
fn freqmap_read_faces() {
    let n = 200_000usize;
    let mut s = 7u64;
    let keys: Vec<u64> = (0..n as u64).collect(); // distinct
    let mut m: FreqMap<u64, i64> = FreqMap::with_capacity(n);
    for &k in &keys {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        m.add(&k, (k % 7) as i64 + 1);
    }
    // probe set: half present, half absent
    let probe: Vec<u64> = (0..n as u64).map(|i| if i % 2 == 0 { i } else { i + n as u64 }).collect();
    // get_each == get, order preserved
    let mut ge = 0i64;
    m.get_each(&probe, |k, v| {
        assert_eq!(v, m.get(k), "get_each == get");
        if let Some(&c) = v { ge += c; }
    });
    // get_all == get, order
    let all = m.get_all(&probe);
    for (i, &k) in probe.iter().enumerate() {
        assert_eq!(all[i], m.get(&k), "get_all[{i}]");
    }
    // get_reduce sums the hits == get_each sum
    let gr: i64 = m.get_reduce(&probe, 0i64, |v| v.copied().unwrap_or(0), |a, b| a + b);
    assert_eq!(gr, ge, "get_reduce == get_each sum");
    // encircle sums all live values == sum over present keys
    let enc: i64 = m.encircle(0i64, |v| *v, |a, b| a + b);
    let direct: i64 = keys.iter().map(|k| *m.get(k).unwrap()).sum();
    assert_eq!(enc, direct, "encircle == direct sum");
    assert_eq!(m.values().count(), n, "values count == len");
}
