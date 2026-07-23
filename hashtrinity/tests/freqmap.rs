// The NB face: FreqMap stores no key, routes opaque keys by their frequency (fold). Members resolve
// exactly; non-members false-positive only on a 2^-64 fold collision (never, over a large sweep).
use hashtrinity::FreqMap;

#[test]
fn members_resolve_exactly() {
    let mut m: FreqMap<&str, i64> = FreqMap::with_capacity(10_000);
    let keys: Vec<String> = (0..10_000)
        .map(|i| format!("k-{i}-{}", i * 2654435761u64 as usize))
        .collect();
    for (i, k) in keys.iter().enumerate() {
        m.insert(&k.as_str(), i as i64 + 1);
    }
    assert_eq!(m.len(), 10_000);
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(
            m.get(&k.as_str()).copied(),
            Some(i as i64 + 1),
            "member miss at {i}"
        );
    }
}

#[test]
fn non_members_do_not_false_positive() {
    let mut m: FreqMap<&str, i64> = FreqMap::with_capacity(50_000);
    let keys: Vec<String> = (0..50_000).map(|i| format!("member-{i:08}")).collect();
    for (i, k) in keys.iter().enumerate() {
        m.insert(&k.as_str(), i as i64 + 1);
    }
    let mut fp = 0;
    for j in 0..500_000u64 {
        let s = format!("absent-{j}-{}", j.wrapping_mul(0x9E3779B97F4A7C15));
        if m.get(&s.as_str()).is_some() {
            fp += 1;
        }
    }
    // 2^-64 per probe: 0 expected over 500k probes.
    assert_eq!(fp, 0, "unexpected false positives: {fp}");
}

#[test]
fn accumulator_face_counts() {
    let mut m: FreqMap<&str, i64> = FreqMap::with_capacity(8);
    for w in ["a", "b", "a", "c", "a", "b"] {
        m.add(&w, 1);
    }
    assert_eq!(m.get(&"a").copied(), Some(3));
    assert_eq!(m.get(&"b").copied(), Some(2));
    assert_eq!(m.get(&"c").copied(), Some(1));
}

#[test]
fn grow_preserves_every_key() {
    // start tiny, insert far past capacity to force many grows; every key must survive with its count
    let mut m: FreqMap<&str, i64> = FreqMap::stream_with_capacity(8);
    let keys: Vec<String> = (0..200_000)
        .map(|i| format!("g-{i}-{}", (i as u64).wrapping_mul(0x9E3779B97F4A7C15)))
        .collect();
    for (i, k) in keys.iter().enumerate() {
        m.add(&k.as_str(), (i as i64) % 3 + 1);
    }
    assert_eq!(m.len(), 200_000);
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(
            m.get(&k.as_str()).copied(),
            Some((i as i64) % 3 + 1),
            "lost {i} across grows"
        );
    }
}

#[test]
fn dedup_counts_match() {
    // a duplicated stream; counts must equal a reference tally
    let stream: Vec<String> = (0..300_000u64)
        .map(|i| format!("d-{:08}", i.wrapping_mul(0x9E3779B97F4A7C15) % 50_000))
        .collect();
    let mut m: FreqMap<&str, i64> = FreqMap::stream_with_capacity(50_000);
    let mut refc: std::collections::HashMap<&str, i64> = std::collections::HashMap::new();
    for k in &stream {
        let s = k.as_str();
        m.add(&s, 1);
        *refc.entry(s).or_insert(0) += 1;
    }
    for (k, &c) in &refc {
        assert_eq!(m.get(k).copied(), Some(c), "count mismatch at {k}");
    }
}

#[test]
fn clone_is_independent() {
    let keys: Vec<String> = (0..1000).map(|i| format!("c-{i}")).collect();
    let mut a: FreqMap<&str, i64> = FreqMap::with_capacity(1000);
    for i in 0..500i64 {
        let s = keys[i as usize].as_str();
        a.insert(&s, i);
    }
    let b = a.clone();
    for i in 500..1000i64 {
        let s = keys[i as usize].as_str();
        a.insert(&s, i);
    } // mutate original after clone
    assert_eq!(b.len(), 500);
    for i in 0..500i64 {
        let s = keys[i as usize].as_str();
        assert_eq!(b.get(&s).copied(), Some(i));
    }
    for i in 500..1000i64 {
        let s = keys[i as usize].as_str();
        assert_eq!(b.get(&s), None);
    } // clone unaffected
}

#[test]
fn values_with_destructors_drop_once() {
    // String values: Miri catches any double-drop / leak through insert-overwrite and drop
    let mut m: FreqMap<u64, String> = FreqMap::with_capacity(2000);
    for i in 0..1000u64 {
        m.insert(&i, format!("val-{i}"));
    }
    for i in 0..1000u64 {
        m.insert_with(&i, format!("new-{i}"), |n, _old| n);
    } // overwrite drops the old
    assert_eq!(m.get(&42).map(|s| s.as_str()), Some("new-42"));
    // drop m here — every live String must drop exactly once
}

#[test]
fn miri_grow_and_drop_small() {
    // small enough for Miri: forces several grows with destructor values, then drops
    let mut m: FreqMap<u64, String> = FreqMap::stream_with_capacity(4);
    for i in 0..120u64 {
        m.insert(&i, format!("v-{i}"));
    } // grows
    for i in 0..120u64 {
        m.insert_with(&i, format!("w-{i}"), |n, _| n);
    } // overwrites (drop old)
    assert_eq!(m.len(), 120);
    for i in 0..120u64 {
        assert_eq!(
            m.get(&i).map(|s| s.as_str()),
            Some(format!("w-{i}").as_str())
        );
    }
    // drop m
}
