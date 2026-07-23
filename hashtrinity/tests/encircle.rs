//! `encircle` — the surface reduce (the −1/NB read face, `Web.preduce`/`encircle`). It must equal a
//! serial reduce over the same entries (the parallel partition is lawful for a commutative monoid,
//! `preduceAt_schedule_free`), across the single-thread and threaded branches.

use hashtrinity::Table;

#[test]
fn encircle_equals_serial_reduce() {
    // both branches: small (serial fallback) and large (threaded).
    for n in [1000usize, 200_000] {
        let mut t: Table<u64, i64> = Table::with_capacity(n);
        for i in 0..n as u64 {
            t.add(i, (i.wrapping_mul(2654435761) % 9973) as i64);
        }
        let serial_sum: i64 = t.iter().map(|(_, v)| *v).sum();
        let enc_sum = t.encircle(0i64, |v| *v, |a, b| a + b);
        assert_eq!(enc_sum, serial_sum, "sum, n={n}");

        let serial_min = t.iter().map(|(_, v)| *v).min().unwrap();
        let enc_min = t.encircle(i64::MAX, |v| *v, |a, b| a.min(b));
        assert_eq!(enc_min, serial_min, "min, n={n}");

        // the floor law (encircle_iff): the reduce of a non-negative residual is 0 iff every entry
        // is at its floor. Here: count entries whose value is negative — 0 iff none are.
        let neg = t.encircle(0i64, |v| (*v < 0) as i64, |a, b| a + b);
        assert_eq!(neg, 0, "no negative values ⇒ the residual floor is 0");
    }
}

#[test]
fn encircle_empty_is_identity() {
    let t: Table<u64, i64> = Table::new();
    assert_eq!(t.encircle(0i64, |v| *v, |a, b| a + b), 0); // the cone: empty reduces to identity
    assert_eq!(t.encircle_floor(|v: &i64| *v), None); // no surface ⇒ no seam
}

/// `encircle_floor` returns the entry at the floor — the seam. It must equal a serial argmin over the
/// same entries, deterministically (the unique floor, lower slot breaking ties).
#[test]
fn encircle_floor_localizes_the_seam() {
    for n in [1000usize, 200_000] {
        let mut t: Table<u64, i64> = Table::with_capacity(n);
        for i in 0..n as u64 {
            // a single planted minimum at key `n/2` (the seam), everything else strictly larger.
            let v = if i == n as u64 / 2 {
                -999
            } else {
                (i % 500 + 1) as i64
            };
            t.add(i, v);
        }
        let (&k, &v) = t.encircle_floor(|v: &i64| *v).unwrap();
        assert_eq!((k, v), (n as u64 / 2, -999), "seam found at n={n}");

        // agrees with a serial argmin (min value, then min key) on scrambled values.
        let mut t2: Table<u64, i64> = Table::with_capacity(n);
        for i in 0..n as u64 {
            t2.add(i, (i.wrapping_mul(2654435761) % 9973) as i64);
        }
        let serial = t2.iter().map(|(k, v)| (*v, *k)).min().unwrap(); // (value, key)
        let (&k, &v) = t2.encircle_floor(|v: &i64| *v).unwrap();
        assert_eq!((v, k), serial, "encircle_floor == serial argmin at n={n}");
    }
}
