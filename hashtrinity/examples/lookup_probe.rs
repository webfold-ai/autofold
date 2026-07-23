use hashbrown::HashMap as HbMap;
use hashtrinity::Table;
use std::hint::black_box;

fn main() {
    let backend = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "substrate".to_owned());
    let n = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000usize);
    let reps = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_000usize);

    let keys: Vec<String> = (0..n)
        .map(|i| format!("key-{i:08}-{}", i.wrapping_mul(2654435761)))
        .collect();
    let ks: Vec<&str> = keys.iter().map(String::as_str).collect();

    match backend.as_str() {
        "substrate" | "trinity" => {
            let mut map: Table<&str, i64> = Table::with_capacity(n);
            for &k in &ks {
                map.add(k, 1);
            }
            let mut total = 0i64;
            for _ in 0..reps {
                let mut s = 0i64;
                for &k in &ks {
                    s += map.get(&k).copied().unwrap_or(0);
                }
                total = total.wrapping_add(black_box(s));
            }
            black_box(total);
        }
        "hashbrown" | "hb" => {
            let mut map: HbMap<&str, i64> = HbMap::with_capacity(n);
            for &k in &ks {
                *map.entry(k).or_insert(0) += 1;
            }
            let mut total = 0i64;
            for _ in 0..reps {
                let mut s = 0i64;
                for &k in &ks {
                    s += map.get(k).copied().unwrap_or(0);
                }
                total = total.wrapping_add(black_box(s));
            }
            black_box(total);
        }
        // ── the Being side: coordinate (u64) keys — a decryptor exists (one_half_decides),
        //    so identity is the coordinate itself, no opaque degree-2 compare. ──
        "coord" | "coord-trinity" => {
            let cs: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(2654435761)).collect();
            // the real coordinate path: CoordMap = Regen (key regenerates from the address, no tag
            // line, scalar single-read get).
            let mut map: hashtrinity::CoordMap<u64, i64> = Table::coordinate_with_capacity(n);
            for &c in &cs {
                map.add(c, 1);
            }
            let mut total = 0i64;
            for _ in 0..reps {
                let mut s = 0i64;
                for &c in &cs {
                    s += map.get(&c).copied().unwrap_or(0);
                }
                total = total.wrapping_add(black_box(s));
            }
            black_box(total);
        }
        "coord-hb" => {
            let cs: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(2654435761)).collect();
            let mut map: HbMap<u64, i64> = HbMap::with_capacity(n);
            for &c in &cs {
                *map.entry(c).or_insert(0) += 1;
            }
            let mut total = 0i64;
            for _ in 0..reps {
                let mut s = 0i64;
                for &c in &cs {
                    s += map.get(&c).copied().unwrap_or(0);
                }
                total = total.wrapping_add(black_box(s));
            }
            black_box(total);
        }
        other => {
            eprintln!("unknown backend {other}; use substrate|hashbrown|coord|coord-hb");
            std::process::exit(2);
        }
    }
}
