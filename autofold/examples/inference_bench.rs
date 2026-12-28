//! Replays an existing local AutoUnit artifact and TSV classification fixture.
//! No model trained, no model corpus published, no external calls.
use autofold::{AutoUnit, Decision};
use std::{fs, hint::black_box, time::Instant};
fn load(path: &str) -> Vec<(usize, String)> {
    fs::read_to_string(path)
        .expect("TSV")
        .lines()
        .map(|line| {
            let (class, text) = line.split_once('\t').expect("class TAB text");
            (class.parse().expect("integer class"), text.to_owned())
        })
        .collect()
}
fn fingerprint(hash: &mut u64, value: u64) {
    *hash = (*hash ^ value).wrapping_mul(0x100000001b3);
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert!(args.len() >= 4, "artifact fixture name [repeats]");
    let bytes = fs::read(&args[1]).expect("artifact");
    let rows = load(&args[2]);
    assert!(!rows.is_empty());
    let repeats: usize = args
        .get(4)
        .map(|s| s.parse().expect("repeats"))
        .unwrap_or(200);
    let t = Instant::now();
    let unit = AutoUnit::from_bytes(&bytes).expect("model");
    let load_ns = t.elapsed().as_nanos();
    let t = Instant::now();
    let first = black_box(unit.decide(&rows[0].1));
    let first_ns = t.elapsed().as_nanos();
    black_box(first);
    let mut fingerprint_value = 0xcbf29ce484222325;
    let mut admitted = 0;
    let mut correct = 0;
    for (class, text) in &rows {
        match unit.decide(text) {
            Decision::FastPath { class: p, proba } => {
                admitted += 1;
                correct += usize::from(p == *class);
                fingerprint(&mut fingerprint_value, p as u64);
                fingerprint(&mut fingerprint_value, proba.to_bits());
            }
            Decision::Deopt => fingerprint(&mut fingerprint_value, u64::MAX),
            _ => panic!("unexpected readout"),
        }
        if let Some(probas) = unit.probabilities(text) {
            for p in probas {
                fingerprint(&mut fingerprint_value, p.to_bits());
            }
        }
    }
    let mut elapsed = Vec::new();
    let mut guard_times = Vec::new();
    let mut single_times = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        for _ in 0..repeats {
            for (_, text) in &rows {
                black_box(unit.decide(black_box(text)));
            }
        }
        elapsed.push(t.elapsed().as_secs_f64() * 1e9 / (repeats * rows.len()) as f64);
        let t = Instant::now();
        for _ in 0..repeats {
            for (_, text) in &rows {
                black_box(
                    unit.guard()
                        .admits(&autofold::guard::Sketch::of(black_box(text))),
                );
            }
        }
        guard_times.push(t.elapsed().as_secs_f64() * 1e9 / (repeats * rows.len()) as f64);
        for (_, text) in &rows {
            let t = Instant::now();
            black_box(unit.decide(black_box(text)));
            single_times.push(t.elapsed().as_nanos());
        }
    }
    elapsed.sort_by(f64::total_cmp);
    guard_times.sort_by(f64::total_cmp);
    single_times.sort_unstable();
    let rss_kib = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .map(str::to_owned)
        })
        .unwrap_or("unknown".into());
    println!("rss_kib={rss_kib}");
    println!("{} n={} artifact={} admitted={} correct={} fingerprint={:016x} load_ns={} first_ns={} batch_median_ns={:.1} throughput_rps={:.1} guard_median_ns={:.1} single_p50_ns={} single_p95_ns={}",
       args[3],rows.len(),bytes.len(),admitted,correct,fingerprint_value,load_ns, first_ns,elapsed[3],1e9/elapsed[3],guard_times[3],single_times[single_times.len()/2],single_times[(single_times.len()-1)*95/100]);
}
