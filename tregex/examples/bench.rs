//! The competition, measured. Three-way multi-pattern: the membership face vs the transition-face
//! DFA vs aho-corasick (the standard multi-pattern tool) — correctness parity asserted before any
//! speed number. Then the drop-in: write `regex` syntax, run on tregex, vs the `regex` crate, on
//! the same `find_iter` task with byte-exact match counts.
//!
//! Usage: `cargo run --release --example bench -- [corpus.txt]`  (default /tmp/big.txt)

use aho_corasick::{AhoCorasick, AhoCorasickKind, MatchKind};
use std::hint::black_box;
use std::time::Instant;
use tregex::mem::{Dfa, MemMatch};

/// A deterministic corpus in the realistic SCAN regime: random lowercase-alpha filler tokens (which
/// essentially never match the patterns by chance), with the real keyword-patterns at English-natural
/// frequency and the secret prefixes / digit runs injected RARELY — so matches are needles in a
/// haystack and the prefilter, not the match-emit path, is what the throughput measures. Fixed-seed
/// splitmix64 → same bytes every run, the precondition for a trustworthy number.
fn gen_corpus(target: usize) -> Vec<u8> {
    const KEYWORDS: &[&str] = &["the", "and", "for", "that", "with", "this", "from", "have", "system", "token"];
    const SECRETS: &[&str] = &[
        "sk-ant-api03-XQ7", "ghp_aB3kZ9mP", "AKIA1234567890ABCD", "AIzaSyD-xyz123",
        "xoxb-1111-2222", "-----BEGIN RSA", "eyJhbGciOi", "Bearer abc123",
    ];
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut next = move || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(target + 64);
    while out.len() < target {
        let r = next();
        match r % 1000 {
            0 => out.extend_from_slice(SECRETS[(r >> 10) as usize % SECRETS.len()].as_bytes()),
            1..=4 => {
                // a digit run of length 4..22 (exercises \d{6,18} both in- and out-of-range)
                let len = 4 + (r >> 10) % 18;
                for _ in 0..len {
                    out.push(b'0' + (next() % 10) as u8);
                }
            }
            5..=80 => out.extend_from_slice(KEYWORDS[(r >> 10) as usize % KEYWORDS.len()].as_bytes()),
            _ => {
                // random alpha filler token, length 3..11 — match the patterns only by chance (~0)
                let len = 3 + (r >> 10) % 9;
                for _ in 0..len {
                    out.push(b'a' + (next() % 26) as u8);
                }
            }
        }
        out.push(b' ');
    }
    out
}

fn best<F: FnMut() -> usize>(reps: usize, mut f: F) -> (f64, usize) {
    let mut b = f64::MAX;
    let mut last = 0;
    for _ in 0..reps {
        let t = Instant::now();
        last = black_box(f());
        let dt = t.elapsed().as_secs_f64();
        if dt < b {
            b = dt;
        }
    }
    (b, last)
}

fn main() {
    let patterns: Vec<&[u8]> = vec![
        // secret / credential prefixes
        b"sk-ant-", b"sk-", b"ghp_", b"gho_", b"ghs_", b"AKIA", b"ASIA", b"AIza", b"ya29.",
        b"xoxb-", b"xoxp-", b"glpat-", b"AccountKey=", b"-----BEGIN", b"BEGIN RSA", b"eyJ",
        b"private_key", b"client_secret", b"api_key", b"apikey", b"password", b"secret",
        b"token", b"Authorization", b"Bearer ",
        // ordinary keywords (so the corpus actually triggers matches — a real multi-pattern load)
        b"the", b"and", b"for", b"that", b"with", b"this", b"from", b"have", b"information",
        b"request", b"operator", b"recorded", b"following", b"before", b"change", b"applied",
        b"river", b"market", b"system", b"children",
    ];
    let pstr: Vec<&str> = patterns.iter().map(|p| std::str::from_utf8(p).unwrap()).collect();

    // Reproducible by default: a deterministic 16 MB corpus (fixed-seed PRNG over a word list,
    // with the secret prefixes + digit runs injected at a realistic density) so every run measures
    // the SAME haystack. Pass a path to bench a real corpus instead.
    let (hay, src) = match std::env::args().nth(1) {
        Some(path) => {
            let h = std::fs::read(&path).unwrap_or_else(|_| panic!("corpus not found: {path}"));
            (h, path)
        }
        None => (gen_corpus(16 << 20), "synthetic (deterministic)".to_string()),
    };
    let mb = hay.len() as f64 / 1e6;
    println!("corpus: {:.1} MB ({})   patterns: {}", mb, src, patterns.len());

    let dfa = Dfa::build(&patterns);
    let mem = MemMatch::build(&patterns);
    let ac_default = AhoCorasick::new(&pstr).unwrap();
    let ac_dfa = AhoCorasick::builder()
        .kind(Some(AhoCorasickKind::DFA))
        .match_kind(MatchKind::Standard)
        .build(&pstr)
        .unwrap();
    println!("trinity DFA states: {}   membership patterns: {}", dfa.num_states(), mem.npat);

    // ---- correctness parity: overlapping match count, all three ----
    let trinity_n = dfa.count(&hay);
    let mem_n = mem.count(&hay);
    let ac_over_n = ac_default.find_overlapping_iter(&hay).count();
    println!(
        "matches (overlapping): DFA={}  membership={}  aho-corasick={}  {}",
        trinity_n, mem_n, ac_over_n,
        if trinity_n == ac_over_n && mem_n == ac_over_n { "PARITY ✓" } else { "MISMATCH ✗" }
    );

    // ---- throughput ----
    let (t_mem, _) = best(20, || mem.count(black_box(hay.as_slice())));
    let (t_tri, _) = best(20, || dfa.count(black_box(hay.as_slice())));
    let (t_acd, _) = best(20, || ac_default.find_overlapping_iter(black_box(hay.as_slice())).count());
    let (t_acdfa, _) = best(20, || ac_dfa.find_overlapping_iter(black_box(hay.as_slice())).count());

    let alt = format!("({})", pstr.iter().map(|p| regex::escape(p)).collect::<Vec<_>>().join("|"));
    let re = regex::bytes::Regex::new(&alt).unwrap();
    let (t_re, re_n) = best(20, || re.find_iter(black_box(hay.as_slice())).count());

    println!("\n engine                              |   MB/s  | note");
    println!("-------------------------------------|---------|------------------------------");
    println!(" trinity MEMBERSHIP (zero-dep)        | {:7.0} | stateless: 1 window load + 1 GET/byte, pipelines", mb / t_mem);
    println!(" trinity DFA (zero-dep)               | {:7.0} | stateful transition (the re-scan), serial", mb / t_tri);
    println!(" aho-corasick (default)               | {:7.0} | overlapping (the standard tool)", mb / t_acd);
    println!(" aho-corasick (DFA mode)              | {:7.0} | overlapping, flat table", mb / t_acdfa);
    println!(" regex crate (alternation)            | {:7.0} | leftmost ({} matches, easier count)", mb / t_re, re_n);

    // ---- DROP-IN: write regex syntax, run on tregex vs the regex crate ----
    let lit_pat = format!("({})", pstr.iter().map(|p| regex::escape(p)).collect::<Vec<_>>().join("|"));
    let tre_lit = tregex::Regex::new(&lit_pat).unwrap();
    let re_lit = regex::bytes::Regex::new(&lit_pat).unwrap();
    let n_tre = tre_lit.find_iter(&hay).len();
    let n_re = re_lit.find_iter(&hay).count();
    let (tt_lit, _) = best(20, || black_box(tre_lit.find_iter(black_box(hay.as_slice())).len()));
    let (tr_lit, _) = best(20, || re_lit.find_iter(black_box(hay.as_slice())).count());

    let mixed_pat = format!("({})", pstr.join("|"));
    let tre_mixed = tregex::Regex::new(&mixed_pat).unwrap();
    let re_mixed = regex::bytes::Regex::new(&mixed_pat).unwrap();
    let nm_tre = tre_mixed.find_iter(&hay).len();
    let nm_re = re_mixed.find_iter(&hay).count();
    let (tt_m, _) = best(20, || black_box(tre_mixed.find_iter(black_box(hay.as_slice())).len()));
    let (tr_m, _) = best(20, || re_mixed.find_iter(black_box(hay.as_slice())).count());

    let dpat = r"\d{6,18}";
    let tre_d = tregex::Regex::new(dpat).unwrap();
    let re_d = regex::bytes::Regex::new(dpat).unwrap();
    let nd_tre = tre_d.find_iter(&hay).len();
    let nd_re = re_d.find_iter(&hay).count();
    let (tt_d, _) = best(20, || black_box(tre_d.find_iter(black_box(hay.as_slice())).len()));
    let (tr_d, _) = best(20, || re_d.find_iter(black_box(hay.as_slice())).count());

    println!("\n DROP-IN: write `regex` syntax, run on tregex (same find_iter task)");
    println!(" pattern            | tregex MB/s | regex MB/s | matches (tregex/regex)");
    println!("--------------------|-------------|------------|-----------------------");
    println!(" {:18} | {:11.0} | {:10.0} | {}/{} {}", "(literal alt)", mb / tt_lit, mb / tr_lit, n_tre, n_re,
        if n_tre == n_re { "✓" } else { "✗" });
    println!(" {:18} | {:11.0} | {:10.0} | {}/{} {}", "(mixed: lit+'.')", mb / tt_m, mb / tr_m, nm_tre, nm_re,
        if nm_tre == nm_re { "✓" } else { "✗" });
    println!(" {:18} | {:11.0} | {:10.0} | {}/{} {}", dpat, mb / tt_d, mb / tr_d, nd_tre, nd_re,
        if nd_tre == nd_re { "✓" } else { "✗" });
}
