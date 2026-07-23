//! Real-world secret-scanner shapes (lit-prefix + class + quantifier) — span parity vs `regex`.

fn spans(pat: &str, hay: &str) -> Vec<(usize, usize)> {
    tregex::Regex::new(pat).unwrap().find_iter(hay.as_bytes()).iter().map(|m| (m.start, m.end)).collect()
}
fn re(pat: &str, hay: &str) -> Vec<(usize, usize)> {
    regex::Regex::new(pat).unwrap().find_iter(hay).map(|m| (m.start(), m.end())).collect()
}
#[test]
fn lit_prefix_class_quant() {
    for (p, h) in [
        (r"sk-ant-[A-Za-z0-9\-]{20,}", "x sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAA y"),
        (r"\bgithub_pat_[A-Za-z0-9_]{20,}", "t github_pat_AAAAAAAAAAAAAAAAAAAAAAAA z"),
        (r"\bAIza[0-9A-Za-z\-_]{20,}\b", "k AIzaAAAAAAAAAAAAAAAAAAAAAAA end"),
    ] {
        assert_eq!(spans(p, h), re(p, h), "pattern {p}");
    }
}
