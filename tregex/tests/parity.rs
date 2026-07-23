//! tregex (write regex syntax, run on the membership engine) vs the real `regex` crate — span
//! parity. Byte-exact `find_iter` spans are the gate before any speed claim.

fn spans_regex(pat: &str, hay: &str) -> Vec<(usize, usize)> {
    let re = regex::Regex::new(pat).unwrap();
    re.find_iter(hay).map(|m| (m.start(), m.end())).collect()
}
fn spans_tregex(pat: &str, hay: &str) -> Vec<(usize, usize)> {
    let re = tregex::Regex::new(pat).unwrap();
    re.find_iter(hay.as_bytes()).iter().map(|m| (m.start, m.end)).collect()
}

fn check(pat: &str, hay: &str) {
    let a = spans_regex(pat, hay);
    let b = spans_tregex(pat, hay);
    assert_eq!(a, b, "\npattern: {pat}\ninput:   {hay:?}\nregex:  {a:?}\ntregex: {b:?}");
}

#[test]
fn literal_alternation() {
    check("(sk-ant-|ghp_|AKIA|password)", "see sk-ant-xyz and ghp_abc then AKIA123 password!");
    check("error|warning|fatal", "log: warning here, then fatal, no error?");
}

#[test]
fn digit_runs() {
    check(r"\d{6,18}", "id 123456 and 12345 (too short) and 123456789012345678901 long");
    check(r"\b\d{6,18}\b", "tfn 123456789 abn 12345678901 x99999");
}

#[test]
fn classes_and_quantifiers() {
    check(r"[a-f0-9]{32}", "md5 d41d8cd98f00b204e9800998ecf8427e end");
    check(r"[A-Za-z0-9]{20,}", "tok A8fK2mZqW9xL4nP7vR3tY6bH1cQ short ab");
    check(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", "host 10.0.63.43 and 192.168.1.1 bad 1.2.3");
}

#[test]
fn word_and_anchor() {
    check(r"\d{3}-\d{4}", "call 555-1234 or 5551234 nope");
    check(r"[A-Z]\w+", "Hello World foo Bar");
}

#[test]
fn dotted_and_escape() {
    check(r"a\.b", "a.b axb a.b");
    check(r"\w+@\w+", "to alice@example bob@host x@y");
}
