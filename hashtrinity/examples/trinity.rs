//! The read trinity in one screen: map / sweep / encircle.
//!   cargo run --release --example trinity

use hashtrinity::FoldExt;

fn main() {
    // BUILD (the fold): count word frequencies straight from a stream — no `for … entry()` loop.
    let text = "the cat sat on the mat the cat ran";
    let freq = text.split_whitespace().count_by(|w| w);
    println!("built a {}-key counter from a stream", freq.len());

    // ── map (B): read one key at its coordinate ──
    println!("\nmap    — freq[\"the\"] = {}", freq.count(&"the")); // absent reads 0, no Option

    // ── sweep (B/U): read a stream of keys, the table owns the iteration ──
    let words = ["the", "cat", "dog"];
    let hits = freq.get_all(&words); // pipelined + across cores; parallel where it pays
    println!(
        "sweep  — get_all({:?}) = {:?}",
        words,
        hits.iter().map(|v| v.copied()).collect::<Vec<_>>()
    );

    // ── encircle (NB): reduce the whole surface — the verb a point-lookup container lacks ──
    let total: i64 = freq.encircle(0, |v| *v, |a, b| a + b); // parallel surface reduce
    println!("encircle — total word count      = {total}");
    if let Some((&w, &c)) = freq.encircle_floor(|v: &i64| -*v) {
        // the floor of −count is the MAX count: find the seam (the most frequent word)
        println!("encircle — the seam (most frequent) = {w:?} ×{c}");
    }
}
