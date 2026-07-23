//! PII detector using CountLM as the prose model — a fork of countlm for PII detection.
//!
//! One operation: train a CountLM on non-PII text (the fold, one pass).
//! Inference: for each byte, the CountLM predicts the next-byte distribution.
//! PII = bytes where the true byte has low probability (high bits/byte = high surprise).
//! PII spans = runs of high-surprise bytes. Type = secondary read on the span content.
//!
//! This is `Song/Count.lean` (the model IS a count seed) + `Song/Predict.lean`
//! (backoff/Kneser-Ney read) applied to PII detection.
//!
//! Build: cargo build --release -p autofold --example pii_countlm
//! Run:  cat input.txt | ./target/release/examples/pii_countlm

use modelfold::CountLM;
use std::io::{self, BufRead};
use std::time::Instant;

/// Type a flagged PII span by its content — a secondary hashmap GET.
fn type_span(text: &str, start: usize, end: usize) -> (&'static str, f64) {
    let span = &text[start..end];
    let lower = span.to_ascii_lowercase();

    // Email: contains @ with domain dot
    if span.contains('@') && span.contains('.') && span.find('@').map(|i| span[i..].contains('.')).unwrap_or(false) {
        return ("private_email", 0.95);
    }
    // URL
    if span.starts_with("http://") || span.starts_with("https://") || span.starts_with("www.") {
        return ("private_url", 0.9);
    }
    // Phone: starts with + or has 7+ digits
    let digit_count = span.chars().filter(|c| c.is_ascii_digit()).count();
    if span.starts_with('+') && digit_count >= 7 {
        return ("private_phone", 0.85);
    }
    if digit_count >= 7 && span.contains(|c: char| c == ' ' || c == '-' || c == '.' || c == '(' || c == ')') {
        return ("private_phone", 0.8);
    }
    // Date pattern
    if span.len() >= 8 {
        let parts: Vec<&str> = span.split(|c: char| c == '-' || c == '/').collect();
        if parts.len() == 3 {
            if parts[0].len() == 4 && parts[1].len() <= 2 && parts[2].len() <= 2
                && parts[0].chars().all(|c| c.is_ascii_digit())
                && parts[1].chars().all(|c| c.is_ascii_digit())
                && parts[2].chars().all(|c| c.is_ascii_digit()) {
                return ("private_date", 0.9);
            }
        }
    }
    // Username/handle: @username
    if span.starts_with('@') && span.len() >= 2 && span[1..].chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.') {
        return ("private_handle", 0.9);
    }
    // Channel: #channel
    if span.starts_with('#') && span.len() >= 2 {
        return ("private_channel", 0.9);
    }
    // Two-or-more capitalized words -> person name
    let words: Vec<&str> = span.split_whitespace().collect();
    if words.len() >= 2 && words.iter().all(|w| {
        w.len() >= 2 && w.starts_with(|c: char| c.is_uppercase()) && w[1..].chars().all(|c| c.is_ascii_lowercase() || c == '\'')
    }) {
        return ("private_person", 0.85);
    }
    // Credit card: 13-19 digits Luhn-valid
    let digits: String = span.chars().filter(|c| c.is_ascii_digit()).collect();
    if (13..=19).contains(&digits.len()) && luhn_check(&digits) {
        return ("secret", 1.0);
    }
    // IP address
    let ip_parts: Vec<&str> = span.split('.').collect();
    if ip_parts.len() == 4 && ip_parts.iter().all(|p| p.len() <= 3 && p.chars().all(|c| c.is_ascii_digit())) {
        return ("private_id", 0.85);
    }
    // SSN
    if digits.len() == 9 && span.len() == 11 && span.chars().filter(|c| *c == '-').count() == 2 {
        return ("private_id", 0.9);
    }
    // High entropy (mixed case + digits + special, 12+ chars) -> secret
    let has_upper = span.chars().any(|c| c.is_uppercase());
    let has_lower = span.chars().any(|c| c.is_lowercase());
    let has_digit = span.chars().any(|c| c.is_ascii_digit());
    let has_special = span.chars().any(|c| !c.is_alphanumeric() && !c.is_whitespace());
    if has_upper && has_lower && has_digit && span.len() >= 12 {
        return ("secret", 0.7);
    }
    if has_upper && has_digit && span.len() >= 16 {
        return ("secret", 0.7);
    }
    // Sensitive keywords
    if lower.contains("hiv") || lower.contains("aids") || lower.contains("diagnosis")
        || lower.contains("patient") || lower.contains("hiv antibody")
        || lower.contains("orientation") || lower.contains("protected health") {
        return ("private_sensitive", 0.85);
    }
    // Address indicators
    if words.iter().any(|w| {
        let wl = w.to_ascii_lowercase();
        matches!(wl.as_str(), "street" | "avenue" | "road" | "drive" | "lane" | "blvd" | "court")
    }) {
        return ("private_address", 0.8);
    }
    // Fallback: SECRET for high-entropy runs
    ("secret", 0.6)
}

fn luhn_check(digits: &str) -> bool {
    let mut sum = 0i64;
    let mut alternate = false;
    for c in digits.chars().rev() {
        let n = match c.to_digit(10) { Some(d) => d as i64, None => return false };
        if alternate {
            let d = n * 2;
            sum += d % 10 + d / 10;
        } else {
            sum += n;
        }
        alternate = !alternate;
    }
    sum % 10 == 0
}

fn main() {
    // Phase 1: Build the prose model from stdin (all text collected first, folded once)
    let mut lines: Vec<String> = Vec::new();
    for line in io::stdin().lock().lines() {
        match line {
            Ok(l) if !l.is_empty() => lines.push(l),
            _ => continue,
        }
    }
    if lines.is_empty() { return; }

    // Train the CountLM on ALL input (the fold, one pass — Song/Count.lean teach)
    let t0 = Instant::now();
    let mut lm = CountLM::new(6);  // order 6 captures domain-relevant prefixes
    for line in &lines {
        lm.fold(line.as_bytes());
    }
    let reader = lm.reader();
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Phase 2: Detect PII in each line using the CountLM as prose model
    // PII = bytes where prediction probability is low (high bits/byte)
    let threshold_bits = 6.0;  // bits/byte above this = high surprise = PII
    let min_run = 3;           // minimum PII span length

    let mut total_spans = 0usize;
    let t0 = Instant::now();

    for text in &lines {
        let bytes = text.as_bytes();
        if bytes.len() <= 6 { continue; }

        // Compute per-byte bits: how surprising is each byte given its context?
        let mut bits_per_byte = Vec::with_capacity(bytes.len());
        for i in 0..bytes.len() {
            if i < 6 {
                bits_per_byte.push((i, 0.0));
                continue;
            }
            let ctx = &bytes[i - 6..i];
            let dist = reader.dist(ctx);
            let total: f64 = dist.iter().sum::<f64>().max(1e-30);
            let prob = (dist[bytes[i] as usize] / total).max(1e-30);
            bits_per_byte.push((i, -prob.log2()));
        }

        // Find runs of high-surprise bytes (PII = ¬prose)
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut run_start: Option<usize> = None;

        for &(pos, bits) in &bits_per_byte {
            if bits > threshold_bits {
                if run_start.is_none() { run_start = Some(pos); }
            } else if let Some(start) = run_start.take() {
                if pos - start >= min_run { runs.push((start, pos)); }
            }
        }
        if let Some(start) = run_start {
            if bytes.len() - start >= min_run { runs.push((start, bytes.len())); }
        }

        // Type each run and emit
        for (s, e) in runs {
            let (label, score) = type_span(text, s, e);
            if label != "secret" || score > 0.0 {
                println!("{{\"start\":{s},\"end\":{e},\"entity_type\":\"{label}\",\"score\":{score:.2},\"text\":\"{}\"}}",
                    text[s..e].escape_default());
                total_spans += 1;
            }
        }
    }

    let eval_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!("CountLM PII: train={train_ms:.1}ms eval={eval_ms:.1}ms spans={total_spans} lines={}", lines.len());
}
