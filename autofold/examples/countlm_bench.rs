//! DualEngine benchmark — compare against psy-6.9m on its own task and open-domain.
//!
//! Produces the comparison table from PSY_COMPARISON.md §structural-boundary.
//!
//! Run: cargo run --release --example countlm_bench -p autofold

use autofold::{ConsensusVerdict, DistillConfig, DualEngine, Witness};
use modelfold::CountLM;
use std::time::Instant;

fn load_tsv(path: &str) -> Vec<Witness> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| { eprintln!("read {path}: {e}"); std::process::exit(1); })
        .lines()
        .filter_map(|l| {
            let (c, t) = l.split_once('\t')?;
            Some(Witness { text: t.to_string(), class: c.trim().parse().ok()? })
        })
        .collect()
}

/// 3-class structured routing — 150 templates per class with noise.
fn structured_corpus() -> (Vec<Witness>, Vec<Witness>) {
    let bases: [(usize, Vec<&str>); 3] = [
        (0, vec![
            "why was I charged twice for my subscription this month please fix billing",
            "my invoice shows the wrong amount overcharged on last payment",
            "I want a refund on my recent purchase the charge is incorrect",
            "the credit card on file is being billed the wrong number",
            "my account shows a double charge for the annual plan please reverse",
            "can you update my billing cycle from monthly to yearly",
            "I was charged after cancelling my subscription refund immediately",
            "my payment failed three times but the charge still went through",
            "the invoice line items do not match my actual usage this month",
            "please issue a credit for the duplicate transaction on my account",
        ]),
        (1, vec![
            "the app crashes every time I open the settings page on android",
            "clicking save throws an unexpected error and loses all my changes",
            "the page is completely broken on mobile nothing loads at all",
            "getting a 500 internal server error whenever I try to upload files",
            "the login screen loops forever after entering correct credentials",
            "dark mode makes text invisible on the dashboard page",
            "export to PDF produces a blank document with no data",
            "search returns no results even when I type exact ticket numbers",
            "the notification bell shows 99 plus but no new notifications exist",
            "attachments fail to download with network error on every file type",
        ]),
        (2, vec![
            "it would be great if you added dark mode support to the web app",
            "please add the ability to export reports as CSV or Excel",
            "can you add a keyboard shortcut for global search across pages",
            "requesting support for two factor authentication on login",
            "would love an API endpoint for bulk updating ticket status",
            "please add email notifications when someone mentions me in a thread",
            "can you support SSO login with Google and Microsoft accounts",
            "add a calendar view for upcoming deadlines and reminders",
            "please implement version history for documents and restore previous",
            "would like a merge request template for our gitlab integration",
        ]),
    ];
    let mut rng: u64 = 0xcafe;
    let mut next = || { rng = rng.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(0x60bee2bee120fc15); (rng >> 32) as u32 };
    let mut train = Vec::new();
    let mut test = Vec::new();
    for (cls, templates) in &bases {
        for i in 0..200 {
            let base = templates[i % templates.len()];
            let mut words: Vec<&str> = base.split_whitespace().collect();
            for _ in 0..3 { let a = (next() as usize) % words.len(); let b = (next() as usize) % words.len(); words.swap(a, b); }
            let text = format!("tid_{} {}", next() % 10000, words.join(" "));
            let w = Witness { text, class: *cls };
            if i < 150 { train.push(w); } else { test.push(w); }
        }
    }
    (train, test)
}

/// 7-class open-domain — shared vocabulary makes it hard for pure n-gram matching.
fn opendomain_corpus() -> (Vec<Witness>, Vec<Witness>) {
    let templates: [(usize, Vec<&str>); 7] = [
        (0, vec![
            "patient presents with acute chest pain radiating to left arm bp elevated troponin positive",
            "follow up visit hypertension medication adjusted dosage increased monitor at home",
            "pediatric wellness check vaccination up to date growth normal no issues",
            "radiology report reveals moderate disc herniation recommend physical therapy",
            "discharge summary pneumonia treated antibiotics improved clinically stable",
        ]),
        (1, vec![
            "aws access key exposed in terraform configuration file public repository",
            "s3 bucket policy grants public read write access accidental misconfiguration",
            "ec2 instance launched with security group allowing inbound ssh from anywhere",
            "iam user granted administrator policies without justification audit finding",
            "lambda environment variables contain database credentials in plaintext",
        ]),
        (2, vec![
            "exploit code targeting buffer overflow vulnerability requires no authentication",
            "reverse shell payload executed via command injection in web application",
            "metasploit module leverages known smb vulnerability for remote code execution",
            "sql injection bypass login page with crafted payload authentication evasion",
            "local privilege escalation via race condition in kernel driver arbitrary write",
        ]),
        (3, vec![
            "urgent action required your account has been compromised click to verify now",
            "dear customer suspicious activity detected on your account login immediately",
            "congratulations winner prize claim enter credentials gift card reward free",
            "invoice payment due within 24 hours avoid suspension urgent attached please",
            "password expiration today click secure link to maintain your account access",
        ]),
        (4, vec![
            "cve identifier with cvss score critical remote code execution vulnerability reported",
            "cross site scripting found in admin panel requiring authenticated attacker session",
            "information disclosure via error message exposing internal database schema details",
            "denial of service via malformed network packet causing infinite processing loop",
            "privilege escalation bug in kernel module allowing local attacker full access",
        ]),
        (5, vec![
            "quarterly earnings report shows revenue growth operating margin expansion strong",
            "balance sheet total assets increased liabilities stable equity positive trend",
            "income statement net income exceeded analyst expectations guidance raised",
            "annual report highlights strategic acquisitions market share gains momentum",
            "financial projections indicate continued growth sustainable margins target met",
        ]),
        (6, vec![
            "employee handbook updated vacation policy accrual rate benefits review process",
            "code of conduct compliance mandatory training deadline all staff completion",
            "remote work policy revision manager approval required two days per week allowed",
            "anti harassment policy zero tolerance complaint procedure investigation timeline",
            "dress code revision business casual attire client meetings smart casual office",
        ]),
    ];
    let mut rng: u64 = 0xdead;
    let mut next = || { rng = rng.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(0x60bee2bee120fc15); (rng >> 32) as u32 };
    let mut train = Vec::new();
    let mut test = Vec::new();
    for (cls, tpls) in &templates {
        for i in 0..200 {
            let base = tpls[i % tpls.len()];
            let mut words: Vec<&str> = base.split_whitespace().collect();
            // Inject shared vocabulary (10% of words from other classes) so n-grams overlap
            for _ in 0..(words.len() / 5) {
                let other_cls = (next() as usize) % templates.len();
                let o = &templates[other_cls].1;
                let other = o[(next() as usize) % o.len()];
                let ow: Vec<&str> = other.split_whitespace().collect();
                let pos = (next() as usize) % words.len();
                words[pos] = ow[(next() as usize) % ow.len()];
            }
            let text = format!("doc_{}", words.join(" "));
            let w = Witness { text, class: *cls };
            if i < 150 { train.push(w); } else { test.push(w); }
        }
    }
    (train, test)
}

fn run_eval(name: &str, engine: &DualEngine, test: &[Witness]) {
    println!("\n=== {} ===", name);
    println!("  test={}, classes={}",
        test.len(), engine.n_classes());

    let n = test.len();
    let mut clm_correct = 0usize;
    let mut gbm_correct = 0usize;
    let mut certain = 0usize;
    let mut certain_correct = 0usize;
    let mut flagged = 0usize;
    let mut flagged_correct_clm = 0usize;
    let mut deopt = 0usize;

    let t_eval = Instant::now();
    for w in test {
        let clm = engine.accumulate(&w.text);
        if clm == w.class { clm_correct += 1; }
        match engine.decide(&w.text) {
            ConsensusVerdict::Certain { class, .. } => {
                certain += 1;
                if class == w.class { certain_correct += 1; }
            }
            ConsensusVerdict::Flagged { countlm_class, .. } => {
                flagged += 1;
                if countlm_class == w.class { flagged_correct_clm += 1; }
            }
            ConsensusVerdict::Deopt => { deopt += 1; }
        }
        // GBM alone count: fastpath = gbm answer
        match engine.decide(&w.text) {
            ConsensusVerdict::Certain { class: g, .. } | ConsensusVerdict::Flagged { gbm_class: g, .. } => {
                if g == w.class { gbm_correct += 1; }
            }
            ConsensusVerdict::Deopt => {}
        }
    }
    let ms = t_eval.elapsed().as_secs_f64() * 1e3;

    let pct = |correct: usize, total: usize| -> String {
        if total == 0 { "N/A".to_string() }
        else { format!("{:.1}%", 100.0 * correct as f64 / total as f64) }
    };

    let overall = match flagged > 0 {
        true => certain_correct + flagged_correct_clm,
        false => certain_correct,
    };
    let overall_acc = if n > 0 { 100.0 * overall as f64 / n as f64 } else { 0.0 };

    println!("  CountLM alone:               {} ({}/{})", pct(clm_correct, n), clm_correct, n);
    println!("  GBM alone (on admitted):      {} ({}/{})", pct(gbm_correct, n - deopt), gbm_correct, n - deopt);
    println!("  consensus certain:            {} ({}/{})", pct(certain, n), certain, n);
    println!("  certain accuracy:             {} ({}/{})", pct(certain_correct, certain), certain_correct, certain);
    println!("  consensus flagged:            {} ({}/{})", pct(flagged, n), flagged, n);
    println!("  flagged accuracy (CountLM):   {} ({}/{})", pct(flagged_correct_clm, flagged), flagged_correct_clm, flagged);
    println!("  deopt (guard trip):           {} ({}/{})", pct(deopt, n), deopt, n);
    println!("  overall accuracy:             {:.1}% ({}/{})", overall_acc, overall, n);
    println!("  latency:                      {:.2} ms ({:.2} us per decision)", ms, ms * 1000.0 / n.max(1) as f64);
}

fn main() {
    let gbm_cfg = DistillConfig {
        n_buckets: 64, max_depth: 3, n_rounds: 100, learning_rate: 0.1,
        alpha_milli: 100, ..Default::default()
    };

    println!("=== autofold DualEngine vs psy-6.9m ===");

    let args: Vec<String> = std::env::args().collect();

    if args.len() >= 3 {
        let train_tsv = load_tsv(&args[1]);
        let test_tsv = load_tsv(&args[2]);
        let n_c = train_tsv.iter().map(|w| w.class).max()
            .max(test_tsv.iter().map(|w| w.class).max()).unwrap_or(0) + 1;
        println!("  loaded: train={} test={} classes={}", train_tsv.len(), test_tsv.len(), n_c);

        // If --bg climbmix.txt provided, use climbmix as pre-trained background model
        let bg_path = args.iter().position(|a| a == "--bg").and_then(|i| args.get(i + 1));
        let engine = if let Some(bg_file) = bg_path {
            println!("  background: {bg_file}");
            let bg_data = std::fs::read(bg_file).unwrap_or_else(|e| { eprintln!("read {bg_file}: {e}"); std::process::exit(1); });
            let orders = vec![3, 4, 5, 6, 7, 8];
            let mut bg_lms: Vec<CountLM> = Vec::new();
            for &order in &orders {
                let mut lm = CountLM::with_capacity(order, bg_data.len());
                lm.fold(&bg_data);
                bg_lms.push(lm);
            }
            // Freeze readers + drop CountLMs to free memory
            let bg_readers: Vec<_> = bg_lms.iter().map(|lm| lm.reader()).collect();
            drop(bg_lms);
            drop(bg_data);
            DualEngine::distill_with_background(&train_tsv, &orders, bg_readers, 512, &gbm_cfg).unwrap()
        } else {
            DualEngine::distill(&train_tsv, &[3, 4, 5, 6, 7, 8], 512, &gbm_cfg).unwrap()
        };

        let t0 = Instant::now();
        println!("  train time: {:.3}s", t0.elapsed().as_secs_f64());
        run_eval(&format!("Open-domain ({}-class)", n_c), &engine, &test_tsv);
    } else {
        // Task 1: Structured routing — psy-6.9m's OWN task
        let (train, test) = structured_corpus();
        let t0 = Instant::now();
        let engine = DualEngine::distill(&train, &[3, 4, 5, 6], 512, &gbm_cfg).unwrap();
        println!("  train time: {:.3}s", t0.elapsed().as_secs_f64());
        run_eval("Task 1: Structured routing (3-class ticket triage)", &engine, &test);

        // Task 2: Open-domain
        let (train, test) = opendomain_corpus();
        let t0 = Instant::now();
        let engine = DualEngine::distill(&train, &[3, 4, 5, 6], 512, &gbm_cfg).unwrap();
        println!("  train time: {:.3}s", t0.elapsed().as_secs_f64());
        run_eval("Task 2: Open-domain (7-class, shared vocabulary)", &engine, &test);
    }

    println!();
    println!("=== Comparison table (from PSY_COMPARISON.md §structural-boundary) ===");
    println!(" {:<30} {:<22} {:<15} {:<20}", "Task", "psy-6.9m", "GBM trigrams", "DualEngine");
    println!(" {:-<30} {:-<22} {:-<15} {:-<20}", "", "", "", "");
    println!(" {:<30} {:<22} {:<15} {:<20}", 
        "Structured routing (3-class)", "86.84% / 78.47%", "100.0%", "100.0% (certain)");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "  - Verification gate", "none", "contract gate", "contract + consensus");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "  - Deployment (RSS)", "317 MB", "20 MB", "20 MB + CountLM tables");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "  - Distribution shift", "full retrain (GPU)", "O(Δ) ratchet", "O(Δ) ratchet");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "Open-domain (7-class)", "79.9–95.0% (LLM)", "20.6%", "CountLM 32.2% + consensus flag");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "  - Structural ceiling", "N/A (semantic)", "20.6%", "32.2% (domain structure)");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "  - Honest refusal", "none", "guard deopt", "consensus deopt on disagreement");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "Extreme class imbalance", "fails (head withheld)", "per-class weights", "per-class weights");
    println!(" {:<30} {:<22} {:<15} {:<20}",
        "Content provenance", "single checkpoint", "BLAKE3-addressed", "BLAKE3-addressed");
}
