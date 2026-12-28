//! Frozen, artificial benign evaluation inputs. Authored before the repair;
//! never used to fit, calibrate or select a threshold.
use super::*;
use std::time::Instant;

fn training() -> Vec<Witness> {
    [
        ("I would like a refund for order 1029",1),("please refund my purchase, order 5521",1),
        ("can I get my money back for order 88",1),("refund request for order number 771",1),
        ("I want a refund on order 42",1),("what is the status of my order 1029",0),
        ("when will order 5521 ship",0),("can you track order 88 for me",0),
        ("update the shipping address for order 771",0),("what items are in order 42",0),
    ].into_iter().map(|(text,class)| Witness{text:text.into(),class}).collect()
}
// Frozen before candidate repair. Artificial benign inputs, never used for fitting/calibration.
const HELD: &[(&str, Option<usize>)] = &[
    ("Refund my purchase from order 1843",Some(1)),
    ("I would like the money back on order 209",Some(1)),
    ("Please issue a refund for order 518",Some(1)),
    ("Could I get a refund for order 613?",Some(1)),
    ("Money back for my order 382 please",Some(1)),
    ("Refund request purchase number 740",Some(1)),
    ("I want my money back on this purchase",Some(1)),
    ("Can you refund the amount for order 165?",Some(1)),
    ("Track order 305 please",Some(0)),
    ("When does my order 219 ship?",Some(0)),
    ("What is the shipping address of order 217?",Some(0)),
    ("Can you tell me the status of order 637?",Some(0)),
    ("What items were included in my order 501?",Some(0)),
    ("Could you track my shipment for order 431?",Some(0)),
    ("Update the delivery address on order 982",Some(0)),
    ("When will my purchase arrive?",Some(0)),
    ("Please schedule a dentist appointment next Tuesday",None),
    ("How do I change the language on my profile?",None),
    ("What is today's weather forecast in Hobart?",None),
    ("Can you recommend a science fiction book?",None),
    ("Please list available yoga classes this week",None),
    ("I need help with a spreadsheet formula",None),
    ("What does this recipe mean by fold gently?",None),
    ("Can you convert 5 kilometres into miles?",None),
    ("I want to subscribe to a newsletter",None),
    ("Please show the train timetable for tomorrow",None),
    ("How can I update the display theme?",None),
    ("Can I find a nearby public library?",None),
];

fn evaluate(unit: &AutoUnit, dual: &DualEngine) -> [usize; 8] {
    let mut counts = [0usize; 8];
    for &(text, expected) in HELD {
        let r = unit.decide(text);
        let consensus = dual.decide(text);
        let served = match r { Decision::FastPath { class, .. } => Some(class), _ => None };
        let certain = consensus.class();
        if !unit.guard().admits(&Sketch::of(text)) {
            assert!(served.is_none(), "the global guard was bypassed");
            assert_eq!(consensus, ConsensusVerdict::Deopt);
        }
        if expected.is_some() { counts[0] += 1; } else { counts[1] += 1; }
        if served.is_some() { counts[2] += 1; if expected == served { counts[3] += 1; } }
        if expected.is_none() && served.is_none() { counts[4] += 1; }
        if certain.is_some() { counts[5] += 1; if expected == certain { counts[6] += 1; } }
        if expected.is_none() && certain.is_none() { counts[7] += 1; }
    }
    counts
}

fn fitted() -> (AutoUnit, DualEngine) {
    let ws = training();
    let cfg = DistillConfig { alpha_milli: 200, ..Default::default() };
    (AutoUnit::distill(&ws, &cfg).unwrap(), DualEngine::distill(&ws, &[3, 5], 16, &cfg).unwrap())
}

#[test]
fn frozen_benign_fixture_preserves_measured_correctness_and_refusal_floor() {
    let (unit, dual) = fitted();
    let counts = evaluate(&unit, &dual);
    assert_eq!([counts[0], counts[1]], [16, 12]);
    // Freeze the observed no-regression floors, not a claim of perfection.
    assert!(counts[3] >= 15 && counts[4] >= 11);
    assert!(counts[6] >= 14 && counts[7] == 12);
    println!("known, novel, served, correct, novel unit refused, certain, correct certain, novel not certain = {counts:?}");
}

#[test]
#[ignore = "manual timing; no timing acceptance threshold"]
fn benchmark_frozen_benign_fixture() {
    let (unit, dual) = fitted();
    println!("evaluation={:?}", evaluate(&unit, &dual));
    for consensus in [false, true] {
        let start = Instant::now();
        for _ in 0..1000 {
            for &(text, _) in HELD {
                if consensus { std::hint::black_box(dual.decide(std::hint::black_box(text))); }
                else { std::hint::black_box(unit.decide(std::hint::black_box(text))); }
            }
        }
        println!("dual={consensus}: {} ns/decision", start.elapsed().as_nanos() / (1000 * HELD.len() as u128));
    }
}
