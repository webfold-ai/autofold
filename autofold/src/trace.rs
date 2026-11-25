//! Auto's `spec/trace.md`, restood: what gets recorded from an agent run, and the determinism
//! census (H2) computed directly from it — rather than a one-off script run outside the crate, as
//! this session's first pass measured it. A [`Trace`] is the thing that PRODUCES witness sets; a
//! [`Witness`] (in `lib.rs`) is what a caller already decided a label for. Recording, then
//! deriving, keeps that distinction honest instead of skipping straight to hand-labeled data.

use guardfold::guard::fnv1a32;
use apeiron::map::hashtrinity::Table;

/// One recorded span: which kind of call, its name, the input it saw, and the output it produced.
/// Auto's own taxonomy (`model_call`/`tool_call`/`env_read`/...) narrowed to what this crate's
/// census and witness-derivation need.
#[derive(Clone, Debug)]
pub struct Span {
    pub kind: String,
    pub name: String,
    pub input: String,
    pub output: String,
}

/// Auto's own signature: `(kind, name, input_digest)` — spans with the same signature are
/// "the same call, seen again."
fn signature(kind: &str, name: &str, input: &str) -> (String, String, u32) {
    (kind.to_string(), name.to_string(), fnv1a32(input.to_lowercase().as_bytes()))
}

/// The verdict for one signature (Auto's own three-way split, never extrapolated beyond what was
/// actually observed).
#[derive(Debug, Clone, PartialEq)]
pub enum Determinism {
    /// Seen exactly once — no claim can be made either way.
    Unwitnessed,
    /// Seen >=2 times, every observed output agreed.
    Deterministic,
    /// Seen >=2 times, at least two observations disagreed.
    Divergent { distinct_outputs: usize },
}

/// The pooled H2 metric: how much of the recorded behavior is witnessed-deterministic, out of
/// everything witnessed at all (Auto's own "witnessed >=2, error-disqualified, never
/// extrapolated" — unwitnessed signatures are excluded from the denominator, not counted as
/// either outcome).
#[derive(Debug, Clone, Default)]
pub struct CensusReport {
    pub distinct_signatures: usize,
    pub witnessed_signatures: usize, // signatures seen >=2 times
    pub deterministic_signatures: usize,
    pub divergent_signatures: usize,
}

impl CensusReport {
    #[must_use]
    pub fn deterministic_rate(&self) -> f64 {
        if self.witnessed_signatures == 0 {
            return 0.0;
        }
        self.deterministic_signatures as f64 / self.witnessed_signatures as f64
    }
}

/// A growing record of an agent's behavior — the thing [`crate::AutoUnit::distill`] is ultimately
/// downstream of, once a caller has decided how to turn a recorded output into a class label.
#[derive(Default)]
pub struct Trace {
    spans: Vec<Span>,
}

impl Trace {
    #[must_use]
    pub fn new() -> Self {
        Trace { spans: Vec::new() }
    }

    pub fn record(&mut self, kind: impl Into<String>, name: impl Into<String>, input: impl Into<String>, output: impl Into<String>) {
        self.spans.push(Span { kind: kind.into(), name: name.into(), input: input.into(), output: output.into() });
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// The determinism verdict for one exact (kind, name, input) triple, over everything recorded
    /// so far.
    #[must_use]
    pub fn determinism_of(&self, kind: &str, name: &str, input: &str) -> Determinism {
        let target = signature(kind, name, input);
        let outputs: Vec<&str> =
            self.spans.iter().filter(|s| signature(&s.kind, &s.name, &s.input) == target).map(|s| s.output.as_str()).collect();
        match outputs.len() {
            0 | 1 => Determinism::Unwitnessed,
            _ => {
                let distinct: std::collections::BTreeSet<&str> = outputs.into_iter().collect();
                if distinct.len() == 1 {
                    Determinism::Deterministic
                } else {
                    Determinism::Divergent { distinct_outputs: distinct.len() }
                }
            }
        }
    }

    /// Auto's H2 metric, computed over the whole trace: group every recorded span by signature,
    /// classify each group, and pool the result. Mirrors exactly what this session first measured
    /// with an external script over `chat_labels.ndjson` — now a property of the crate itself.
    ///
    /// The grouping IS `Song/Table.lean`'s proven **`link`** merge (`Table.link : List V → List V
    /// → List V := (· ++ ·)`, "link keys — adjacency, graphs, joins"): accumulating every output
    /// ever seen for one signature under one key is exactly the graph/adjacency face, so this
    /// grounds directly in `apeiron::map::hashtrinity::Table::push`/`neighbors` (fold's own Rust rung of that
    /// same four-merge trinity) rather than a hand-rolled `BTreeMap<K, Vec<V>>`.
    #[must_use]
    pub fn census(&self) -> CensusReport {
        let mut groups: Table<(String, String, u32), Vec<String>> = Table::default();
        for s in &self.spans {
            groups.push(signature(&s.kind, &s.name, &s.input), s.output.clone());
        }
        let mut report = CensusReport { distinct_signatures: groups.len(), ..Default::default() };
        for (_, outputs) in groups.iter() {
            if outputs.len() < 2 {
                continue;
            }
            report.witnessed_signatures += 1;
            let distinct: std::collections::BTreeSet<&str> = outputs.iter().map(String::as_str).collect();
            if distinct.len() == 1 {
                report.deterministic_signatures += 1;
            } else {
                report.divergent_signatures += 1;
            }
        }
        report
    }

    /// Derive a witness set for distillation: every recorded span whose `kind`/`name` matches,
    /// with `output` turned into a class index by the caller-supplied `classify` (e.g. "billing"
    /// -> 0, "bug" -> 1, "feature" -> 2 for a ticket router). Divergent inputs (the SAME input
    /// recorded with disagreeing outputs) are dropped rather than silently picking one — a
    /// distillation model trained on a self-contradicting example is worse than one trained on
    /// fewer, consistent ones. Same `link`-merge grouping as [`Self::census`], keyed by input
    /// alone this time (the signature's third face, `kind`/`name`, is the filter, not the key).
    #[must_use]
    pub fn witnesses_for(&self, kind: &str, name: &str, classify: impl Fn(&str) -> Option<usize>) -> Vec<crate::Witness> {
        let mut by_input: Table<String, Vec<String>> = Table::default();
        for s in &self.spans {
            if s.kind == kind && s.name == name {
                by_input.push(s.input.clone(), s.output.clone());
            }
        }
        by_input
            .iter()
            .filter(|(_, outputs)| {
                let distinct: std::collections::BTreeSet<&str> = outputs.iter().map(String::as_str).collect();
                distinct.len() == 1 // drop divergent inputs
            })
            .filter_map(|(input, outputs)| classify(&outputs[0]).map(|class| crate::Witness { text: input.clone(), class }))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwitnessed_input_makes_no_claim() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "refund my order", "billing");
        assert_eq!(t.determinism_of("tool_call", "route", "refund my order"), Determinism::Unwitnessed);
    }

    #[test]
    fn repeated_agreeing_input_is_deterministic() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "refund my order", "billing");
        t.record("tool_call", "route", "refund my order", "billing");
        assert_eq!(t.determinism_of("tool_call", "route", "refund my order"), Determinism::Deterministic);
    }

    #[test]
    fn repeated_disagreeing_input_is_divergent() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "is this urgent", "billing");
        t.record("tool_call", "route", "is this urgent", "bug");
        assert_eq!(t.determinism_of("tool_call", "route", "is this urgent"), Determinism::Divergent { distinct_outputs: 2 });
    }

    #[test]
    fn census_pools_across_the_whole_trace() {
        let mut t = Trace::new();
        // 2 witnessed-deterministic signatures, 1 witnessed-divergent, 1 unwitnessed
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "c", "billing");
        t.record("tool_call", "route", "c", "bug");
        t.record("tool_call", "route", "d", "feature"); // seen once

        let census = t.census();
        assert_eq!(census.distinct_signatures, 4);
        assert_eq!(census.witnessed_signatures, 3);
        assert_eq!(census.deterministic_signatures, 2);
        assert_eq!(census.divergent_signatures, 1);
        assert!((census.deterministic_rate() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn witnesses_for_drops_divergent_inputs_and_classifies_the_rest() {
        let mut t = Trace::new();
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "a", "billing");
        t.record("tool_call", "route", "b", "bug");
        t.record("tool_call", "route", "c", "billing");
        t.record("tool_call", "route", "c", "bug"); // divergent -> excluded

        let classify = |out: &str| match out {
            "billing" => Some(0),
            "bug" => Some(1),
            _ => None,
        };
        let mut ws = t.witnesses_for("tool_call", "route", classify);
        ws.sort_by(|a, b| a.text.cmp(&b.text));
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].text, "a");
        assert_eq!(ws[0].class, 0);
        assert_eq!(ws[1].text, "b");
        assert_eq!(ws[1].class, 1);
    }
}
