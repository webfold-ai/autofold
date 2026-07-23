//! THE REGEX TYPE SET — fallen out of `Polymorphic.Term`, not invented.
//!
//! `proof/Substrate/Algebra/UniversalEncoding.lean` proves there is ONE encoding everything reduces
//! to — the free bulk algebra `Term` (constants `K`, the two routings `S_routeF`/`S_routeG`) — and
//! that **meaning is the applicative, not structure** (`applicative_is_the_only_freedom`; Axiom XX:
//! α is a type choice, never a code path). A regex is an instance. regex-syntax's HIR — the regex
//! crate's own post-desugar smallest form — has EIGHT constructors; under the universal encoding
//! they collapse to the trinity plus the reflexive fourth:
//!
//! | HIR constructor          | Term reading                | this module          |
//! |--------------------------|-----------------------------|----------------------|
//! | `Empty`/`Literal`/`Class`/`Look` | **one** `K` (constant boundary; predicate is the only freedom) | [`K`] |
//! | `Concat`                 | `S_routeF` (sequence)       | [`Re::Concat`]       |
//! | `Alternation`            | `S_routeG` (branch)         | [`Re::Alt`]          |
//! | `Repetition{min,max}`    | the **spinor** `B/(1-A)` — folded into the `K` predicate, NOT a 4th form | `K::Class(_,min,max)` |
//! | `Capture`                | inner Term + span side-channel (no recognizer change) | (dropped) |
//!
//! So [`Re`] is EXACTLY `Term`'s **three** constructors — `Atom`=`K`, `Concat`=`S_routeF`,
//! `Alt`=`S_routeG`. The spinor (repetition) is not a fourth: a count is a parameter of the
//! boundary predicate (Axiom XX: part of the applicative, never structure), so it lives inside `K`.
//! THE SANGUINE PATH: the reflexive fourth is a doorway into a face, not a new structure — "3 or 4
//! resolves to 3." And the FOUR HIR atoms are one `K` for the same reason — predicate is the only
//! freedom (`UniversalEncoding` fact 3). The engine in `lib.rs` is the lowering: `Re` → the flat
//! membership program (`fromTerm` at the metal applicative; the compiler is topological drag,
//! `CompilerIsDrag` — no separate codegen, only `Term` run under the membership applicative).

/// THE K-ATOM (`Polymorphic.Term.K`) — a constant boundary; the ONE atom. HIR's
/// `Empty`/`Literal`/`Class`/`Look` are this under different predicates (the only freedom). The
/// three variants are themselves the trinity of the boundary: `Run` = **B** (a determined run),
/// `Class` = **B/U** (a choice — the division, and where the spinar count lives), `Look` = **NB**
/// (the zero-width null that consumes nothing).
#[derive(Clone)]
pub enum K {
    /// **B** — `Literal`: consume these exact bytes, once (a fused run of single-byte `K`s — kept as
    /// a run so the membership prefilter has a ≥1-byte window).
    Run(Vec<u8>),
    /// **B/U** — `Class` + `Repetition`: consume `[min,max]` bytes each in this set. The spinor is
    /// FOLDED IN here (the count is a predicate parameter, Axiom XX), so `Re` keeps its native 3
    /// forms. (`Literal` of length 1, unquantified, is `Run([b])` instead — the run-fused form.)
    Class(Box<[bool; 256]>, usize, usize),
    /// **NB** — `Look`/`Empty`: consume nothing; a position predicate (the zero-width `K`).
    Look(Look),
}

/// The zero-width `K`s: HIR's `Look` (here, the subset tregex supports). `Start`/`End` are pattern-
/// global (the anchors `^ $`); `WordB` is positional (`\b`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Look {
    Start,
    End,
    WordB,
}

/// THE TERM (`Polymorphic.Term`) — EXACTLY THREE constructors, the trinity `{NB,B,B/U}` = `{0,1,/}`,
/// one-for-one with `UniversalEncoding`'s `{K, S_routeF, S_routeG}`. A regex is one of these and
/// adds nothing: the spinor (repetition) folds into the `K` predicate above, not a fourth form.
#[derive(Clone)]
pub enum Re {
    /// `K` — the constant boundary (its payload is the [`K`] atom).
    Atom(K),
    /// `S_routeF` — a sequence (one alternative's body).
    Concat(Vec<Re>),
    /// `S_routeG` — a branch (top-level alternation).
    Alt(Vec<Re>),
}

// ── THE LOWERED FORM (the metal applicative) ─────────────────────────────────
// `Seg` is `Re` run under the membership applicative: a flat per-alternative segment list the
// engine in `lib.rs` scans with the stateless GET. It is `fromTerm` at the target — the only thing
// that distinguishes one regex from another is this lowering, never a new code path.

/// One lowered segment: a literal run, a class with its spinor `[min,max]` fused, or the `\b` `K`.
#[derive(Clone)]
pub enum Seg {
    Lit(Vec<u8>),
    Class { mask: Box<[bool; 256]>, min: usize, max: usize },
    WordB,
}

pub(crate) fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

// ── parser: surface syntax → `Re` (the universal Term) ───────────────────────
struct P<'a> {
    s: &'a [u8],
    i: usize,
}
impl<'a> P<'a> {
    fn peek(&self) -> Option<u8> { self.s.get(self.i).copied() }
    fn bump(&mut self) -> Option<u8> { let c = self.peek(); if c.is_some() { self.i += 1; } c }

    /// parse one class atom -> a 256 mask (also a single literal byte)
    fn class_atom(&mut self) -> Result<[bool; 256], String> {
        let mut m = [false; 256];
        match self.bump().ok_or("unexpected end")? {
            b'.' => { for x in &mut m { *x = true; } m[b'\n' as usize] = false; }
            b'\\' => {
                let e = self.bump().ok_or("dangling escape")?;
                match e {
                    b'd' => for x in b'0'..=b'9' { m[x as usize] = true; },
                    b'D' => { for x in &mut m { *x = true; } for x in b'0'..=b'9' { m[x as usize] = false; } }
                    b'w' => for x in 0..=255u8 { if is_word(x) { m[x as usize] = true; } },
                    b'W' => for x in 0..=255u8 { if !is_word(x) { m[x as usize] = true; } },
                    b's' => for &x in b" \t\n\r\x0c" { m[x as usize] = true; },
                    b'S' => { for x in &mut m { *x = true; } for &x in b" \t\n\r\x0c" { m[x as usize] = false; } }
                    other => m[other as usize] = true, // \. \- \+ \\ etc -> literal
                }
            }
            b'[' => {
                let neg = self.peek() == Some(b'^');
                if neg { self.i += 1; }
                let mut set = [false; 256];
                while let Some(c) = self.peek() {
                    if c == b']' { self.i += 1; break; }
                    let lo = if c == b'\\' { self.i += 1; self.bump().ok_or("bad class esc")? } else { self.bump().unwrap() };
                    if self.peek() == Some(b'-') && self.s.get(self.i + 1) != Some(&b']') {
                        self.i += 1; // '-'
                        let hi = self.bump().ok_or("bad range")?;
                        for x in lo..=hi { set[x as usize] = true; }
                    } else {
                        set[lo as usize] = true;
                    }
                }
                if neg { for x in 0..256 { m[x] = !set[x]; } } else { m = set; }
            }
            lit => m[lit as usize] = true,
        }
        Ok(m)
    }

    fn quant(&mut self) -> (usize, usize) {
        match self.peek() {
            Some(b'*') => { self.i += 1; (0, usize::MAX) }
            Some(b'+') => { self.i += 1; (1, usize::MAX) }
            Some(b'?') => { self.i += 1; (0, 1) }
            Some(b'{') => {
                self.i += 1;
                let mut n = String::new();
                while let Some(c) = self.peek() { if c.is_ascii_digit() { n.push(c as char); self.i += 1; } else { break; } }
                let min: usize = n.parse().unwrap_or(0);
                let max = if self.peek() == Some(b',') {
                    self.i += 1;
                    let mut mx = String::new();
                    while let Some(c) = self.peek() { if c.is_ascii_digit() { mx.push(c as char); self.i += 1; } else { break; } }
                    if mx.is_empty() { usize::MAX } else { mx.parse().unwrap_or(min) }
                } else { min };
                if self.peek() == Some(b'}') { self.i += 1; }
                (min, max)
            }
            _ => (1, 1),
        }
    }

    /// parse one alternative into a `Concat` of `K`-atoms (`S_routeF` of the trinity boundaries).
    /// `^ $` become `Look(Start/End)` atoms (pattern-global anchors, extracted at lowering); `\b`
    /// a `Look(WordB)` atom; runs of single-byte `{1,1}` classes fuse into one `Run` (the K-fusion
    /// the membership prefilter needs).
    fn alt(&mut self) -> Result<Re, String> {
        let mut segs: Vec<Re> = Vec::new();
        while let Some(c) = self.peek() {
            if c == b'|' { break; }
            if c == b'^' { self.i += 1; segs.push(Re::Atom(K::Look(Look::Start))); continue; }
            if c == b'$' { self.i += 1; segs.push(Re::Atom(K::Look(Look::End))); continue; }
            if c == b'\\' && self.s.get(self.i + 1) == Some(&b'b') { self.i += 2; segs.push(Re::Atom(K::Look(Look::WordB))); continue; }
            let mask = self.class_atom()?;
            let (min, max) = self.quant();
            let single = (0..256).filter(|&x| mask[x]).collect::<Vec<_>>();
            if min == 1 && max == 1 && single.len() == 1 {
                // a one-byte exact boundary — fuse into the preceding run (the membership prefix)
                let b = single[0] as u8;
                if let Some(Re::Atom(K::Run(v))) = segs.last_mut() { v.push(b); } else { segs.push(Re::Atom(K::Run(vec![b]))); }
            } else {
                // every other boundary is one `K::Class` with its spinor `[min,max]` folded in
                segs.push(Re::Atom(K::Class(Box::new(mask), min, max)));
            }
        }
        Ok(Re::Concat(segs))
    }
}

/// surface syntax → the universal Term (`Re`). Strips one optional non-capturing outer group.
pub fn parse(pat: &str) -> Result<Re, String> {
    let trimmed = pat.strip_prefix('(').and_then(|s| s.strip_suffix(')')).filter(|s| !s.contains('(')).unwrap_or(pat);
    let mut p = P { s: trimmed.as_bytes(), i: 0 };
    let mut alts = Vec::new();
    loop {
        alts.push(p.alt()?);
        if p.peek() == Some(b'|') { p.i += 1; } else { break; }
    }
    Ok(if alts.len() == 1 { alts.pop().unwrap() } else { Re::Alt(alts) })
}

/// LOWER the universal Term to the flat membership program (`fromTerm` at the metal applicative):
/// `(alts, anchored_start, anchored_end)`. `Look(Start/End)` are extracted to the global anchor
/// flags (the engine's form); every other `K` becomes a `Seg`. A `Class` carries its folded-in
/// spinor `[min,max]` into the class segment; a `{1,1}` single-byte literal stays a `Run`.
pub fn lower(re: &Re) -> (Vec<Vec<Seg>>, bool, bool) {
    let mut as0 = false;
    let mut ae0 = false;
    let alts = match re {
        Re::Alt(branches) => branches.iter().map(|b| lower_concat(b, &mut as0, &mut ae0)).collect(),
        other => vec![lower_concat(other, &mut as0, &mut ae0)],
    };
    (alts, as0, ae0)
}

fn lower_concat(re: &Re, as0: &mut bool, ae0: &mut bool) -> Vec<Seg> {
    let body: &[Re] = match re {
        Re::Concat(v) => v,
        single => std::slice::from_ref(single),
    };
    let mut out = Vec::with_capacity(body.len());
    for atom in body {
        match atom {
            Re::Atom(K::Look(Look::Start)) => *as0 = true,
            Re::Atom(K::Look(Look::End)) => *ae0 = true,
            Re::Atom(K::Look(Look::WordB)) => out.push(Seg::WordB),
            Re::Atom(K::Run(v)) => out.push(Seg::Lit(v.clone())),
            Re::Atom(K::Class(m, min, max)) => out.push(Seg::Class { mask: m.clone(), min: *min, max: *max }),
            Re::Concat(_) | Re::Alt(_) => {
                // nested groups aren't in tregex's supported subset yet; flatten conservatively
                let inner = lower_concat(atom, as0, ae0);
                out.extend(inner);
            }
        }
    }
    out
}

/// the engine's parse entry: surface syntax → the lowered membership program, via the Term.
pub fn parse_lower(pat: &str) -> Result<(Vec<Vec<Seg>>, bool, bool), String> {
    Ok(lower(&parse(pat)?))
}
