//! `bitflags!` masquerade — verified against the real crate's documented semantics (contains,
//! union/intersection/difference/symmetric_difference, from_bits/from_bits_truncate, iter/
//! iter_names, the "A | B | 0x4" Debug/Display format, operator overloads).

use hashtrinity::bitflags;

bitflags! {
    // No `Debug` here — this masquerade bakes `Debug`/`Display` in unconditionally (see
    // bitflags.rs's module doc for why), so asking for it again would conflict (E0119).
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct Flags: u32 {
        const A = 0b0001;
        const B = 0b0010;
        const C = 0b0100;
        /// A compound flag whose value is the union of two others — exercises a `$value`
        /// expression that references earlier consts, not just a bare literal.
        const AB = Self::A.bits() | Self::B.bits();
    }
}

#[test]
fn empty_and_all() {
    assert!(Flags::empty().is_empty());
    assert_eq!(Flags::empty().bits(), 0);
    assert_eq!(Flags::all().bits(), 0b0111);
    assert!(Flags::all().is_all());
}

#[test]
fn bits_round_trip() {
    assert_eq!(Flags::A.bits(), 0b0001);
    assert_eq!(Flags::AB.bits(), 0b0011);
}

#[test]
fn contains_and_intersects() {
    let e = Flags::A | Flags::C;
    assert!(e.contains(Flags::A));
    assert!(e.contains(Flags::C));
    assert!(!e.contains(Flags::B));
    assert!(!e.contains(Flags::AB)); // AB needs A AND B; only A is set
    assert!(e.intersects(Flags::AB)); // but A alone overlaps AB
}

#[test]
fn union_intersection_difference_symmetric() {
    let ab = Flags::A | Flags::B;
    assert_eq!(ab, Flags::AB);
    assert_eq!((Flags::A | Flags::C).intersection(Flags::AB), Flags::A);
    assert_eq!((Flags::AB - Flags::A).bits(), Flags::B.bits());
    assert_eq!(Flags::A.symmetric_difference(Flags::AB), Flags::B);
    assert_eq!(!Flags::A, Flags::from_bits_truncate(!Flags::A.bits()));
}

#[test]
fn insert_remove_toggle_set() {
    let mut f = Flags::empty();
    f.insert(Flags::A);
    f.insert(Flags::C);
    assert_eq!(f.bits(), 0b0101);
    f.remove(Flags::A);
    assert_eq!(f.bits(), 0b0100);
    f.toggle(Flags::A);
    assert_eq!(f.bits(), 0b0101);
    f.set(Flags::A, false);
    assert_eq!(f.bits(), 0b0100);
}

#[test]
fn operator_overloads_match_named_methods() {
    let a = Flags::A;
    let c = Flags::C;
    assert_eq!(a | c, a.union(c));
    assert_eq!(a & (a | c), a.intersection(a | c));
    assert_eq!(a ^ (a | c), a.symmetric_difference(a | c));
    assert_eq!((a | c) - a, (a | c).difference(a));
    assert_eq!(!a, a.complement());

    let mut m = Flags::empty();
    m |= a;
    assert_eq!(m, a);
    m &= a | c;
    assert_eq!(m, a);
    m ^= c;
    assert_eq!(m, a | c);
    m -= a;
    assert_eq!(m, c);
}

#[test]
fn from_bits_exact_vs_truncate_vs_retain() {
    assert_eq!(Flags::from_bits(0b0011), Some(Flags::AB));
    assert_eq!(Flags::from_bits(0b1000), None); // unknown bit
    assert_eq!(Flags::from_bits_truncate(0b1011).bits(), 0b0011); // unknown bit dropped
    assert_eq!(Flags::from_bits_retain(0b1011).bits(), 0b1011); // unknown bit kept exactly
}

#[test]
fn from_name_looks_up_defined_consts() {
    assert_eq!(Flags::from_name("A"), Some(Flags::A));
    assert_eq!(Flags::from_name("AB"), Some(Flags::AB));
    assert_eq!(Flags::from_name("nope"), None);
    assert_eq!(Flags::from_name(""), None);
}

#[test]
fn debug_and_display_format_like_real_bitflags() {
    // Real bitflags prints named flags bar-separated, then any unknown bits as a trailing hex
    // number — verified directly against the real crate (see MASQUERADE.md).
    assert_eq!(format!("{:?}", Flags::empty()), "0x0");
    assert_eq!(format!("{:?}", Flags::A), "A");
    assert_eq!(format!("{}", Flags::A | Flags::C), "A | C");
    // Precedence is DECLARATION ORDER, not "prefer the widest match": `A` and `B` are declared
    // before the compound `AB`, so they claim the bits first and `AB` never gets a turn — matches
    // the real crate's `IterNames` algorithm exactly (verified: swapping the declaration order so
    // `AB` comes first would make THIS assertion read "AB" instead).
    assert_eq!(format!("{}", Flags::A | Flags::B), "A | B");
    // Unknown bits render as a trailing hex number.
    let with_unknown = Flags::from_bits_retain(0b1_0001);
    assert_eq!(format!("{with_unknown}"), "A | 0x10");
}

#[test]
fn iter_yields_defined_flags_then_unknown_remainder() {
    let f = Flags::from_bits_retain(0b1_0100); // C plus one unknown bit
    let named: Vec<Flags> = f.iter_names().map(|(_, v)| v).collect();
    assert_eq!(named, vec![Flags::C]);

    let all: Vec<Flags> = f.iter().collect();
    assert_eq!(all, vec![Flags::C, Flags::from_bits_retain(0b1_0000)]);
}

#[test]
fn into_iter_and_from_iter_round_trip() {
    let f = Flags::A | Flags::C;
    let collected: Flags = f.into_iter().collect();
    assert_eq!(collected, f);
}

#[test]
fn default_is_empty() {
    assert_eq!(Flags::default(), Flags::empty());
}

#[test]
fn ordering_is_by_underlying_bits() {
    assert!(Flags::A < Flags::B);
    assert!(Flags::B < Flags::C);
}

#[cfg(feature = "syntax")]
mod syntax_integration {
    use super::*;
    use hashtrinity::codec::syntax::AsTerm;

    #[test]
    fn as_term_round_trips_through_the_pretty_string() {
        let f = Flags::A | Flags::C;
        let term = f.to_term();
        let back = Flags::from_term(&term).unwrap();
        assert_eq!(f, back);
    }

    #[test]
    fn as_term_empty_round_trips() {
        let term = Flags::empty().to_term();
        let back = Flags::from_term(&term).unwrap();
        assert_eq!(back, Flags::empty());
    }

    #[test]
    fn as_term_rejects_unknown_names() {
        use hashtrinity::codec::syntax::SyntaxTerm;
        let term = SyntaxTerm::B(hashtrinity::codec::syntax::Atom::Str("nope".to_string()));
        assert!(Flags::from_term(&term).is_err());
    }
}
